/**
 * @file evaluate_main.cpp
 * @brief Evaluate a trained checkpoint.
 *
 * Reads the model and data settings from the YAML file used for training,
 * loads the checkpoint, and writes metrics (overall and per sensor), the
 * camera diagnostics and a few qualitative panels to the output directory.
 *
 * Usage:
 *   ./build/evaluate --checkpoint checkpoints/baseline_unet/best.pt \
 *       --config configs/train_config.yaml --output results/eval_baseline
 *
 * Other datasets in the same layout are added with --eval, for example
 *   --eval "scannet=data/manifests/scannet.json:test,diode=data/manifests/diode_indoor.json:test"
 */

#include <cxxopts.hpp>
#include <yaml-cpp/yaml.h>

#include "../training/depth_engine.h"
#include "../training/train_config.h"

using namespace camera_aware_depth;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    try {
        cxxopts::Options options("evaluate", "Evaluate a depth estimation checkpoint");
        options.add_options()
            ("c,checkpoint", "Path to the model checkpoint", cxxopts::value<std::string>())
            ("g,config", "Training config (YAML)", cxxopts::value<std::string>())
            ("e,experiment", "Entry of the config's `experiments` section used for training",
                cxxopts::value<std::string>()->default_value(""))
            ("o,output", "Output directory", cxxopts::value<std::string>()->default_value("results/eval"))
            ("eval", "Extra evaluation sets, comma list name=manifest:split",
                cxxopts::value<std::string>()->default_value(""))
            ("device", "Override the device of the config (auto|cpu|mps|cuda)",
                cxxopts::value<std::string>()->default_value(""))
            ("no-diagnostics", "Skip the camera diagnostics")
            ("h,help", "Print usage");
        auto args = options.parse(argc, argv);
        if (args.count("help")) {
            std::cout << options.help() << std::endl;
            return 0;
        }
        if (!args.count("checkpoint") || !args.count("config")) {
            std::cerr << "Error: --checkpoint and --config are required\n" << options.help() << std::endl;
            return 1;
        }

        RunConfig cfg = loadRunConfig(args["config"].as<std::string>(), args["experiment"].as<std::string>());
        if (!args["device"].as<std::string>().empty()) cfg.device = args["device"].as<std::string>();
        const std::string out_dir = args["output"].as<std::string>();
        fs::create_directories(out_dir);

        torch::Device device = selectDevice(cfg.device);
        DepthModel model = buildModel(cfg.model_kind, cfg.features, cfg.train.max_depth);
        torch::load(model.mod, args["checkpoint"].as<std::string>());
        model.mod->to(device);
        std::cout << "Device: " << device << " | model: " << cfg.model_kind << " (" << cfg.features
                  << " features, " << model.parameterCount() / 1e6 << "M parameters)" << std::endl;

        std::vector<std::pair<std::string, std::shared_ptr<LoaderPool>>> sets;
        sets.emplace_back(cfg.val_split, std::make_shared<LoaderPool>(
            cfg.manifest_path, cfg.val_split, cfg.height, cfg.width, cfg.workers, nullptr, cfg.train.seed,
            cfg.sensors));
        {
            std::stringstream ss(args["eval"].as<std::string>());
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (item.empty()) continue;
                auto eq = item.find('='), colon = item.rfind(':');
                if (eq == std::string::npos || colon == std::string::npos || colon < eq) {
                    throw std::runtime_error("--eval entries must look like name=manifest:split");
                }
                sets.emplace_back(item.substr(0, eq), std::make_shared<LoaderPool>(
                    item.substr(eq + 1, colon - eq - 1), item.substr(colon + 1), cfg.height, cfg.width,
                    cfg.workers, nullptr, cfg.train.seed));
            }
        }

        nlohmann::ordered_json js;
        js["checkpoint"] = args["checkpoint"].as<std::string>();
        js["model"] = cfg.model_kind;
        js["features"] = cfg.features;
        js["params_m"] = model.parameterCount() / 1e6;
        js["eval"] = nlohmann::ordered_json::object();
        for (auto& [name, pool] : sets) {
            EvalOptions eo;
            eo.batch = cfg.train.batch;
            eo.dump_dir = out_dir + "/panels_" + name;
            auto r = evaluateModel(model, *pool, device, cfg.train.min_depth, cfg.train.max_depth, eo);
            js["eval"][name] = r.json();
            std::cout << "[" << name << "] " << pool->size() << " images: "
                      << r.by_group["all"].json().dump() << std::endl;
        }
        if (!args.count("no-diagnostics")) {
            js["diagnostics"] = runDiagnostics(model, *sets[0].second, device, cfg.train.min_depth,
                                               cfg.train.max_depth);
        }
        std::ofstream(out_dir + "/results.json") << js.dump(2) << std::endl;
        std::cout << "Wrote " << out_dir << "/results.json" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
