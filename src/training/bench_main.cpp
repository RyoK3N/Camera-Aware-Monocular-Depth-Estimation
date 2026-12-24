/**
 * @file bench_main.cpp
 * @brief Command-line trainer and evaluator for controlled model comparisons.
 *
 * Trains one architecture with options given on the command line, evaluates
 * it on any number of evaluation sets (overall and per sensor) and runs the
 * camera diagnostics. `train` does the same from a YAML file and adds
 * TensorBoard logging and checkpoint management; both use depth_engine.h.
 *
 * Usage:
 *   ./build/bench --model intrinsics --features 32 --epochs 16 --out results/intrinsics \
 *       --train_manifest data/manifests/sunrgbd_split.json \
 *       --eval "sun=data/manifests/sunrgbd_split.json:test,scannet=data/manifests/scannet.json:test"
 */

#include <cxxopts.hpp>

#include "depth_engine.h"

using namespace camera_aware_depth;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    try {
        cxxopts::Options options("bench", "Train and evaluate camera-aware depth models");
        options.add_options()
            ("model", "baseline|intrinsics|intrinsics_att|geometry|geometry_nopcl|geometry_noatt|geometry_rays",
                cxxopts::value<std::string>()->default_value("baseline"))
            ("features", "width of the first level", cxxopts::value<int>()->default_value("64"))
            ("device", "auto|cpu|mps|cuda", cxxopts::value<std::string>()->default_value("auto"))
            ("train_manifest", "manifest for training", cxxopts::value<std::string>()->default_value(""))
            ("eval", "comma list name=manifest:split", cxxopts::value<std::string>()->default_value(""))
            ("out", "output directory", cxxopts::value<std::string>()->default_value("results/bench"))
            ("epochs", "epochs (0 = evaluate only)", cxxopts::value<int>()->default_value("30"))
            ("max_minutes", "stop training after this wall time", cxxopts::value<double>()->default_value("1e9"))
            ("max_steps", "stop after N steps (0 = no limit)", cxxopts::value<long>()->default_value("0"))
            ("batch", "batch size", cxxopts::value<int>()->default_value("16"))
            ("optimizer", "adamw|adam|sgd", cxxopts::value<std::string>()->default_value("adamw"))
            ("lr", "learning rate", cxxopts::value<double>()->default_value("2e-4"))
            ("weight_decay", "weight decay", cxxopts::value<double>()->default_value("1e-5"))
            ("lr_scheduler", "step|cosine|none", cxxopts::value<std::string>()->default_value("step"))
            ("warmup_epochs", "linear warmup epochs", cxxopts::value<int>()->default_value("2"))
            ("lr_step", "step decay period (epochs)", cxxopts::value<int>()->default_value("10"))
            ("lr_gamma", "step decay factor", cxxopts::value<double>()->default_value("0.5"))
            ("height", "input height", cxxopts::value<int>()->default_value("240"))
            ("width", "input width", cxxopts::value<int>()->default_value("320"))
            ("min_depth", "smallest valid depth (m)", cxxopts::value<float>()->default_value("0.1"))
            ("max_depth", "largest depth (m)", cxxopts::value<float>()->default_value("10.0"))
            ("workers", "loader threads", cxxopts::value<int>()->default_value("8"))
            ("seed", "random seed", cxxopts::value<int>()->default_value("42"))
            ("val_every", "validation period (epochs)", cxxopts::value<int>()->default_value("5"))
            ("val_images", "images used for validation during training (0 = all)",
                cxxopts::value<int>()->default_value("500"))
            ("augment", "random crop, flip and colour jitter during training",
                cxxopts::value<bool>()->default_value("true"))
            ("ckpt", "checkpoint to load before training or evaluation",
                cxxopts::value<std::string>()->default_value(""))
            ("diagnostics", "run the camera diagnostics on the first evaluation set",
                cxxopts::value<bool>()->default_value("true"))
            ("h,help", "help");
        auto args = options.parse(argc, argv);
        if (args.count("help")) {
            std::cout << options.help() << std::endl;
            return 0;
        }

        const std::string kind = args["model"].as<std::string>();
        const std::string out_dir = args["out"].as<std::string>();
        const int H = args["height"].as<int>(), W = args["width"].as<int>();
        const float min_d = args["min_depth"].as<float>(), max_d = args["max_depth"].as<float>();
        const int workers = args["workers"].as<int>(), seed = args["seed"].as<int>();
        const int epochs = args["epochs"].as<int>();
        fs::create_directories(out_dir);

        torch::manual_seed(seed);
        torch::set_num_threads(2);
        torch::Device device = selectDevice(args["device"].as<std::string>());

        DepthModel model = buildModel(kind, args["features"].as<int>(), max_d);
        if (!args["ckpt"].as<std::string>().empty()) {
            torch::load(model.mod, args["ckpt"].as<std::string>());
            std::cout << "Loaded checkpoint " << args["ckpt"].as<std::string>() << std::endl;
        }
        model.mod->to(device);
        std::cout << "Device: " << device << " | model: " << kind << " | parameters: "
                  << model.parameterCount() / 1e6 << "M" << std::endl;

        std::vector<std::pair<std::string, std::shared_ptr<LoaderPool>>> eval_sets;
        {
            std::stringstream ss(args["eval"].as<std::string>());
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (item.empty()) continue;
                auto eq = item.find('='), colon = item.rfind(':');
                if (eq == std::string::npos || colon == std::string::npos || colon < eq) {
                    throw std::runtime_error("--eval entries must look like name=manifest:split");
                }
                std::string name = item.substr(0, eq), manifest = item.substr(eq + 1, colon - eq - 1),
                            split = item.substr(colon + 1);
                eval_sets.emplace_back(name, std::make_shared<LoaderPool>(manifest, split, H, W, workers,
                                                                          nullptr, seed));
                std::cout << "Eval set " << name << ": " << eval_sets.back().second->size() << " images\n";
            }
        }

        TrainResult tr;
        if (epochs > 0) {
            AugmentationConfig aug;
            LoaderPool train_pool(args["train_manifest"].as<std::string>(), "train", H, W, workers,
                                  args["augment"].as<bool>() ? &aug : nullptr, seed);
            std::cout << "Train images: " << train_pool.size() << std::endl;

            TrainOptions o;
            o.optimizer = args["optimizer"].as<std::string>();
            o.lr = args["lr"].as<double>();
            o.weight_decay = args["weight_decay"].as<double>();
            o.lr_scheduler = args["lr_scheduler"].as<std::string>();
            o.warmup_epochs = args["warmup_epochs"].as<int>();
            o.lr_step_size = args["lr_step"].as<int>();
            o.lr_gamma = args["lr_gamma"].as<double>();
            o.epochs = epochs;
            o.batch = args["batch"].as<int>();
            o.max_steps = args["max_steps"].as<long>();
            o.max_minutes = args["max_minutes"].as<double>();
            o.seed = seed;
            o.min_depth = min_d;
            o.max_depth = max_d;
            o.val_interval = args["val_every"].as<int>();
            o.val_max_images = args["val_images"].as<int>();
            o.checkpoint_dir = out_dir;
            o.csv_path = out_dir + "/train_log.csv";
            tr = trainModel(model, train_pool, eval_sets.empty() ? nullptr : eval_sets[0].second.get(),
                            device, o);
            // The final weights are what the evaluation below measures
            torch::save(model.mod, out_dir + "/model.pt");
        }

        nlohmann::ordered_json js;
        js["model"] = kind;
        js["features"] = model.features;
        js["params_m"] = model.parameterCount() / 1e6;
        js["steps"] = tr.steps;
        js["skipped_batches"] = tr.skipped_batches;
        js["train_minutes"] = tr.minutes;
        js["img_per_s"] = tr.img_per_s;
        js["eval"] = nlohmann::ordered_json::object();
        for (auto& [name, pool] : eval_sets) {
            EvalOptions eo;
            eo.dump_dir = out_dir + "/panels_" + name;
            auto r = evaluateModel(model, *pool, device, min_d, max_d, eo);
            js["eval"][name] = r.json();
            std::cout << "[" << name << "] " << r.by_group["all"].json().dump() << std::endl;
        }
        if (args["diagnostics"].as<bool>() && !eval_sets.empty()) {
            js["diagnostics"] = runDiagnostics(model, *eval_sets[0].second, device, min_d, max_d);
        }
        std::ofstream(out_dir + "/results.json") << js.dump(2) << std::endl;
        std::cout << "Wrote " << out_dir << "/results.json" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
