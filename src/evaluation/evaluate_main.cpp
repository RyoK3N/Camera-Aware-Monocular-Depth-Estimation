/**
 * @file evaluate_main.cpp
 * @brief Evaluate a trained checkpoint.
 *
 * Loads the checkpoint and writes to the output directory
 *
 *   results.json            metrics overall and per sensor, camera diagnostics
 *   metrics.csv             the same metrics as a table (one row per set and sensor)
 *   report.md               the table in Markdown
 *   per_image_<set>.csv     metrics of every image (input of scripts/compare_results.py)
 *   panels_<set>/           image | ground truth | prediction | error for a few images
 *
 * A checkpoint of `train` is described by the config used for training:
 *   ./build/evaluate --checkpoint checkpoints/baseline_unet/best.pt \
 *       --config configs/train_config.yaml --output results/eval_baseline
 *
 * A checkpoint of `bench` is described by the model name and width:
 *   ./build/evaluate --checkpoint results/run/model.pt --model geometry --features 32 \
 *       --output results/eval_geometry
 *
 * Other datasets in the same layout are added with --eval, for example
 *   --eval "scannet=data/manifests/scannet.json:test,diode=data/manifests/diode_indoor.json:test"
 */

#include "../inference/inference_utils.h"

using namespace camera_aware_depth;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    try {
        cxxopts::Options options("evaluate", "Evaluate a depth estimation checkpoint");
        addModelOptions(options);
        options.add_options("Evaluation")
            ("o,output", "Output directory", cxxopts::value<std::string>()->default_value("results/eval"))
            ("manifest", "Dataset manifest (default: the one of the config)",
                cxxopts::value<std::string>()->default_value(""))
            ("split", "Dataset split (default: the validation split of the config)",
                cxxopts::value<std::string>()->default_value(""))
            ("eval", "Extra evaluation sets, comma list name=manifest:split",
                cxxopts::value<std::string>()->default_value(""))
            ("max-images", "Evaluate an evenly spaced subset of this many images per set (0 = all)",
                cxxopts::value<int>()->default_value("0"))
            ("no-diagnostics", "Skip the camera diagnostics")
            ("h,help", "Print usage");
        auto args = options.parse(argc, argv);
        if (args.count("help")) {
            std::cout << options.help() << std::endl;
            return 0;
        }
        if (!args.count("checkpoint")) {
            std::cerr << "Error: --checkpoint is required\n" << options.help() << std::endl;
            return 1;
        }

        ModelSpec spec = resolveModelSpec(args);
        if (!args["manifest"].as<std::string>().empty()) spec.manifest = args["manifest"].as<std::string>();
        if (!args["split"].as<std::string>().empty()) spec.split = args["split"].as<std::string>();
        const std::string out_dir = args["output"].as<std::string>();
        fs::create_directories(out_dir);

        torch::Device device = selectDevice(spec.device);
        DepthModel model = loadModel(spec, args["checkpoint"].as<std::string>(), device);
        std::cout << "Device: " << device << " | model: " << spec.kind << " (" << spec.features
                  << " features, " << model.parameterCount() / 1e6 << "M parameters)" << std::endl;

        std::vector<std::pair<std::string, std::shared_ptr<LoaderPool>>> sets;
        sets.emplace_back(spec.split, std::make_shared<LoaderPool>(
            spec.manifest, spec.split, spec.height, spec.width, spec.workers, nullptr, spec.seed, spec.sensors));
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
                    item.substr(eq + 1, colon - eq - 1), item.substr(colon + 1), spec.height, spec.width,
                    spec.workers, nullptr, spec.seed));
            }
        }

        const std::vector<std::string> columns = {"abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "d1", "d2",
                                                  "d3", "silog", "abs_rel_medscaled", "d1_medscaled",
                                                  "scale_err_log", "mean_pred", "mean_gt"};
        std::ofstream csv(out_dir + "/metrics.csv");
        csv << "set,group,images";
        for (auto& c : columns) csv << ',' << c;
        csv << '\n';
        std::ofstream md(out_dir + "/report.md");
        md << "# Evaluation of `" << args["checkpoint"].as<std::string>() << "`\n\n"
           << "Model `" << spec.kind << "`, " << spec.features << " features, "
           << model.parameterCount() / 1e6 << " M parameters, input " << spec.width << " x " << spec.height
           << ", depth range " << spec.min_depth << " to " << spec.max_depth << " m.\n\n"
           << "Every metric is computed per image and averaged over images. `AbsRel (median-scaled)` is "
              "computed after multiplying each prediction by median(ground truth) / median(prediction), so it "
              "measures the relative structure without the global scale.\n";

        nlohmann::ordered_json js;
        js["checkpoint"] = args["checkpoint"].as<std::string>();
        js["model"] = spec.kind;
        js["features"] = spec.features;
        js["params_m"] = model.parameterCount() / 1e6;
        js["eval"] = nlohmann::ordered_json::object();
        for (auto& [name, pool] : sets) {
            EvalOptions eo;
            eo.batch = spec.batch;
            eo.max_images = static_cast<size_t>(std::max(0, args["max-images"].as<int>()));
            eo.dump_dir = out_dir + "/panels_" + name;
            eo.per_image_csv = out_dir + "/per_image_" + name + ".csv";
            auto r = evaluateModel(model, *pool, device, spec.min_depth, spec.max_depth, eo);
            js["eval"][name] = r.json();
            std::cout << "[" << name << "] " << r.by_group["all"].n << " images: "
                      << r.by_group["all"].json().dump() << std::endl;

            md << "\n## Set `" << name << "`\n\n"
               << "| Group | Images | AbsRel | SqRel | RMSE (m) | RMSE log | log10 | d<1.25 | d<1.25^2 | d<1.25^3 "
                  "| SILog | AbsRel (median-scaled) |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n";
            std::vector<std::string> groups = {"all"};
            for (auto& [g, v] : r.by_group) {
                if (g != "all") groups.push_back(g);
            }
            for (auto& g : groups) {
                auto m = r.by_group[g].means();
                csv << name << ',' << g << ',' << r.by_group[g].n;
                for (auto& c : columns) csv << ',' << m[c];
                csv << '\n';
                md << "| " << g << " | " << r.by_group[g].n << std::fixed << std::setprecision(3);
                for (const char* c : {"abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "d1", "d2", "d3"}) {
                    md << " | " << m[c];
                }
                md << " | " << std::setprecision(2) << m["silog"] << " | " << std::setprecision(3)
                   << m["abs_rel_medscaled"] << " |\n";
                md.unsetf(std::ios::floatfield);
            }
        }
        if (!args.count("no-diagnostics")) {
            js["diagnostics"] = runDiagnostics(model, *sets[0].second, device, spec.min_depth, spec.max_depth);
            md << "\n## Camera diagnostics on `" << sets[0].first << "`\n\n"
               << "`zoom_z`: centre crop by z and resize back with the intrinsics updated. `kscale_s`: image "
                  "unchanged, focal length given to the network multiplied by s. `zoom_1.5_wrongK`: zoomed "
                  "image with the original focal length. `batch1`: batch size 1, which must reproduce "
                  "`zoom_1`.\n\n| Test | Images | AbsRel | d<1.25 | AbsRel (median-scaled) | Mean prediction (m) "
                  "| Mean ground truth (m) |\n|---|---|---|---|---|---|---|\n";
            for (auto& [test, v] : js["diagnostics"].items()) {
                md << "| " << test << " | " << v["n"] << std::fixed << std::setprecision(3);
                for (const char* c : {"abs_rel", "d1", "abs_rel_medscaled", "mean_pred", "mean_gt"}) {
                    md << " | " << v[c].get<double>();
                }
                md << " |\n";
                md.unsetf(std::ios::floatfield);
            }
        }
        std::ofstream(out_dir + "/results.json") << js.dump(2) << std::endl;
        std::cout << "Wrote results.json, metrics.csv, report.md and per-image metrics to " << out_dir << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
