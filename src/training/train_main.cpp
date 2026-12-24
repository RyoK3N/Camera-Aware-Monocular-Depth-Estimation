/**
 * @file train_main.cpp
 * @brief Train a depth estimation model from a YAML configuration.
 *
 * Usage:
 *   ./build/train --config configs/train_config.yaml
 *   ./build/train --config configs/train_config.yaml --experiment geometry_aware_full
 *   ./build/train --config configs/train_config.yaml --resume checkpoints/baseline_unet/last.pt
 *
 * Outputs (NAME is experiment.name):
 *   checkpoints/NAME/best.pt, last.pt (+ last_optim.pt, last_state.json), epoch_N.pt
 *   logs/NAME/metrics.csv, final_metrics.json
 *   runs/NAME/            TensorBoard event files
 */

#include <cxxopts.hpp>

#include "depth_engine.h"
#include "train_config.h"

using namespace camera_aware_depth;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    try {
        cxxopts::Options options("train", "Train depth estimation models");
        options.add_options()
            ("c,config", "Path to config file", cxxopts::value<std::string>()->default_value("configs/train_config.yaml"))
            ("e,experiment", "Entry of the config's `experiments` section to apply",
                cxxopts::value<std::string>()->default_value(""))
            ("r,resume", "Checkpoint to continue from", cxxopts::value<std::string>()->default_value(""))
            ("g,gpu", "CUDA device index", cxxopts::value<int>()->default_value("0"))
            ("device", "Override hardware.device (auto|cpu|mps|cuda)", cxxopts::value<std::string>()->default_value(""))
            ("epochs", "Override training.num_epochs", cxxopts::value<int>()->default_value("0"))
            ("d,debug", "Short run on a small part of the data", cxxopts::value<bool>()->default_value("false"))
            ("tensorboard", "Enable TensorBoard logging (use --tensorboard=false to disable)",
                cxxopts::value<bool>()->default_value("true"))
            ("h,help", "Print help");
        auto args = options.parse(argc, argv);
        if (args.count("help")) {
            std::cout << options.help() << std::endl;
            return 0;
        }

        const std::string config_path = args["config"].as<std::string>();
        std::cout << "Loading configuration from: " << config_path << "\n";
        RunConfig cfg = loadRunConfig(config_path, args["experiment"].as<std::string>());
        TrainOptions& o = cfg.train;
        if (!args["device"].as<std::string>().empty()) cfg.device = args["device"].as<std::string>();
        if (args["epochs"].as<int>() > 0) o.epochs = args["epochs"].as<int>();
        o.resume = args["resume"].as<std::string>();
        const bool use_tb = cfg.tensorboard && args["tensorboard"].as<bool>();

        const bool debug = cfg.debug || args["debug"].as<bool>();
        if (debug) {
            std::cout << "Debug mode: " << cfg.debug_epochs << " epochs on " << cfg.debug_train_samples
                      << " training and " << cfg.debug_val_samples << " validation images\n";
            o.epochs = cfg.debug_epochs;
            o.max_batches_per_epoch = std::max(1, cfg.debug_train_samples / o.batch);
            o.val_max_images = cfg.debug_val_samples;
            o.val_interval = 1;
            o.warmup_epochs = 0;
        }

        torch::manual_seed(o.seed);
        torch::set_num_threads(std::max(1, cfg.cpu_threads));
        torch::Device device = selectDevice(cfg.device, args["gpu"].as<int>());

        DepthModel model = buildModel(cfg.model_kind, cfg.features, o.max_depth);
        model.mod->to(device);

        std::cout << "\nExperiment: " << cfg.experiment_name << "\n"
                  << "  Model: " << cfg.model_kind << " (" << cfg.features << " features, "
                  << model.parameterCount() / 1e6 << "M parameters)\n"
                  << "  Device: " << device << "\n"
                  << "  Optimizer: " << o.optimizer << ", lr " << o.lr << ", schedule " << o.lr_scheduler
                  << ", warmup " << o.warmup_epochs << " epochs\n"
                  << "  Batch size: " << o.batch << ", epochs: " << o.epochs << "\n"
                  << "  Loss weights: si " << o.si_weight << ", grad " << o.grad_weight << ", smooth "
                  << o.smooth_weight << ", point " << o.point_weight << "\n\n";

        LoaderPool train_pool(cfg.manifest_path, cfg.train_split, cfg.height, cfg.width, cfg.workers,
                              cfg.augment ? &cfg.augmentation : nullptr, o.seed, cfg.sensors);
        LoaderPool val_pool(cfg.manifest_path, cfg.val_split, cfg.height, cfg.width, cfg.workers, nullptr,
                            o.seed, cfg.sensors);
        std::cout << "Training images: " << train_pool.size() << " (" << cfg.train_split << ")\n"
                  << "Validation images: " << val_pool.size() << " (" << cfg.val_split << ")\n\n";

        std::unique_ptr<TensorBoardLoggerV2> tb;
        if (use_tb) {
            tb = std::make_unique<TensorBoardLoggerV2>(cfg.tensorboard_dir + "/" + cfg.experiment_name);
            std::ostringstream arch;
            arch << "Model: " << cfg.model_kind << "  \nFeatures: " << cfg.features << "  \nParameters: "
                 << model.parameterCount() << "  \nInput: " << cfg.height << "x" << cfg.width;
            tb->addText("model/architecture", arch.str(), 0);
        }

        TrainResult r = trainModel(model, train_pool, &val_pool, device, o, tb.get());

        // Final numbers come from the best checkpoint on the whole validation
        // split (in a debug run: on the debug validation images)
        const std::string best_path = o.checkpoint_dir + "/best.pt";
        if (fs::exists(best_path)) {
            torch::load(model.mod, best_path);
            model.mod->to(device);
        }
        EvalOptions eo;
        eo.batch = o.batch;
        if (debug) eo.max_images = cfg.debug_val_samples;
        auto final_eval = evaluateModel(model, val_pool, device, o.min_depth, o.max_depth, eo);
        auto fm = final_eval.by_group["all"].means();

        nlohmann::ordered_json js;
        js["experiment"] = cfg.experiment_name;
        js["model"] = cfg.model_kind;
        js["features"] = cfg.features;
        js["params_m"] = model.parameterCount() / 1e6;
        js["epochs_run"] = r.epochs_run;
        js["steps"] = r.steps;
        js["skipped_batches"] = r.skipped_batches;
        js["stopped_early"] = r.stopped_early;
        js["best_epoch"] = r.best_epoch;
        js["train_minutes"] = r.minutes;
        js["validation"] = final_eval.json();
        const std::string final_path = cfg.log_dir + "/" + cfg.experiment_name + "/final_metrics.json";
        fs::create_directories(fs::path(final_path).parent_path());
        std::ofstream(final_path) << js.dump(2) << std::endl;

        if (tb) {
            std::map<std::string, float> hparams = {
                {"learning_rate", static_cast<float>(o.lr)}, {"batch_size", static_cast<float>(o.batch)},
                {"weight_decay", static_cast<float>(o.weight_decay)},
                {"init_features", static_cast<float>(cfg.features)},
                {"num_epochs", static_cast<float>(r.epochs_run)}};
            std::map<std::string, float> metrics = {
                {"hparams/abs_rel", static_cast<float>(fm["abs_rel"])},
                {"hparams/rmse", static_cast<float>(fm["rmse"])},
                {"hparams/d1", static_cast<float>(fm["d1"])}};
            tb->addHParams(hparams, metrics);
        }

        std::cout << "\nTraining finished: " << r.epochs_run << " epochs, " << r.steps << " steps, "
                  << std::fixed << std::setprecision(1) << r.minutes << " min\n"
                  << "Best epoch " << r.best_epoch << " | validation " << final_eval.by_group["all"].json().dump()
                  << "\nCheckpoints: " << o.checkpoint_dir << "\nMetrics: " << o.csv_path << " and " << final_path
                  << "\n";
        if (tb) std::cout << "TensorBoard: tensorboard --logdir " << cfg.tensorboard_dir << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
