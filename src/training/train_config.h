#ifndef TRAIN_CONFIG_H
#define TRAIN_CONFIG_H

/**
 * @file train_config.h
 * @brief YAML configuration shared by `train` and `evaluate`.
 */

#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

#include "../data/sunrgbd_loader.h"
#include "depth_engine.h"

namespace camera_aware_depth {

struct RunConfig {
    std::string experiment_name = "experiment";

    // Model
    std::string model_kind = "baseline";
    int features = 64;

    // Data
    std::string manifest_path = "./data/manifests/sunrgbd_split.json";
    std::string train_split = "train";
    std::string val_split = "test";
    std::vector<std::string> sensors;  // empty = all
    int height = 240, width = 320;
    int workers = 8;
    bool augment = true;
    AugmentationConfig augmentation;

    // Hardware
    std::string device = "auto";
    int cpu_threads = 2;

    // Optimisation, schedule, loss, checkpoints
    TrainOptions train;

    // Logging
    std::string log_dir = "./logs";
    bool tensorboard = true;
    std::string tensorboard_dir = "./runs";

    // Debug run
    bool debug = false;
    int debug_epochs = 2;
    int debug_train_samples = 100;
    int debug_val_samples = 50;
};

namespace config_detail {

/// Recursive merge: maps are merged key by key, everything else is replaced
inline YAML::Node merge(const YAML::Node& base, const YAML::Node& over) {
    if (!base.IsMap() || !over.IsMap()) return YAML::Clone(over);
    YAML::Node out = YAML::Clone(base);
    for (const auto& kv : over) {
        const std::string key = kv.first.as<std::string>();
        if (out[key]) {
            out[key] = merge(out[key], kv.second);
        } else {
            out[key] = YAML::Clone(kv.second);
        }
    }
    return out;
}

inline std::string modelKind(const YAML::Node& model) {
    const std::string arch = model["architecture"].as<std::string>("baseline_unet");
    if (arch == "baseline_unet") return "baseline";
    if (arch == "intrinsics_unet") {
        return model["use_attention"].as<bool>(false) ? "intrinsics_att" : "intrinsics";
    }
    if (arch == "geometry_aware") {
        bool pcl = model["use_pcl"].as<bool>(true), att = model["use_attention"].as<bool>(true);
        if (pcl && att) return "geometry";
        if (pcl) return "geometry_noatt";
        if (att) return "geometry_nopcl";
        return "geometry_rays";
    }
    throw std::runtime_error("Unknown model.architecture '" + arch +
                             "' (use baseline_unet, intrinsics_unet or geometry_aware)");
}

} // namespace config_detail

/**
 * @brief Read a training config
 *
 * @param experiment Optional key of the `experiments` section; its content is
 *        merged over the top-level settings, so an experiment can override any
 *        value (model, data, optimisation, ...).
 */
inline RunConfig loadRunConfig(const std::string& path, const std::string& experiment = "") {
    YAML::Node cfg = YAML::LoadFile(path);
    if (!experiment.empty()) {
        if (!cfg["experiments"] || !cfg["experiments"][experiment]) {
            throw std::runtime_error("Experiment '" + experiment + "' is not defined in " + path);
        }
        YAML::Node over = YAML::Clone(cfg["experiments"][experiment]);
        cfg = config_detail::merge(cfg, over);
        if (!over["experiment"] || !over["experiment"]["name"]) cfg["experiment"]["name"] = experiment;
    }

    RunConfig c;
    TrainOptions& t = c.train;

    if (auto n = cfg["experiment"]) {
        c.experiment_name = n["name"].as<std::string>(c.experiment_name);
        t.seed = n["seed"].as<int>(t.seed);
    }
    if (auto n = cfg["model"]) {
        c.model_kind = config_detail::modelKind(n);
        c.features = n["init_features"].as<int>(c.features);
        t.max_depth = n["max_depth"].as<float>(t.max_depth);
    }
    if (auto n = cfg["data"]) {
        c.manifest_path = n["manifest_path"].as<std::string>(c.manifest_path);
        c.train_split = n["train_split"].as<std::string>(c.train_split);
        c.val_split = n["val_split"].as<std::string>(c.val_split);
        if (n["sensor_types"]) c.sensors = n["sensor_types"].as<std::vector<std::string>>();
        c.height = n["input_height"].as<int>(c.height);
        c.width = n["input_width"].as<int>(c.width);
        if (auto a = n["augmentation"]) {
            AugmentationConfig& g = c.augmentation;
            c.augment = a["enabled"].as<bool>(true);
            g.enable_random_crop = a["random_crop"].as<bool>(g.enable_random_crop);
            g.crop_scale_min = a["crop_scale_min"].as<float>(g.crop_scale_min);
            g.crop_scale_max = a["crop_scale_max"].as<float>(g.crop_scale_max);
            g.enable_horizontal_flip = a["horizontal_flip"].as<bool>(g.enable_horizontal_flip);
            g.horizontal_flip_prob = a["flip_probability"].as<float>(g.horizontal_flip_prob);
            g.enable_color_jitter = a["color_jitter"].as<bool>(g.enable_color_jitter);
            g.brightness_delta = a["brightness"].as<float>(g.brightness_delta);
            g.contrast_delta = a["contrast"].as<float>(g.contrast_delta);
        }
    }
    if (auto n = cfg["optimization"]) {
        t.optimizer = n["optimizer"].as<std::string>(t.optimizer);
        t.lr = n["learning_rate"].as<double>(t.lr);
        t.weight_decay = n["weight_decay"].as<double>(t.weight_decay);
        if (auto a = n["adam"]) {
            if (a["betas"]) {
                auto betas = a["betas"].as<std::vector<double>>();
                if (betas.size() == 2) { t.beta1 = betas[0]; t.beta2 = betas[1]; }
            }
            t.adam_eps = a["eps"].as<double>(t.adam_eps);
        }
        if (auto s = n["sgd"]) t.sgd_momentum = s["momentum"].as<double>(t.sgd_momentum);
        t.lr_scheduler = n["lr_scheduler"].as<std::string>(t.lr_scheduler);
        t.lr_step_size = n["lr_step_size"].as<int>(t.lr_step_size);
        t.lr_gamma = n["lr_gamma"].as<double>(t.lr_gamma);
        t.lr_min = n["lr_min"].as<double>(t.lr_min);
        t.warmup_epochs = n["lr_warmup_epochs"].as<int>(t.warmup_epochs);
        t.grad_clip = n["gradient_clip"].as<bool>(t.grad_clip);
        t.grad_clip_value = n["gradient_clip_value"].as<double>(t.grad_clip_value);
    }
    if (auto n = cfg["loss"]) {
        t.si_weight = n["si_weight"].as<float>(t.si_weight);
        t.grad_weight = n["grad_weight"].as<float>(t.grad_weight);
        t.smooth_weight = n["smooth_weight"].as<float>(t.smooth_weight);
        t.point_weight = n["point_weight"].as<float>(t.point_weight);
        t.min_depth = n["min_depth"].as<float>(t.min_depth);
        t.max_depth = n["max_depth"].as<float>(t.max_depth);
    }
    if (auto n = cfg["training"]) {
        t.epochs = n["num_epochs"].as<int>(t.epochs);
        t.batch = n["batch_size"].as<int>(t.batch);
        c.workers = n["num_workers"].as<int>(c.workers);
        t.log_interval = n["log_interval"].as<int>(t.log_interval);
        t.val_interval = n["val_interval"].as<int>(t.val_interval);
    }
    if (auto n = cfg["validation"]) {
        t.monitor = n["primary_metric"].as<std::string>(t.monitor);
        t.monitor_lower_is_better = n["metric_mode"].as<std::string>("min") == "min";
        t.val_max_images = n["max_images"].as<int>(0);
    }
    if (auto n = cfg["checkpointing"]) {
        t.checkpoint_dir = n["checkpoint_dir"].as<std::string>("./checkpoints");
        t.save_interval = n["save_interval"].as<int>(t.save_interval);
        t.keep_last_n = n["keep_last_n"].as<int>(t.keep_last_n);
    } else {
        t.checkpoint_dir = "./checkpoints";
    }
    if (auto n = cfg["early_stopping"]) {
        t.early_stopping = n["enabled"].as<bool>(t.early_stopping);
        t.patience = n["patience"].as<int>(t.patience);
        t.min_delta = n["min_delta"].as<double>(t.min_delta);
    }
    if (auto n = cfg["logging"]) {
        c.log_dir = n["log_dir"].as<std::string>(c.log_dir);
        if (auto tb = n["tensorboard"]) {
            c.tensorboard = tb["enabled"].as<bool>(c.tensorboard);
            c.tensorboard_dir = tb["tensorboard_dir"].as<std::string>(c.tensorboard_dir);
            t.viz_interval = tb["log_image_interval"].as<int>(t.viz_interval);
            t.num_viz_samples = tb["num_images"].as<int>(t.num_viz_samples);
            t.histogram_interval = tb["log_histogram_interval"].as<int>(t.histogram_interval);
        }
    }
    if (auto n = cfg["hardware"]) {
        c.device = n["device"].as<std::string>(c.device);
        c.cpu_threads = n["num_threads"].as<int>(c.cpu_threads);
    }
    if (auto n = cfg["debug"]) {
        c.debug = n["enabled"].as<bool>(false);
        c.debug_epochs = n["num_epochs"].as<int>(c.debug_epochs);
        c.debug_train_samples = n["num_train_samples"].as<int>(c.debug_train_samples);
        c.debug_val_samples = n["num_val_samples"].as<int>(c.debug_val_samples);
    }

    t.checkpoint_dir += "/" + c.experiment_name;
    t.csv_path = c.log_dir + "/" + c.experiment_name + "/metrics.csv";
    return c;
}

} // namespace camera_aware_depth

#endif // TRAIN_CONFIG_H
