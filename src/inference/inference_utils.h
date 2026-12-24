#ifndef INFERENCE_UTILS_H
#define INFERENCE_UTILS_H

/**
 * @file inference_utils.h
 * @brief Helpers shared by the `evaluate`, `infer` and `visualize` programs:
 *        resolving the model from the command line, loading an image with its
 *        intrinsics, and writing depth maps and point clouds.
 */

#include <cxxopts.hpp>

#include "../training/depth_engine.h"
#include "../training/train_config.h"

namespace camera_aware_depth {

/// What is needed to rebuild the network of a checkpoint
struct ModelSpec {
    std::string kind = "baseline";
    int features = 64;
    int height = 240, width = 320;
    float min_depth = 0.1f, max_depth = 10.0f;
    std::string device = "auto";
    std::string manifest = "./data/manifests/sunrgbd_split.json";
    std::string split = "test";
    std::vector<std::string> sensors;
    int batch = 16, workers = 8, seed = 42;
};

/// Options every program uses to describe the model
inline void addModelOptions(cxxopts::Options& options) {
    options.add_options("Model")
        ("c,checkpoint", "Model checkpoint (best.pt or last.pt of `train`, model.pt of `bench`)",
            cxxopts::value<std::string>())
        ("g,config", "Training config (YAML); gives model, width, input size and depth range",
            cxxopts::value<std::string>()->default_value(""))
        ("e,experiment", "Entry of the config's `experiments` section used for training",
            cxxopts::value<std::string>()->default_value(""))
        ("model", "Model name when no config is given: baseline|intrinsics|intrinsics_att|geometry|"
                  "geometry_nopcl|geometry_noatt|geometry_rays",
            cxxopts::value<std::string>()->default_value(""))
        ("features", "Width of the first level (overrides the config)", cxxopts::value<int>()->default_value("0"))
        ("height", "Network input height (overrides the config)", cxxopts::value<int>()->default_value("0"))
        ("width", "Network input width (overrides the config)", cxxopts::value<int>()->default_value("0"))
        ("max-depth", "Largest depth in metres (overrides the config)",
            cxxopts::value<float>()->default_value("0"))
        ("device", "auto|cpu|mps|cuda (overrides the config)", cxxopts::value<std::string>()->default_value(""));
}

/// Model description from --config/--experiment, then overridden by the explicit options
inline ModelSpec resolveModelSpec(const cxxopts::ParseResult& args) {
    ModelSpec s;
    const std::string config = args["config"].as<std::string>();
    if (!config.empty()) {
        RunConfig cfg = loadRunConfig(config, args["experiment"].as<std::string>());
        s.kind = cfg.model_kind;
        s.features = cfg.features;
        s.height = cfg.height;
        s.width = cfg.width;
        s.min_depth = cfg.train.min_depth;
        s.max_depth = cfg.train.max_depth;
        s.device = cfg.device;
        s.manifest = cfg.manifest_path;
        s.split = cfg.val_split;
        s.sensors = cfg.sensors;
        s.batch = cfg.train.batch;
        s.workers = cfg.workers;
        s.seed = cfg.train.seed;
    } else if (args["model"].as<std::string>().empty()) {
        throw std::runtime_error("Give either --config (and --experiment) or --model and --features");
    }
    if (!args["model"].as<std::string>().empty()) s.kind = args["model"].as<std::string>();
    if (args["features"].as<int>() > 0) s.features = args["features"].as<int>();
    if (args["height"].as<int>() > 0) s.height = args["height"].as<int>();
    if (args["width"].as<int>() > 0) s.width = args["width"].as<int>();
    if (args["max-depth"].as<float>() > 0) s.max_depth = args["max-depth"].as<float>();
    if (!args["device"].as<std::string>().empty()) s.device = args["device"].as<std::string>();
    if (s.height % 16 != 0 || s.width % 16 != 0) {
        throw std::runtime_error("The network input size must be divisible by 16");
    }
    return s;
}

/// Build the network of `spec`, load the checkpoint, move it to the device, set evaluation mode
inline DepthModel loadModel(const ModelSpec& spec, const std::string& checkpoint, torch::Device device) {
    DepthModel model = buildModel(spec.kind, spec.features, spec.max_depth);
    try {
        torch::load(model.mod, checkpoint);
    } catch (const std::exception& e) {
        throw std::runtime_error("Cannot load '" + checkpoint + "' as model '" + spec.kind + "' with " +
                                 std::to_string(spec.features) +
                                 " features. The model name and width must be those used for training. (" +
                                 std::string(e.what()).substr(0, std::string(e.what()).find('\n')) + ")");
    }
    model.mod->to(device);
    model.mod->eval();
    return model;
}

// ----------------------------------------------------------------------------
// Camera of an arbitrary image
// ----------------------------------------------------------------------------
inline void addCameraOptions(cxxopts::Options& options) {
    options.add_options("Camera of the input image (pixels of the original image)")
        ("fx", "Focal length in x", cxxopts::value<float>()->default_value("0"))
        ("fy", "Focal length in y (default: fx)", cxxopts::value<float>()->default_value("0"))
        ("cx", "Principal point x (default: image centre)", cxxopts::value<float>()->default_value("-1"))
        ("cy", "Principal point y (default: image centre)", cxxopts::value<float>()->default_value("-1"))
        ("fov", "Horizontal field of view in degrees, used when fx is not given",
            cxxopts::value<float>()->default_value("0"))
        ("intrinsics-file", "Text file with the 3x3 matrix K, nine numbers row by row "
                            "(the format of SUN RGB-D's intrinsics.txt)",
            cxxopts::value<std::string>()->default_value(""));
}

/**
 * @brief Intrinsics (3, 3) of an image of size (h, w) from the camera options.
 *
 * Order of precedence: --intrinsics-file, --fx (with --fy, --cx, --cy), --fov.
 * `given` is false when none was passed; the matrix then describes a 60 degree
 * horizontal field of view and must not be used by a camera-aware model.
 */
inline torch::Tensor cameraFromOptions(const cxxopts::ParseResult& args, int h, int w, bool& given) {
    auto K = torch::eye(3);
    given = true;
    const std::string file = args["intrinsics-file"].as<std::string>();
    if (!file.empty()) {
        std::ifstream in(file);
        if (!in) throw std::runtime_error("Cannot open " + file);
        std::vector<float> v;
        float x;
        while (in >> x) v.push_back(x);
        if (v.size() < 9) throw std::runtime_error(file + " does not contain nine numbers");
        for (int i = 0; i < 9; ++i) K[i / 3][i % 3] = v[i];
        return K;
    }
    float fx = args["fx"].as<float>(), fy = args["fy"].as<float>();
    if (fx <= 0) {
        float fov = args["fov"].as<float>();
        if (fov <= 0) {
            given = false;
            fov = 60.0f;
        }
        fx = 0.5f * w / std::tan(0.5f * fov * static_cast<float>(M_PI) / 180.0f);
    }
    if (fy <= 0) fy = fx;
    const float cx = args["cx"].as<float>() >= 0 ? args["cx"].as<float>() : 0.5f * (w - 1);
    const float cy = args["cy"].as<float>() >= 0 ? args["cy"].as<float>() : 0.5f * (h - 1);
    K[0][0] = fx;
    K[1][1] = fy;
    K[0][2] = cx;
    K[1][2] = cy;
    return K;
}

/// One input of the network on the CPU
struct InputSample {
    std::string name;
    torch::Tensor rgb;    // (3, H, W) in [0, 1]
    torch::Tensor K;      // (3, 3) for the network resolution
    torch::Tensor depth;  // (1, H, W) in metres, 0 = no ground truth; undefined when not available
    std::string sensor;
    int original_height = 0, original_width = 0;
};

/// Read an image file as an RGB tensor (3, h, w) in [0, 1]
inline torch::Tensor readImage(const std::string& path) {
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) throw std::runtime_error("Cannot read image " + path);
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    auto t = torch::from_blob(rgb.data, {rgb.rows, rgb.cols, 3}, torch::kU8).clone();
    return t.permute({2, 0, 1}).to(torch::kFloat32) / 255.0f;
}

/**
 * @brief Load an image and bring it to the network resolution exactly as the
 *        training loader does (anti-aliased bilinear resize, intrinsics updated
 *        with the pixel-centre convention).
 * @param K_original intrinsics of the image file at its own resolution
 */
inline InputSample loadImageSample(const std::string& path, const torch::Tensor& K_original, int H, int W) {
    InputSample s;
    s.name = std::filesystem::path(path).stem().string();
    auto rgb = readImage(path);
    s.original_height = static_cast<int>(rgb.size(1));
    s.original_width = static_cast<int>(rgb.size(2));
    s.rgb = resizeImageAntialiased(rgb, H, W);
    s.K = resizeIntrinsics(K_original, rgb.size(1), rgb.size(2), H, W);
    return s;
}

inline bool isImageFile(const std::filesystem::path& p) {
    std::string e = p.extension().string();
    std::transform(e.begin(), e.end(), e.begin(), ::tolower);
    return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp";
}

/// Image files of a directory (sorted), or the file itself
inline std::vector<std::string> listImages(const std::string& input) {
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    if (fs::is_directory(input)) {
        for (auto& e : fs::directory_iterator(input)) {
            if (e.is_regular_file() && isImageFile(e.path())) out.push_back(e.path().string());
        }
        std::sort(out.begin(), out.end());
    } else if (fs::exists(input)) {
        out.push_back(input);
    }
    if (out.empty()) throw std::runtime_error("No image found at " + input);
    return out;
}

/// Depth prediction (1, H, W) on the CPU for one sample; `K_network` defaults to the sample's K
inline torch::Tensor predictDepth(DepthModel& model, const InputSample& s, torch::Device device,
                                  torch::optional<torch::Tensor> K_network = torch::nullopt) {
    torch::NoGradGuard ng;
    auto rgb = s.rgb.unsqueeze(0).to(device);
    auto K = (K_network.has_value() ? K_network.value() : s.K).unsqueeze(0).to(device);
    auto rays = raysFromIntrinsics(K, rgb.size(2), rgb.size(3));
    return model.fwd(rgb, rays, intrinsicsVector(K)).squeeze(0).to(torch::kCPU);
}

// ----------------------------------------------------------------------------
// Output files
// ----------------------------------------------------------------------------
/// Depth (1, H, W) or (H, W) in metres as a 16-bit PNG in millimetres (0 = no value)
inline void writeDepthPng(const std::string& path, torch::Tensor depth) {
    depth = depth.squeeze().cpu();
    auto mm = torch::clamp(torch::round(depth * 1000.0), 0, 65535).to(torch::kInt32).contiguous();
    cv::Mat m32(static_cast<int>(mm.size(0)), static_cast<int>(mm.size(1)), CV_32SC1, mm.data_ptr());
    cv::Mat m16;
    m32.convertTo(m16, CV_16UC1);
    if (!cv::imwrite(path, m16)) throw std::runtime_error("Cannot write " + path);
}

/**
 * @brief Back-project a depth map to camera coordinates.
 *
 * Depth is the z coordinate, so the point of pixel (u, v) with unit ray r is
 * P = d * r / r_z = d * ((u - cx) / fx, (v - cy) / fy, 1).
 * @return points (3, H, W); x to the right, y down, z forward, in metres
 */
inline torch::Tensor backProject(torch::Tensor depth, const torch::Tensor& K) {
    depth = depth.squeeze().cpu();
    auto rays = raysFromIntrinsics(K.unsqueeze(0).cpu(), static_cast<int>(depth.size(0)),
                                   static_cast<int>(depth.size(1))).squeeze(0);
    return rays / rays[2].unsqueeze(0) * depth.unsqueeze(0);
}

/// Coloured point cloud as an ASCII PLY file; pixels with depth <= 0 are left out
inline size_t writePointCloudPly(const std::string& path, torch::Tensor depth, const torch::Tensor& K,
                                 torch::Tensor rgb) {
    depth = depth.squeeze().cpu();
    auto P = backProject(depth, K).permute({1, 2, 0}).contiguous();
    auto C = torch::clamp(rgb.cpu().permute({1, 2, 0}) * 255.0, 0, 255).to(torch::kU8).contiguous();
    auto valid = (depth > 0).contiguous();
    const int64_t n = depth.numel();
    const float* p = P.data_ptr<float>();
    const uint8_t* c = C.data_ptr<uint8_t>();
    const bool* v = valid.data_ptr<bool>();
    size_t count = 0;
    for (int64_t i = 0; i < n; ++i) count += v[i] ? 1 : 0;

    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write " + path);
    out << "ply\nformat ascii 1.0\nelement vertex " << count
        << "\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    out << std::fixed << std::setprecision(4);
    for (int64_t i = 0; i < n; ++i) {
        if (!v[i]) continue;
        out << p[3 * i] << ' ' << p[3 * i + 1] << ' ' << p[3 * i + 2] << ' ' << static_cast<int>(c[3 * i])
            << ' ' << static_cast<int>(c[3 * i + 1]) << ' ' << static_cast<int>(c[3 * i + 2]) << '\n';
    }
    return count;
}

} // namespace camera_aware_depth

#endif // INFERENCE_UTILS_H
