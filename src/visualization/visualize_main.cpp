/**
 * @file visualize_main.cpp
 * @brief Figures of what each camera component of a trained network does on single images.
 *
 * For every selected image the program writes a directory with
 *
 *   depth.png              image, ground truth, prediction, error
 *   rays.png               ray field on the image and the three ray components
 *   ray_scales.png         ray maps at the four decoder scales
 *   top_view.png           back-projected scene from above with the rays cast from the camera
 *   film.png               FiLM gamma and beta of every block             (camera-aware models)
 *   film_sweep.png         FiLM strength against the focal length         (camera-aware models)
 *   focal_sweep.png        prediction against the focal length            (camera-aware models)
 *   attention_spatial.png  spatial attention gates                        (models with CBAM)
 *   attention_channel.png  channel attention gates                        (models with CBAM)
 *   correction.png         perspective correction layers                  (models with these layers)
 *   ray_ablation.png       prediction without the ray map                 (geometry models)
 *   summary.json           the numbers behind the figures
 *
 * and an index.html in the output directory that shows all of them.
 *
 * Images of a dataset split (with ground truth):
 *   ./build/visualize --checkpoint checkpoints/geometry_aware_full/best.pt \
 *       --config configs/train_config.yaml --experiment geometry_aware_full --num 4 --output results/viz
 *
 * An image of my own (the camera must be given for camera-aware models):
 *   ./build/visualize --checkpoint results/run/model.pt --model geometry --features 32 \
 *       --image photo.jpg --fov 60 --output results/viz_photo
 */

#include "feature_viz.h"

using namespace camera_aware_depth;
namespace fs = std::filesystem;

namespace {

std::vector<size_t> parseIndices(const std::string& text) {
    std::vector<size_t> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<size_t>(std::stoul(item)));
    }
    return out;
}

void save(const std::string& dir, const std::string& file, const cv::Mat& img, std::vector<std::string>& written) {
    if (!cv::imwrite(dir + "/" + file, img)) throw std::runtime_error("Cannot write " + dir + "/" + file);
    written.push_back(file);
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        cxxopts::Options options("visualize", "Visualise the camera components of a depth network on single images");
        addModelOptions(options);
        addCameraOptions(options);
        options.add_options("Input")
            ("image", "Image file or directory; without it, images of the dataset split are used",
                cxxopts::value<std::string>()->default_value(""))
            ("manifest", "Dataset manifest (default: the one of the config)",
                cxxopts::value<std::string>()->default_value(""))
            ("split", "Dataset split (default: the validation split of the config)",
                cxxopts::value<std::string>()->default_value(""))
            ("indices", "Comma list of sample indices of the split", cxxopts::value<std::string>()->default_value(""))
            ("num", "Number of evenly spaced samples when --indices is not given",
                cxxopts::value<int>()->default_value("4"));
        options.add_options("Output")
            ("o,output", "Output directory", cxxopts::value<std::string>()->default_value("results/visualize"))
            ("ply", "Also write the predicted (and ground truth) point clouds as PLY files")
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
        torch::Device device = selectDevice(spec.device);
        DepthModel model = loadModel(spec, args["checkpoint"].as<std::string>(), device);
        const bool geometry = spec.kind.rfind("geometry", 0) == 0;
        std::cout << "Device: " << device << " | model: " << spec.kind << " (" << spec.features << " features, "
                  << model.parameterCount() / 1e6 << "M parameters) | input " << spec.width << " x " << spec.height
                  << std::endl;

        // ------------------------------------------------------------------ inputs
        std::vector<InputSample> samples;
        const std::string image = args["image"].as<std::string>();
        if (!image.empty()) {
            for (auto& path : listImages(image)) {
                cv::Mat probe = cv::imread(path, cv::IMREAD_COLOR);
                if (probe.empty()) throw std::runtime_error("Cannot read image " + path);
                bool given = false;
                auto K = cameraFromOptions(args, probe.rows, probe.cols, given);
                if (!given && model.uses_camera) {
                    throw std::runtime_error("Model '" + spec.kind + "' needs the camera of the image: give "
                                             "--fx (and --fy, --cx, --cy), --fov or --intrinsics-file");
                }
                if (!given) {
                    std::cout << "No camera given for " << path
                              << ": the ray figures assume a 60 degree horizontal field of view" << std::endl;
                }
                samples.push_back(loadImageSample(path, K, spec.height, spec.width));
            }
        } else {
            const std::string manifest = args["manifest"].as<std::string>().empty()
                ? spec.manifest : args["manifest"].as<std::string>();
            const std::string split = args["split"].as<std::string>().empty()
                ? spec.split : args["split"].as<std::string>();
            SunRGBDLoader loader("", manifest, split);
            loader.setTargetDimensions(spec.height, spec.width);
            loader.setComputeRays(false);
            loader.disableAugmentation();
            if (loader.size() == 0) throw std::runtime_error("No samples for split '" + split + "' in " + manifest);
            auto indices = parseIndices(args["indices"].as<std::string>());
            if (indices.empty()) {
                const size_t n = static_cast<size_t>(std::max(1, args["num"].as<int>()));
                for (size_t i = 0; i < n; ++i) indices.push_back((2 * i + 1) * loader.size() / (2 * n));
            }
            for (size_t i : indices) {
                if (i >= loader.size()) {
                    throw std::runtime_error("Index " + std::to_string(i) + " is outside the split (" +
                                             std::to_string(loader.size()) + " samples)");
                }
                auto raw = loader.getSample(i);
                InputSample s;
                s.name = split + "_" + std::to_string(i) + "_" + raw.sensor_type;
                s.rgb = raw.rgb;
                s.K = raw.intrinsics;
                s.depth = raw.depth;
                s.sensor = raw.sensor_type;
                samples.push_back(s);
            }
        }

        // ------------------------------------------------------------------ figures
        const std::string out_dir = args["output"].as<std::string>();
        fs::create_directories(out_dir);
        std::ofstream html(out_dir + "/index.html");
        html << "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>" << spec.kind
             << " feature visualisation</title>\n<style>body{font-family:sans-serif;margin:24px;color:#222}"
                "img{max-width:100%;border:1px solid #ddd;margin:6px 0 22px 0}h2{margin-top:40px;"
                "border-top:2px solid #444;padding-top:12px}h3{margin-bottom:2px}</style></head><body>\n"
             << "<h1>" << spec.kind << ", " << spec.features << " features</h1>\n";

        for (auto& s : samples) {
            const std::string dir = out_dir + "/" + s.name;
            fs::create_directories(dir);
            std::vector<std::string> written;
            nlohmann::ordered_json js;
            const int H = static_cast<int>(s.rgb.size(1)), W = static_cast<int>(s.rgb.size(2));
            auto cam = viz::cameraInfo(s.K, H, W);
            js["name"] = s.name;
            js["camera"] = {{"fx", cam.fx}, {"fy", cam.fy}, {"cx", cam.cx}, {"cy", cam.cy},
                            {"horizontal_fov_deg", cam.hfov_deg}, {"vertical_fov_deg", cam.vfov_deg}};

            viz::FeatureRecords rec;
            auto pred = viz::forwardRecorded(model, s, device, rec);
            js["mean_prediction_m"] = pred.mean().item<double>();
            if (s.depth.defined()) {
                MetricSum m;
                if (imageMetrics(pred, s.depth, spec.min_depth, spec.max_depth, m)) js["metrics"] = m.json();
            }

            save(dir, "depth.png", viz::depthFigure(s, pred, spec.max_depth), written);
            save(dir, "rays.png", viz::raysFigure(s), written);
            double ray_scale_error = 0.0;
            save(dir, "ray_scales.png", viz::rayScalesFigure(s, ray_scale_error), written);
            js["ray_pyramid_max_error"] = ray_scale_error;
            save(dir, "top_view.png", viz::topViewFigure(s, pred, spec.max_depth), written);

            if (!rec.film.empty()) {
                save(dir, "film.png", viz::filmFigure(rec), written);
                for (auto& f : rec.film) {
                    js["film"][f.name] = {{"channels", f.gamma.numel()},
                                          {"gamma_mean", f.gamma.mean().item<double>()},
                                          {"gamma_min", f.gamma.min().item<double>()},
                                          {"gamma_max", f.gamma.max().item<double>()},
                                          {"beta_mean", f.beta.mean().item<double>()},
                                          {"beta_min", f.beta.min().item<double>()},
                                          {"beta_max", f.beta.max().item<double>()}};
                }
            }
            if (model.uses_camera) {
                viz::SweepResult sweep;
                save(dir, "focal_sweep.png", viz::focalSweepFigure(model, s, device, spec.max_depth, sweep), written);
                if (!sweep.film_names.empty()) save(dir, "film_sweep.png", viz::filmSweepFigure(sweep), written);
                js["focal_sweep"] = {{"focal_factor", sweep.scales}, {"mean_prediction_m", sweep.mean_depth}};
            }
            if (!rec.attention.empty()) {
                save(dir, "attention_spatial.png", viz::attentionFigure(s, rec), written);
                save(dir, "attention_channel.png", viz::attentionChannelFigure(rec), written);
                for (auto& a : rec.attention) {
                    js["attention"][a.name] = {{"spatial_min", a.spatial.min().item<double>()},
                                               {"spatial_max", a.spatial.max().item<double>()},
                                               {"spatial_mean", a.spatial.mean().item<double>()},
                                               {"channel_min", a.channel.min().item<double>()},
                                               {"channel_max", a.channel.max().item<double>()},
                                               {"channel_mean", a.channel.mean().item<double>()}};
                }
            }
            if (!rec.correction.empty()) {
                std::vector<viz::CorrectionStats> stats;
                save(dir, "correction.png", viz::correctionFigure(s, rec, stats), written);
                for (auto& c : stats) {
                    js["correction"][c.name] = {{"correction_over_features", c.relative_size},
                                                {"share_from_rays", c.ray_share}};
                }
            }
            if (geometry) {
                double change = 0.0;
                save(dir, "ray_ablation.png",
                     viz::rayAblationFigure(model, s, pred, device, spec.max_depth, change), written);
                js["ray_ablation_mean_abs_change_m"] = change;
            }
            if (args.count("ply")) {
                writePointCloudPly(dir + "/points_prediction.ply", pred, s.K, s.rgb);
                if (s.depth.defined()) writePointCloudPly(dir + "/points_ground_truth.ply", s.depth, s.K, s.rgb);
            }
            std::ofstream(dir + "/summary.json") << js.dump(2) << std::endl;

            html << "<h2>" << s.name << "</h2>\n";
            for (auto& f : written) {
                html << "<h3>" << f << "</h3>\n<img src=\"" << s.name << "/" << f << "\" alt=\"" << f << "\">\n";
            }
            std::cout << "Wrote " << written.size() << " figures to " << dir << std::endl;
        }
        html << "</body></html>\n";
        std::cout << "Open " << out_dir << "/index.html to see all figures" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
