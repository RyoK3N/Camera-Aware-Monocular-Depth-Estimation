/**
 * @file infer_main.cpp
 * @brief Predict depth for images that are not part of a dataset manifest.
 *
 * For every input image the program writes
 *
 *   <name>_depth.png    depth in millimetres, 16 bit, at the resolution of the input image
 *   <name>_colour.png   image and coloured depth side by side
 *   <name>.ply          coloured point cloud in camera coordinates (with --ply)
 *
 * and a predictions.json with the camera used and the depth range of every image.
 *
 * Camera-aware models need the camera of the image:
 *   ./build/infer --checkpoint checkpoints/geometry_aware_full/best.pt \
 *       --config configs/train_config.yaml --experiment geometry_aware_full \
 *       --input photos/ --fov 60 --output results/infer --ply
 *
 * A checkpoint written by `bench` is described by the model name and width:
 *   ./build/infer --checkpoint results/run/model.pt --model intrinsics --features 32 \
 *       --input photo.jpg --fx 525 --fy 525 --cx 319.5 --cy 239.5
 */

#include "../visualization/feature_viz.h"

using namespace camera_aware_depth;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    try {
        cxxopts::Options options("infer", "Predict depth for image files");
        addModelOptions(options);
        addCameraOptions(options);
        options.add_options("Input and output")
            ("i,input", "Image file or directory of images", cxxopts::value<std::string>())
            ("o,output", "Output directory", cxxopts::value<std::string>()->default_value("results/infer"))
            ("ply", "Also write a coloured point cloud per image")
            ("network-size", "Write the depth at the network resolution instead of the image resolution")
            ("h,help", "Print usage");
        auto args = options.parse(argc, argv);
        if (args.count("help")) {
            std::cout << options.help() << std::endl;
            return 0;
        }
        if (!args.count("checkpoint") || !args.count("input")) {
            std::cerr << "Error: --checkpoint and --input are required\n" << options.help() << std::endl;
            return 1;
        }

        ModelSpec spec = resolveModelSpec(args);
        torch::Device device = selectDevice(spec.device);
        DepthModel model = loadModel(spec, args["checkpoint"].as<std::string>(), device);
        std::cout << "Device: " << device << " | model: " << spec.kind << " (" << spec.features << " features, "
                  << model.parameterCount() / 1e6 << "M parameters) | input " << spec.width << " x " << spec.height
                  << std::endl;

        const std::string out_dir = args["output"].as<std::string>();
        fs::create_directories(out_dir);
        const bool network_size = args.count("network-size") > 0;
        nlohmann::ordered_json js = nlohmann::ordered_json::array();

        for (auto& path : listImages(args["input"].as<std::string>())) {
            auto original = readImage(path);
            const int h0 = static_cast<int>(original.size(1)), w0 = static_cast<int>(original.size(2));
            bool given = false;
            auto K0 = cameraFromOptions(args, h0, w0, given);
            if (!given && model.uses_camera) {
                throw std::runtime_error("Model '" + spec.kind + "' needs the camera of the image: give --fx "
                                         "(and --fy, --cx, --cy), --fov or --intrinsics-file");
            }
            InputSample s = loadImageSample(path, K0, spec.height, spec.width);

            auto t0 = std::chrono::steady_clock::now();
            auto depth = predictDepth(model, s, device);  // (1, H, W)
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            // Depth is a smooth quantity inside surfaces, so the prediction is brought to the
            // image resolution with bilinear interpolation; the camera is then the original one.
            torch::Tensor out_depth = depth, out_rgb = s.rgb, out_K = s.K;
            if (!network_size && (h0 != spec.height || w0 != spec.width)) {
                out_depth = torch::nn::functional::interpolate(
                    depth.unsqueeze(0),
                    torch::nn::functional::InterpolateFuncOptions()
                        .size(std::vector<int64_t>{h0, w0}).mode(torch::kBilinear).align_corners(false)).squeeze(0);
                out_rgb = original;
                out_K = K0;
            }

            const std::string stem = out_dir + "/" + s.name;
            writeDepthPng(stem + "_depth.png", out_depth);
            cv::Mat colour = viz::depthColour(out_depth, spec.max_depth);
            cv::Mat side = viz::hcat({viz::toBgr(out_rgb), colour}, 0);
            cv::imwrite(stem + "_colour.png", side);

            nlohmann::ordered_json one;
            one["image"] = path;
            one["depth_png"] = s.name + "_depth.png";
            one["depth_unit"] = "millimetre";
            one["width"] = out_depth.size(2);
            one["height"] = out_depth.size(1);
            one["camera_given"] = given;
            if (given) {
                one["camera"] = {{"fx", out_K[0][0].item<float>()}, {"fy", out_K[1][1].item<float>()},
                                 {"cx", out_K[0][2].item<float>()}, {"cy", out_K[1][2].item<float>()}};
            }
            one["min_m"] = out_depth.min().item<float>();
            one["median_m"] = out_depth.median().item<float>();
            one["max_m"] = out_depth.max().item<float>();
            one["forward_ms"] = ms;
            if (args.count("ply")) {
                if (!given) {
                    std::cout << "No camera given for " << path << ": point cloud skipped" << std::endl;
                } else {
                    one["points"] = writePointCloudPly(stem + ".ply", out_depth, out_K, out_rgb);
                    one["point_cloud"] = s.name + ".ply";
                }
            }
            js.push_back(one);
            std::cout << s.name << ": depth " << viz::fmt(one["min_m"].get<float>()) << " to "
                      << viz::fmt(one["max_m"].get<float>()) << " m, median "
                      << viz::fmt(one["median_m"].get<float>()) << " m" << std::endl;
        }
        std::ofstream(out_dir + "/predictions.json") << js.dump(2) << std::endl;
        std::cout << "Wrote " << js.size() << " predictions to " << out_dir << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
