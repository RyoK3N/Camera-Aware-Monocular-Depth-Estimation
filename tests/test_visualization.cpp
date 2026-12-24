/**
 * @file test_visualization.cpp
 * @brief Tests of the inference and visualisation helpers. No dataset is needed.
 *
 * Usage: ./build/test_visualization [scratch directory]
 */

#include "../src/visualization/feature_viz.h"

using namespace camera_aware_depth;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << what << std::endl;
    if (!ok) ++failures;
}

torch::Tensor testK() {
    return torch::tensor({{250.0f, 0.0f, 150.0f}, {0.0f, 240.0f, 110.0f}, {0.0f, 0.0f, 1.0f}});
}

} // namespace

int main(int argc, char* argv[]) {
    namespace fs = std::filesystem;
    const std::string dir = argc > 1 ? argv[1] : (fs::temp_directory_path() / "camera_depth_viz_test").string();
    fs::create_directories(dir);
    torch::manual_seed(0);
    const int H = 96, W = 128;

    std::cout << "Back-projection" << std::endl;
    {
        auto K = testK();
        auto depth = torch::rand({1, H, W}) * 4.0 + 0.5;
        auto P = backProject(depth, K);
        // Projecting the points with K must return the pixel grid, and z must be the depth
        auto u = P[0] / P[2] * 250.0f + 150.0f;
        auto v = P[1] / P[2] * 240.0f + 110.0f;
        auto uu = torch::arange(W).view({1, W}).expand({H, W}).to(torch::kFloat32);
        auto vv = torch::arange(H).view({H, 1}).expand({H, W}).to(torch::kFloat32);
        check((u - uu).abs().max().item<float>() < 1e-3f && (v - vv).abs().max().item<float>() < 1e-3f,
              "points project back to their pixels");
        check((P[2] - depth[0]).abs().max().item<float>() < 1e-5f, "z coordinate equals the depth");
    }

    std::cout << "Output files" << std::endl;
    {
        auto depth = torch::rand({1, H, W}) * 9.0;
        writeDepthPng(dir + "/depth.png", depth);
        cv::Mat read = cv::imread(dir + "/depth.png", cv::IMREAD_UNCHANGED);
        bool ok = read.type() == CV_16UC1 && read.rows == H && read.cols == W;
        float worst = 0.0f;
        for (int y = 0; ok && y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                worst = std::max(worst, std::abs(read.at<uint16_t>(y, x) / 1000.0f - depth[0][y][x].item<float>()));
            }
        }
        check(ok && worst <= 0.00051f, "16-bit depth PNG round trip within half a millimetre");

        depth[0][0][0] = 0.0f;  // one pixel without depth
        size_t n = writePointCloudPly(dir + "/points.ply", depth, testK(), torch::rand({3, H, W}));
        std::ifstream ply(dir + "/points.ply");
        std::string line;
        size_t rows = 0;
        bool header = true;
        while (std::getline(ply, line)) {
            if (header) {
                if (line == "end_header") header = false;
            } else if (!line.empty()) {
                ++rows;
            }
        }
        check(n == static_cast<size_t>(H * W - 1) && rows == n, "point cloud leaves out pixels without depth");
    }

    std::cout << "Image preprocessing" << std::endl;
    {
        // A resized image must keep the field of view: fx / W and fy / H do not change
        auto K = testK();
        auto K2 = resizeIntrinsics(K, H, W, H / 2, W / 2);
        check(std::abs(K2[0][0].item<float>() / (W / 2) - 250.0f / W) < 1e-6f &&
              std::abs(K2[1][1].item<float>() / (H / 2) - 240.0f / H) < 1e-6f,
              "resize keeps the field of view");
        check(std::abs(K2[0][2].item<float>() - ((150.0f + 0.5f) * 0.5f - 0.5f)) < 1e-5f,
              "principal point follows the pixel-centre convention");

        cv::Mat img(60, 80, CV_8UC3);
        cv::randu(img, cv::Scalar::all(0), cv::Scalar::all(255));
        cv::imwrite(dir + "/input.png", img);
        auto s = loadImageSample(dir + "/input.png", testK(), 48, 64);
        check(s.rgb.size(0) == 3 && s.rgb.size(1) == 48 && s.rgb.size(2) == 64 && s.original_width == 80 &&
              s.rgb.min().item<float>() >= 0.0f && s.rgb.max().item<float>() <= 1.0f,
              "image file loaded at the network size in [0, 1]");
        auto same = loadImageSample(dir + "/input.png", testK(), 60, 80);
        auto bgr = viz::toBgr(same.rgb);
        check(cv::norm(bgr, img, cv::NORM_INF) <= 1.0, "an image at the network size is not altered");
    }

    std::cout << "Colour maps" << std::endl;
    {
        auto v = torch::tensor({{0.0f, 1.0f, 2.0f}});
        cv::Mat m = viz::diverging(v, 1.0f, 1.0f);
        auto a = m.at<cv::Vec3b>(0, 0), b = m.at<cv::Vec3b>(0, 1), c = m.at<cv::Vec3b>(0, 2);
        check(b == cv::Vec3b(255, 255, 255), "diverging map is white at the centre");
        check(a[0] > a[2] && c[2] > c[0], "diverging map is blue below and red above the centre");
    }

    std::cout << "Recording the camera components" << std::endl;
    {
        DepthModel model = buildModel("geometry", 8, 10.0f);
        model.mod->eval();
        InputSample s;
        s.name = "synthetic";
        s.rgb = torch::rand({3, H, W});
        s.K = testK();
        s.depth = torch::rand({1, H, W}) * 4.0 + 0.5;

        viz::FeatureRecords rec;
        auto pred = viz::forwardRecorded(model, s, torch::kCPU, rec);
        check(rec.film.size() == 9 && rec.attention.size() == 8 && rec.correction.size() == 4,
              "geometry model records 9 FiLM, 8 attention and 4 correction layers");
        check(rec.attention.back().spatial.size(0) == H && rec.attention.back().spatial.size(1) == W,
              "last attention gate has the image resolution");
        auto again = predictDepth(model, s, torch::kCPU);
        check((pred - again).abs().max().item<float>() == 0.0f, "recording does not change the prediction");

        // An untrained model starts as the identity in every camera component
        float film_dev = 0.0f, gate_dev = 0.0f, corr = 0.0f;
        for (auto& f : rec.film) film_dev = std::max(film_dev, (f.gamma - 1.0).abs().max().item<float>());
        for (auto& a : rec.attention) gate_dev = std::max(gate_dev, (a.spatial - 1.0).abs().max().item<float>());
        for (auto& c : rec.correction) corr = std::max(corr, c.correction.abs().max().item<float>());
        check(film_dev < 0.2f && gate_dev < 1e-6f && corr < 1e-6f,
              "untrained attention gates are 1 and corrections are 0");

        // Every figure can be produced and has content
        std::vector<viz::CorrectionStats> stats;
        viz::SweepResult sweep;
        double err = 0.0, change = 0.0;
        std::vector<std::pair<std::string, cv::Mat>> figures = {
            {"depth", viz::depthFigure(s, pred, 10.0f)},
            {"rays", viz::raysFigure(s)},
            {"ray_scales", viz::rayScalesFigure(s, err)},
            {"top_view", viz::topViewFigure(s, pred, 10.0f)},
            {"film", viz::filmFigure(rec)},
            {"attention_spatial", viz::attentionFigure(s, rec)},
            {"attention_channel", viz::attentionChannelFigure(rec)},
            {"correction", viz::correctionFigure(s, rec, stats)},
            {"focal_sweep", viz::focalSweepFigure(model, s, torch::kCPU, 10.0f, sweep)},
            {"film_sweep", viz::filmSweepFigure(sweep)},
            {"ray_ablation", viz::rayAblationFigure(model, s, pred, torch::kCPU, 10.0f, change)}};
        bool all = true;
        for (auto& [name, img] : figures) {
            all = all && !img.empty() && img.type() == CV_8UC3 && cv::imwrite(dir + "/" + name + ".png", img);
        }
        check(all, "all eleven figures are produced");
        check(err < 1e-5, "pooled ray maps equal the rays of the cell centres");
        check(stats.size() == 4 && sweep.mean_depth.size() == sweep.scales.size(), "figure statistics are filled");

        DepthModel baseline = buildModel("baseline", 8, 10.0f);
        baseline.mod->eval();
        viz::FeatureRecords none;
        viz::forwardRecorded(baseline, s, torch::kCPU, none);
        check(none.film.empty() && none.attention.empty() && none.correction.empty(),
              "baseline has no camera components to record");
    }

    std::cout << (failures == 0 ? "\n=== Test PASSED ===" : "\n=== Test FAILED ===") << std::endl;
    return failures == 0 ? 0 : 1;
}
