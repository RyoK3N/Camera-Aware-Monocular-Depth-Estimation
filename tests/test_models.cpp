#include <iostream>
#include <iomanip>
#include <chrono>
#include <torch/torch.h>
#include "../src/models/baseline_unet.h"
#include "../src/models/intrinsics_unet.h"
#include "../src/models/geometry_aware_network.h"
#include "../src/loss/depth_loss.h"
#include "../src/layers/film_layer.h"
#include "../src/layers/spatial_attention.h"
#include "../src/layers/pcl_layer.h"
#include "../src/layers/camera_utils.h"

using namespace camera_aware_depth;

/**
 * @brief Test result structure
 */
struct TestResult {
    std::string test_name;
    bool passed;
    std::string message;
    double duration_ms;
};

/**
 * @brief Print test result with color coding
 */
void printTestResult(const TestResult& result) {
    std::string status = result.passed ? "[PASS]" : "[FAIL]";
    std::string color = result.passed ? "\033[32m" : "\033[31m";
    std::string reset = "\033[0m";

    std::cout << color << std::setw(8) << status << reset << " "
              << std::setw(50) << std::left << result.test_name << " "
              << std::fixed << std::setprecision(2) << result.duration_ms << " ms";

    if (!result.message.empty()) {
        std::cout << " - " << result.message;
    }
    std::cout << std::endl;
}

/**
 * @brief Timer helper class
 */
class Timer {
public:
    Timer() : start_(std::chrono::high_resolution_clock::now()) {}

    double elapsed_ms() const {
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start_);
        return duration.count() / 1000.0;
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
};

/**
 * @brief Test FiLM Layer
 */
TestResult testFiLMLayer() {
    Timer timer;
    TestResult result{"FiLM Layer", false, "", 0.0};

    try {
        // Create FiLM layer
        int camera_dim = 4;
        int feature_channels = 64;
        auto film = FiLMLayer(camera_dim, feature_channels);

        // Create test inputs
        auto features = torch::randn({2, 64, 32, 32});  // (B, C, H, W)
        auto camera_params = torch::randn({2, 4});      // (B, camera_dim)

        // Forward pass
        auto output = film(features, camera_params);

        // Check output shape
        if (output.sizes() != features.sizes()) {
            result.message = "Output shape mismatch";
            return result;
        }

        // Check that output is different from input (modulation applied)
        auto diff = torch::abs(output - features).mean().item<float>();
        if (diff < 1e-6) {
            result.message = "No modulation applied";
            return result;
        }

        // Test get_modulation_params
        auto [gamma, beta] = film->get_modulation_params(camera_params);
        if (gamma.size(0) != 2 || gamma.size(1) != 64) {
            result.message = "Gamma shape incorrect";
            return result;
        }

        result.passed = true;
        result.message = "All checks passed";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test CBAM Attention
 */
TestResult testCBAM() {
    Timer timer;
    TestResult result{"CBAM Attention", false, "", 0.0};

    try {
        int channels = 64;
        auto cbam = CBAM(channels);

        auto input = torch::randn({2, 64, 32, 32});
        auto output = cbam(input);

        // Check shape
        if (output.sizes() != input.sizes()) {
            result.message = "Output shape mismatch";
            return result;
        }

        // Identity at initialisation: both gates are exactly 1
        if (torch::abs(output - input).max().item<float>() > 1e-6) {
            result.message = "CBAM is not the identity at initialisation";
            return result;
        }

        // Gradients reach the layers that produce the gates
        cbam->zero_grad();
        (cbam(input) * torch::randn_like(input)).sum().backward();
        float g_fc = cbam->channel_attention->fc2->weight.grad().abs().sum().item<float>();
        float g_conv = cbam->spatial_attention->conv->weight.grad().abs().sum().item<float>();
        if (g_fc <= 0.0f || g_conv <= 0.0f) {
            result.message = "No gradient at the gate layers";
            return result;
        }

        // After a parameter update the gates move, stay in (0, 2), and can exceed 1
        {
            torch::NoGradGuard ng;
            torch::nn::init::normal_(cbam->channel_attention->fc2->weight, 0.0, 0.1);
            torch::nn::init::normal_(cbam->spatial_attention->conv->weight, 0.0, 0.05);
        }
        auto [gc, gs] = cbam->getAttentionMaps(input);
        if (gc.min().item<float>() <= 0.0f || gc.max().item<float>() >= 2.0f ||
            gs.min().item<float>() <= 0.0f || gs.max().item<float>() >= 2.0f ||
            gs.max().item<float>() <= 1.0f || gs.min().item<float>() >= 1.0f) {
            result.message = "Gates outside (0, 2) or unable to amplify and attenuate";
            return result;
        }

        // Recorded gates equal the gates returned by getAttentionMaps
        cbam->record = true;
        cbam(input);
        if (torch::abs(cbam->last_spatial_gate - gs).max().item<float>() > 1e-6 ||
            torch::abs(cbam->last_channel_gate - gc).max().item<float>() > 1e-6) {
            result.message = "Recorded gates differ from the applied gates";
            return result;
        }

        // Test getAttentionMaps
        auto [channel_att, spatial_att] = cbam->getAttentionMaps(input);
        if (channel_att.size(1) != channels || spatial_att.size(1) != 1) {
            result.message = "Attention map shapes incorrect";
            return result;
        }

        result.passed = true;
        result.message = "All checks passed";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Perspective Correction Layer
 *
 * Identity at initialisation, shape preserved with rays at a higher
 * resolution, a ray-dependent output once the output layers are non-zero, a
 * correction that is constant over the image without rays, and no dependence
 * on the other images of the batch.
 */
TestResult testPCL() {
    Timer timer;
    TestResult result{"Perspective Correction Layer", false, "", 0.0};

    try {
        auto pcl = PerspectiveCorrectionLayer(64);

        auto features = torch::randn({2, 64, 16, 16});
        auto K = torch::tensor({{{60.0f, 0.0f, 31.5f}, {0.0f, 60.0f, 31.5f}, {0.0f, 0.0f, 1.0f}}}).repeat({2, 1, 1});
        auto rays = raysFromIntrinsics(K, 64, 64);  // 4x the feature resolution

        auto output = pcl(features, rays);
        if (output.sizes() != features.sizes()) {
            result.message = "Output shape mismatch";
            return result;
        }
        if ((output - features).abs().max().item<float>() > 1e-6f) {
            result.message = "Layer is not the identity at initialisation";
            return result;
        }

        // Gradients reach the output layers although they start at zero
        pcl->zero_grad();
        (pcl(features, rays) * torch::randn_like(features)).sum().backward();
        if (pcl->to_gamma->weight.grad().abs().sum().item<float>() <= 0.0f ||
            pcl->to_beta->weight.grad().abs().sum().item<float>() <= 0.0f) {
            result.message = "No gradient at the output layers";
            return result;
        }

        torch::NoGradGuard ng;
        torch::nn::init::normal_(pcl->to_gamma->weight, 0.0, 0.1);
        torch::nn::init::normal_(pcl->to_beta->weight, 0.0, 0.1);
        auto K2 = K.clone();
        K2.index_put_({torch::indexing::Slice(), 0, 0}, 120.0f);
        K2.index_put_({torch::indexing::Slice(), 1, 1}, 120.0f);
        auto out_a = pcl(features, rays);
        auto out_b = pcl(features, raysFromIntrinsics(K2, 64, 64));
        if ((out_a - out_b).abs().max().item<float>() < 1e-6f) {
            result.message = "Output does not depend on the rays";
            return result;
        }

        // The modulation of a cell is a function of its ray: it varies over the
        // image with the real rays and is constant when every ray is the optical axis
        auto [gamma, beta] = pcl->modulation(raysForFeatures(rays, features));
        if (gamma.std(std::vector<int64_t>{2, 3}).max().item<float>() < 1e-6f) {
            result.message = "Modulation does not vary over the image";
            return result;
        }
        auto axis = torch::zeros({2, 3, 16, 16});
        axis.select(1, 2).fill_(1.0);
        auto [gamma0, beta0] = pcl->modulation(axis);
        if (gamma0.std(std::vector<int64_t>{2, 3}).max().item<float>() > 1e-6f ||
            beta0.std(std::vector<int64_t>{2, 3}).max().item<float>() > 1e-6f) {
            result.message = "Modulation varies over the image without rays";
            return result;
        }

        // One image alone gives the same result as inside the batch, in training mode
        pcl->train();
        auto single = pcl(features.slice(0, 0, 1), rays.slice(0, 0, 1));
        if ((single - out_a.slice(0, 0, 1)).abs().max().item<float>() > 1e-5f) {
            result.message = "Output depends on the other images of the batch";
            return result;
        }

        result.passed = true;
        result.message = "identity at init, ray dependent, batch independent";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Downsampled rays must equal the rays of the smaller image
 */
TestResult testRayDownsampling() {
    Timer timer;
    TestResult result{"Ray downsampling", false, "", 0.0};

    try {
        auto K = torch::tensor({{{70.0f, 0.0f, 22.3f}, {0.0f, 65.0f, 14.1f}, {0.0f, 0.0f, 1.0f}}});
        auto rays = raysFromIntrinsics(K, 32, 48);
        if ((rays.norm(2, 1) - 1.0f).abs().max().item<float>() > 1e-5f) {
            result.message = "Rays are not unit vectors";
            return result;
        }

        const float f = 4.0f;
        auto Ks = K.clone();
        Ks[0][0][0] = 70.0f / f;
        Ks[0][1][1] = 65.0f / f;
        Ks[0][0][2] = (22.3f + 0.5f) / f - 0.5f;
        Ks[0][1][2] = (14.1f + 0.5f) / f - 0.5f;
        auto expected = raysFromIntrinsics(Ks, 8, 12);
        auto got = downsampleRays(rays, 4);
        float err = (got - expected).abs().max().item<float>();
        if (got.sizes() != expected.sizes() || err > 1e-5f) {
            result.message = "Mismatch " + std::to_string(err);
            return result;
        }

        result.passed = true;
        result.message = "max error " + std::to_string(err);

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * Nearest-neighbour depth resize takes the source pixel under the centre of
 * every target pixel and never mixes values
 */
TestResult testDepthResize() {
    TestResult result{"Depth resize through pixel centres", false, "", 0.0};
    Timer timer;

    try {
        // Source value = 100 * row + column, so every output value names its source pixel
        const int h = 7, w = 10, H = 3, W = 4;
        auto rows = torch::arange(h, torch::kFloat32).view({h, 1}) * 100.0f;
        auto cols = torch::arange(w, torch::kFloat32).view({1, w});
        auto src = (rows + cols).unsqueeze(0);  // (1, h, w)

        auto out = resizeNearestCentre(src, H, W);
        if (out.size(1) != H || out.size(2) != W) {
            result.message = "Output size incorrect";
            return result;
        }
        for (int i = 0; i < H; ++i) {
            for (int j = 0; j < W; ++j) {
                int si = static_cast<int>(std::floor((i + 0.5) * h / H));
                int sj = static_cast<int>(std::floor((j + 0.5) * w / W));
                float expected = 100.0f * si + sj;
                if (out[0][i][j].item<float>() != expected) {
                    result.message = "Pixel (" + std::to_string(i) + ", " + std::to_string(j) + ") is " +
                                     std::to_string(out[0][i][j].item<float>()) + ", expected " +
                                     std::to_string(expected);
                    return result;
                }
            }
        }

        // The same size returns the input unchanged
        if (!torch::equal(resizeNearestCentre(src, h, w), src)) {
            result.message = "Identity resize changed the values";
            return result;
        }

        result.passed = true;
        result.message = "7x10 -> 3x4 takes the centre pixels";
    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * Untrained models start at the depth prior, not at max_depth / 2
 */
TestResult testInitialDepth() {
    TestResult result{"Initial depth prior", false, "", 0.0};
    Timer timer;

    try {
        torch::manual_seed(0);
        const float max_depth = 10.0f;
        auto rgb = torch::rand({4, 3, 64, 64});
        auto K = torch::tensor({{60.0f, 0.0f, 31.5f}, {0.0f, 60.0f, 31.5f}, {0.0f, 0.0f, 1.0f}})
                     .unsqueeze(0).repeat({4, 1, 1});
        auto k4 = intrinsicsVector(K);
        auto rays = raysFromIntrinsics(K, 64, 64);

        BaselineUNet baseline(3, 16, max_depth);
        IntrinsicsConditionedUNet intrinsics(3, 16, 4, max_depth);
        GeometryAwareNetwork geometry(3, 16, 4, max_depth);

        // The bias alone gives max_depth * sigmoid(logit(0.25)) = 2.5 m
        float bias_depth = max_depth * torch::sigmoid(geometry->out_conv->bias).item<float>();
        if (std::abs(bias_depth - 2.5f) > 1e-4f) {
            result.message = "Output bias gives " + std::to_string(bias_depth) + " m, expected 2.5 m";
            return result;
        }

        // In training mode (batch statistics) the mean prediction must be much
        // closer to the 2.5 m prior than to max_depth / 2 = 5 m
        float means[3] = {baseline->forward(rgb).mean().item<float>(),
                          intrinsics->forward(rgb, k4).mean().item<float>(),
                          geometry->forward(rgb, rays, k4).mean().item<float>()};
        for (float m : means) {
            if (m < 1.5f || m > 3.75f) {
                result.message = "Untrained mean prediction " + std::to_string(m) + " m is far from the prior";
                return result;
            }
        }

        result.passed = true;
        result.message = "untrained means " + std::to_string(means[0]) + ", " + std::to_string(means[1]) +
                         ", " + std::to_string(means[2]) + " m";
    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief In eval mode the prediction of an image must not depend on the batch
 */
TestResult testBatchIndependence() {
    Timer timer;
    TestResult result{"Batch-size independence (eval)", false, "", 0.0};

    try {
        torch::manual_seed(0);
        auto rgb = torch::rand({4, 3, 64, 64});
        auto k4 = torch::tensor({{60.0f, 60.0f, 31.5f, 31.5f}, {45.0f, 47.0f, 30.0f, 33.0f},
                                 {80.0f, 80.0f, 31.5f, 31.5f}, {52.0f, 50.0f, 35.0f, 28.0f}});
        auto K = torch::zeros({4, 3, 3});
        for (int i = 0; i < 4; ++i) {
            K[i][0][0] = k4[i][0]; K[i][1][1] = k4[i][1]; K[i][0][2] = k4[i][2]; K[i][1][2] = k4[i][3];
            K[i][2][2] = 1.0f;
        }
        auto rays = raysFromIntrinsics(K, 64, 64);
        using torch::indexing::Slice;

        auto film = IntrinsicsConditionedUNet(3, 16, 4, 10.0f);
        auto geo = GeometryAwareNetwork(3, 16, 4, 10.0f, true, true);
        // Perturb all weights so that FiLM and the PCL leave their identity initialisation
        {
            torch::NoGradGuard perturb;
            for (auto& p : film->parameters()) p.add_(torch::randn_like(p) * 0.02);
            for (auto& p : geo->parameters()) p.add_(torch::randn_like(p) * 0.02);
        }
        film->eval();
        geo->eval();
        torch::NoGradGuard ng;

        float e1 = (film->forward(rgb, k4).index({Slice(0, 1)}) -
                    film->forward(rgb.index({Slice(0, 1)}), k4.index({Slice(0, 1)}))).abs().max().item<float>();
        float e2 = (geo->forward(rgb, rays, k4).index({Slice(0, 1)}) -
                    geo->forward(rgb.index({Slice(0, 1)}), rays.index({Slice(0, 1)}),
                                 k4.index({Slice(0, 1)}))).abs().max().item<float>();
        if (e1 > 1e-4f || e2 > 1e-4f) {
            result.message = "Batch of 4 vs single image differ: intrinsics " + std::to_string(e1) +
                             ", geometry " + std::to_string(e2);
            return result;
        }

        // The camera must matter: a different focal length changes the prediction
        auto k4b = k4.clone();
        k4b.index_put_({Slice(), Slice(0, 2)}, k4.index({Slice(), Slice(0, 2)}) * 2.0f);
        float d = (film->forward(rgb, k4) - film->forward(rgb, k4b)).abs().max().item<float>();
        if (d < 1e-6f) {
            result.message = "Intrinsics U-Net ignores the intrinsics";
            return result;
        }

        result.passed = true;
        result.message = "max difference " + std::to_string(std::max(e1, e2));

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Baseline U-Net
 */
TestResult testBaselineUNet() {
    Timer timer;
    TestResult result{"Baseline U-Net", false, "", 0.0};

    try {
        auto model = BaselineUNet(3, 64, 10.0f);

        auto input = torch::randn({2, 3, 256, 256});
        auto output = model(input);

        // Check output shape
        if (output.size(0) != 2 || output.size(1) != 1 ||
            output.size(2) != 256 || output.size(3) != 256) {
            result.message = "Output shape incorrect";
            return result;
        }

        // Check output range [0, 10]
        auto min_val = output.min().item<float>();
        auto max_val = output.max().item<float>();
        if (min_val < 0.0f || max_val > 10.0f) {
            result.message = "Output out of range";
            return result;
        }

        // Check parameter count
        auto param_count = model->count_parameters();
        if (param_count == 0) {
            result.message = "No parameters";
            return result;
        }

        result.passed = true;
        result.message = std::to_string(param_count) + " parameters";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Intrinsics-Conditioned U-Net
 */
TestResult testIntrinsicsUNet() {
    Timer timer;
    TestResult result{"Intrinsics-Conditioned U-Net", false, "", 0.0};

    try {
        auto model = IntrinsicsConditionedUNet(3, 64, 4, 10.0f);

        auto input = torch::randn({2, 3, 256, 256});
        auto intrinsics = torch::tensor({{500.0f, 500.0f, 128.0f, 128.0f},
                                        {600.0f, 600.0f, 128.0f, 128.0f}});

        auto output = model(input, intrinsics);

        // Check output shape
        if (output.size(0) != 2 || output.size(1) != 1 ||
            output.size(2) != 256 || output.size(3) != 256) {
            result.message = "Output shape incorrect";
            return result;
        }

        // Check that different intrinsics produce different outputs
        auto intrinsics2 = torch::tensor({{400.0f, 400.0f, 128.0f, 128.0f},
                                         {400.0f, 400.0f, 128.0f, 128.0f}});
        auto output2 = model(input, intrinsics2);

        auto diff = torch::abs(output - output2).mean().item<float>();
        if (diff < 1e-4) {
            result.message = "Output not conditioned on intrinsics";
            return result;
        }

        result.passed = true;
        result.message = std::to_string(model->count_parameters()) + " parameters";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Geometry-Aware Network
 */
TestResult testGeometryAwareNetwork() {
    Timer timer;
    TestResult result{"Geometry-Aware Network", false, "", 0.0};

    try {
        auto model = GeometryAwareNetwork(3, 32, 4, 10.0f, true, true);

        auto rgb = torch::randn({1, 3, 128, 128});
        auto rays = torch::randn({1, 3, 128, 128});
        auto intrinsics = torch::tensor({{500.0f, 500.0f, 64.0f, 64.0f}});

        auto output = model(rgb, rays, intrinsics);

        // Check output shape
        if (output.size(0) != 1 || output.size(1) != 1 ||
            output.size(2) != 128 || output.size(3) != 128) {
            result.message = "Output shape incorrect";
            return result;
        }

        // Check parameter count
        auto param_count = model->count_parameters();

        result.passed = true;
        result.message = std::to_string(param_count) + " params";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Lightweight Geometry Network
 */
TestResult testLightweightGeometryNetwork() {
    Timer timer;
    TestResult result{"Lightweight Geometry Network", false, "", 0.0};

    try {
        auto model = LightweightGeometryNetwork(3, 32, 4, 10.0f);

        auto rgb = torch::randn({2, 3, 128, 128});
        auto rays = torch::randn({2, 3, 128, 128});
        auto intrinsics = torch::randn({2, 4});

        auto output = model(rgb, rays, intrinsics);

        if (output.sizes() != torch::IntArrayRef({2, 1, 128, 128})) {
            result.message = "Output shape incorrect";
            return result;
        }

        result.passed = true;

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Scale-Invariant Loss
 */
TestResult testScaleInvariantLoss() {
    Timer timer;
    TestResult result{"Scale-Invariant Loss", false, "", 0.0};

    try {
        ScaleInvariantLoss loss(0.5f);

        auto pred = torch::randn({2, 1, 32, 32}).abs() + 0.1f;
        auto gt = torch::randn({2, 1, 32, 32}).abs() + 0.1f;

        auto loss_val = loss.forward(pred, gt);

        // Check scalar output
        if (loss_val.numel() != 1) {
            result.message = "Loss should be scalar";
            return result;
        }

        // Check non-negative
        if (loss_val.item<float>() < 0.0f) {
            result.message = "Loss should be non-negative";
            return result;
        }

        // Test with mask
        auto mask = torch::ones({2, 1, 32, 32}).to(torch::kBool);
        auto loss_masked = loss.forward(pred, gt, mask);

        if (loss_masked.item<float>() < 0.0f) {
            result.message = "Masked loss should be non-negative";
            return result;
        }

        result.passed = true;

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Gradient Matching Loss
 */
TestResult testGradientMatchingLoss() {
    Timer timer;
    TestResult result{"Gradient Matching Loss", false, "", 0.0};

    try {
        GradientMatchingLoss loss(4);

        auto pred = torch::randn({2, 1, 64, 64}).abs() + 0.1f;
        auto gt = torch::randn({2, 1, 64, 64}).abs() + 0.1f;

        auto loss_val = loss.forward(pred, gt);

        if (loss_val.numel() != 1 || loss_val.item<float>() < 0.0f) {
            result.message = "Invalid loss value";
            return result;
        }

        result.passed = true;

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Smoothness Loss
 */
TestResult testSmoothnessLoss() {
    Timer timer;
    TestResult result{"Smoothness Loss", false, "", 0.0};

    try {
        SmoothnessLoss loss;

        auto depth = torch::randn({2, 1, 64, 64}).abs() + 0.1f;
        auto image = torch::randn({2, 3, 64, 64});

        auto loss_val = loss.forward(depth, image);

        if (loss_val.numel() != 1 || loss_val.item<float>() < 0.0f) {
            result.message = "Invalid loss value";
            return result;
        }

        result.passed = true;

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Test Combined Depth Loss
 */
TestResult testCombinedDepthLoss() {
    Timer timer;
    TestResult result{"Combined Depth Loss", false, "", 0.0};

    try {
        CombinedDepthLoss loss(1.0f, 0.1f, 0.001f);

        auto pred = torch::randn({2, 1, 64, 64}).abs() + 0.1f;
        auto gt = torch::randn({2, 1, 64, 64}).abs() + 0.1f;
        auto image = torch::randn({2, 3, 64, 64});

        auto loss_val = loss.forward(pred, gt, image);

        if (loss_val.numel() != 1 || loss_val.item<float>() < 0.0f) {
            result.message = "Invalid loss value";
            return result;
        }

        // Test getComponents
        auto K = torch::tensor({{60.0f, 0.0f, 31.5f}, {0.0f, 60.0f, 31.5f}, {0.0f, 0.0f, 1.0f}});
        auto components = loss.getComponentsWithIntrinsics(pred, gt, image, K);

        if (components.find("si_loss") == components.end() ||
            components.find("grad_loss") == components.end() ||
            components.find("smooth_loss") == components.end()) {
            result.message = "Missing loss components";
            return result;
        }

        result.passed = true;
        result.message = "SI=" + std::to_string(components["si_loss"]) +
                        ", Grad=" + std::to_string(components["grad_loss"]);

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Backward pass test for gradient flow
 */
TestResult testBackwardPass() {
    Timer timer;
    TestResult result{"Backward Pass (Gradient Flow)", false, "", 0.0};

    try {
        auto model = GeometryAwareNetwork(3, 16, 4, 10.0f, false, false);
        CombinedDepthLoss loss;

        auto rgb = torch::randn({1, 3, 64, 64}, torch::requires_grad(true));
        auto rays = torch::randn({1, 3, 64, 64});
        auto intrinsics = torch::randn({1, 4});
        auto gt_depth = torch::randn({1, 1, 64, 64}).abs() + 0.1f;
        auto image = torch::randn({1, 3, 64, 64});

        // Forward pass
        auto pred_depth = model(rgb, rays, intrinsics);
        auto loss_val = loss.forward(pred_depth, gt_depth, image);

        // Backward pass
        loss_val.backward();

        // Check gradients exist
        bool has_gradients = false;
        for (const auto& param : model->parameters()) {
            if (param.grad().defined() && param.grad().abs().sum().item<float>() > 0) {
                has_gradients = true;
                break;
            }
        }

        if (!has_gradients) {
            result.message = "No gradients computed";
            return result;
        }

        result.passed = true;
        result.message = "Gradients flow correctly";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Masking: holes in the ground truth must not contribute, and a batch
 *        without valid pixels must give a zero loss that can be back-propagated
 */
TestResult testLossMasking() {
    Timer timer;
    TestResult result{"Loss masking", false, "", 0.0};

    try {
        torch::manual_seed(0);
        auto gt = torch::rand({2, 1, 64, 64}) * 4.0f + 0.5f;
        auto image = torch::rand({2, 3, 64, 64});
        auto K = torch::tensor({{60.0f, 0.0f, 31.5f}, {0.0f, 60.0f, 31.5f}, {0.0f, 0.0f, 1.0f}});
        using torch::indexing::Slice;

        // Prediction equals the ground truth where it exists; the holes hold garbage
        auto gt_holes = gt.clone();
        gt_holes.index_put_({Slice(), Slice(), Slice(10, 30), Slice(20, 45)}, 0.0f);
        auto mask = gt_holes > 0.1f;

        GradientMatchingLoss grad_loss;
        ScaleInvariantLoss si_loss;
        BackProjectionLoss point_loss;
        float g = grad_loss.forward(gt, gt_holes, mask).item<float>();
        float si = si_loss.forward(gt, gt_holes, mask).item<float>();
        float pt = point_loss.forward(gt, gt_holes, K, mask).item<float>();
        if (g > 1e-5f || std::abs(si) > 1e-5f || pt > 1e-5f) {
            result.message = "Holes leak into the loss: grad " + std::to_string(g) + ", si " +
                             std::to_string(si) + ", point " + std::to_string(pt);
            return result;
        }

        // No valid pixel at all
        auto pred = (torch::rand({2, 1, 64, 64}) + 0.5f).requires_grad_(true);
        CombinedDepthLoss loss;
        auto empty = torch::zeros({2, 1, 64, 64});
        auto terms = loss.forwardTerms(pred, empty, image, K, empty > 0.1f);
        auto supervised = terms.si + terms.grad + terms.point;
        if (!supervised.requires_grad() || supervised.item<float>() != 0.0f) {
            result.message = "Empty mask must give a differentiable zero";
            return result;
        }
        terms.total.backward();
        if (!torch::isfinite(pred.grad()).all().item<bool>()) {
            result.message = "Non-finite gradient with an empty mask";
            return result;
        }

        result.passed = true;

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief The point loss must equal the mean distance between back-projected points
 */
TestResult testBackProjectionLoss() {
    Timer timer;
    TestResult result{"Back-projected point loss", false, "", 0.0};

    try {
        torch::manual_seed(0);
        int H = 24, W = 32;
        auto pred = torch::rand({1, 1, H, W}) * 4.0f + 0.5f;
        auto gt = torch::rand({1, 1, H, W}) * 4.0f + 0.5f;
        auto K = torch::tensor({{{40.0f, 0.0f, 15.2f}, {0.0f, 42.0f, 11.7f}, {0.0f, 0.0f, 1.0f}}});

        // Reference: explicit point clouds P = D * K^-1 [u v 1]^T
        auto Kinv = torch::inverse(K[0]);
        double sum = 0.0;
        for (int v = 0; v < H; ++v) {
            for (int u = 0; u < W; ++u) {
                auto pix = torch::tensor({static_cast<float>(u), static_cast<float>(v), 1.0f});
                auto dir = torch::matmul(Kinv, pix);
                auto diff = dir * (pred[0][0][v][u] - gt[0][0][v][u]);
                sum += diff.norm().item<double>();
            }
        }
        double expected = sum / (H * W);
        double got = BackProjectionLoss().forward(pred, gt, K).item<double>();
        if (std::abs(got - expected) > 1e-4) {
            result.message = "got " + std::to_string(got) + ", expected " + std::to_string(expected);
            return result;
        }

        result.passed = true;
        result.message = "matches explicit back-projection";

    } catch (const std::exception& e) {
        result.message = std::string("Exception: ") + e.what();
    }

    result.duration_ms = timer.elapsed_ms();
    return result;
}

/**
 * @brief Main test runner
 */
int main() {
    std::cout << "\n";
    std::cout << "========================================\n";
    std::cout << "  Camera-Aware Depth Estimation Tests  \n";
    std::cout << "========================================\n\n";

    std::vector<TestResult> results;

    std::cout << "Layer Tests:\n";
    std::cout << "------------\n";
    results.push_back(testFiLMLayer());
    printTestResult(results.back());

    results.push_back(testCBAM());
    printTestResult(results.back());

    results.push_back(testPCL());
    printTestResult(results.back());

    results.push_back(testRayDownsampling());
    printTestResult(results.back());

    results.push_back(testDepthResize());
    printTestResult(results.back());

    std::cout << "\nModel Tests:\n";
    std::cout << "------------\n";
    results.push_back(testBaselineUNet());
    printTestResult(results.back());

    results.push_back(testIntrinsicsUNet());
    printTestResult(results.back());

    results.push_back(testGeometryAwareNetwork());
    printTestResult(results.back());

    results.push_back(testLightweightGeometryNetwork());
    printTestResult(results.back());

    results.push_back(testBatchIndependence());
    printTestResult(results.back());

    results.push_back(testInitialDepth());
    printTestResult(results.back());

    std::cout << "\nLoss Function Tests:\n";
    std::cout << "--------------------\n";
    results.push_back(testScaleInvariantLoss());
    printTestResult(results.back());

    results.push_back(testGradientMatchingLoss());
    printTestResult(results.back());

    results.push_back(testSmoothnessLoss());
    printTestResult(results.back());

    results.push_back(testCombinedDepthLoss());
    printTestResult(results.back());

    results.push_back(testLossMasking());
    printTestResult(results.back());

    results.push_back(testBackProjectionLoss());
    printTestResult(results.back());

    std::cout << "\nGradient Tests:\n";
    std::cout << "---------------\n";
    results.push_back(testBackwardPass());
    printTestResult(results.back());

    // Summary
    int passed = 0;
    int failed = 0;
    double total_time = 0.0;

    for (const auto& r : results) {
        if (r.passed) passed++;
        else failed++;
        total_time += r.duration_ms;
    }

    std::cout << "\n========================================\n";
    std::cout << "Summary:\n";
    std::cout << "  Total tests: " << results.size() << "\n";
    std::cout << "  \033[32mPassed: " << passed << "\033[0m\n";
    if (failed > 0) {
        std::cout << "  \033[31mFailed: " << failed << "\033[0m\n";
    }
    std::cout << "  Total time: " << std::fixed << std::setprecision(2)
              << total_time << " ms\n";
    std::cout << "========================================\n\n";

    return failed > 0 ? 1 : 0;
}
