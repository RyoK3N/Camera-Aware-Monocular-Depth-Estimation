#ifndef GEOMETRY_AWARE_NETWORK_H
#define GEOMETRY_AWARE_NETWORK_H

#include <torch/torch.h>
#include "../layers/depth_head.h"
#include "../layers/camera_utils.h"
#include "../layers/film_layer.h"
#include "../layers/spatial_attention.h"
#include "../layers/pcl_layer.h"

namespace camera_aware_depth {

/**
 * @brief Double convolution with FiLM conditioning and optional ray input
 *
 * [x, rays] -> Conv -> BN -> ReLU -> FiLM -> Conv -> BN -> ReLU
 */
struct RayEnhancedConvImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::BatchNorm2d bn2{nullptr};
    FiLMLayer film{nullptr};

    bool use_rays_;

    RayEnhancedConvImpl(int in_channels, int out_channels, int camera_dim = 4, bool use_rays = true)
        : use_rays_(use_rays) {
        int total_in_channels = use_rays ? in_channels + 3 : in_channels;

        conv1 = register_module("conv1", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(total_in_channels, out_channels, 3).padding(1).bias(false)));
        bn1 = register_module("bn1", torch::nn::BatchNorm2d(out_channels));
        conv2 = register_module("conv2", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(out_channels, out_channels, 3).padding(1).bias(false)));
        bn2 = register_module("bn2", torch::nn::BatchNorm2d(out_channels));
        film = register_module("film", FiLMLayer(camera_dim, out_channels));
    }

    torch::Tensor forward(torch::Tensor x, torch::Tensor camera_params,
                          torch::optional<torch::Tensor> ray_directions = torch::nullopt) {
        if (use_rays_) {
            if (!ray_directions.has_value()) {
                throw std::runtime_error("RayEnhancedConv was built with rays but none were given");
            }
            x = torch::cat({x, raysForFeatures(ray_directions.value(), x)}, 1);
        }

        x = torch::relu(bn1(conv1(x)));
        x = film(x, camera_params);
        x = torch::relu(bn2(conv2(x)));
        return x;
    }
};
TORCH_MODULE(RayEnhancedConv);

/**
 * @brief Encoder block: MaxPool -> FiLM double convolution -> optional CBAM
 */
struct GeometryEncoderBlockImpl : torch::nn::Module {
    torch::nn::MaxPool2d pool{nullptr};
    RayEnhancedConv conv{nullptr};
    CBAM attention{nullptr};

    GeometryEncoderBlockImpl(int in_channels, int out_channels, int camera_dim = 4,
                             bool use_attention = true) {
        pool = register_module("pool", torch::nn::MaxPool2d(2));
        conv = register_module("conv", RayEnhancedConv(in_channels, out_channels, camera_dim, false));
        if (use_attention) {
            attention = register_module("attention", CBAM(out_channels));
        }
    }

    torch::Tensor forward(torch::Tensor x, torch::Tensor camera_params) {
        x = conv(pool(x), camera_params);
        if (!attention.is_empty()) {
            x = attention(x);
        }
        return x;
    }
};
TORCH_MODULE(GeometryEncoderBlock);

/**
 * @brief Decoder block: UpConv -> PCL (ray-conditioned correction) -> concat skip
 *        -> FiLM double convolution -> optional CBAM
 */
struct GeometryDecoderBlockImpl : torch::nn::Module {
    torch::nn::ConvTranspose2d up{nullptr};
    RayEnhancedConv conv{nullptr};
    PerspectiveCorrectionLayer pcl{nullptr};
    CBAM attention{nullptr};

    GeometryDecoderBlockImpl(int in_channels, int out_channels, int camera_dim = 4,
                             bool use_pcl = true, bool use_attention = true) {
        up = register_module("up", torch::nn::ConvTranspose2d(
            torch::nn::ConvTranspose2dOptions(in_channels, out_channels, 2).stride(2)));
        conv = register_module("conv", RayEnhancedConv(in_channels, out_channels, camera_dim, false));
        if (use_pcl) {
            pcl = register_module("pcl", PerspectiveCorrectionLayer(out_channels));
        }
        if (use_attention) {
            attention = register_module("attention", CBAM(out_channels));
        }
    }

    torch::Tensor forward(torch::Tensor x, torch::Tensor skip, torch::Tensor camera_params,
                          torch::Tensor ray_directions) {
        x = up(x);

        // Match the skip size when the encoder pooled an odd dimension
        int diff_h = skip.size(2) - x.size(2);
        int diff_w = skip.size(3) - x.size(3);
        if (diff_h > 0 || diff_w > 0) {
            x = torch::nn::functional::pad(x,
                torch::nn::functional::PadFuncOptions({diff_w / 2, diff_w - diff_w / 2,
                                                       diff_h / 2, diff_h - diff_h / 2}));
        }

        if (!pcl.is_empty()) {
            x = pcl(x, ray_directions);
        }

        x = torch::cat({skip, x}, 1);
        x = conv(x, camera_params);

        if (!attention.is_empty()) {
            x = attention(x);
        }
        return x;
    }
};
TORCH_MODULE(GeometryDecoderBlock);

/**
 * @brief Geometry-aware U-Net for metric depth estimation
 *
 * The network has the same depth and widths as the baseline U-Net (four
 * resolution levels and a bottleneck), so that a comparison isolates the
 * camera components:
 *
 * 1. Ray directions concatenated to the RGB input (first encoder block)
 * 2. FiLM conditioning on the normalised intrinsics in every block
 * 3. A perspective correction layer (ray-conditioned residual) at every
 *    decoder scale (optional, `use_pcl`)
 * 4. CBAM attention after every block except the first (optional, `use_attention`)
 *
 * Input:  RGB (B, 3, H, W), unit rays (B, 3, H, W), intrinsics (B, 4) = [fx, fy, cx, cy] in pixels
 * Output: depth (B, 1, H, W) in metres, in (0, max_depth)
 */
struct GeometryAwareNetworkImpl : torch::nn::Module {
    RayEnhancedConv enc1{nullptr};
    GeometryEncoderBlock enc2{nullptr};
    GeometryEncoderBlock enc3{nullptr};
    GeometryEncoderBlock enc4{nullptr};
    GeometryEncoderBlock bottleneck{nullptr};

    GeometryDecoderBlock dec4{nullptr};
    GeometryDecoderBlock dec3{nullptr};
    GeometryDecoderBlock dec2{nullptr};
    GeometryDecoderBlock dec1{nullptr};

    torch::nn::Conv2d out_conv{nullptr};

    float max_depth_;

    GeometryAwareNetworkImpl(int in_channels = 3,
                             int init_features = 64,
                             int camera_dim = 4,
                             float max_depth = 10.0f,
                             bool use_pcl = true,
                             bool use_attention = true)
        : max_depth_(max_depth) {
        int f = init_features;
        enc1 = register_module("enc1", RayEnhancedConv(in_channels, f, camera_dim, true));
        enc2 = register_module("enc2", GeometryEncoderBlock(f, f * 2, camera_dim, use_attention));
        enc3 = register_module("enc3", GeometryEncoderBlock(f * 2, f * 4, camera_dim, use_attention));
        enc4 = register_module("enc4", GeometryEncoderBlock(f * 4, f * 8, camera_dim, use_attention));
        bottleneck = register_module("bottleneck",
            GeometryEncoderBlock(f * 8, f * 16, camera_dim, use_attention));

        dec4 = register_module("dec4", GeometryDecoderBlock(f * 16, f * 8, camera_dim, use_pcl, use_attention));
        dec3 = register_module("dec3", GeometryDecoderBlock(f * 8, f * 4, camera_dim, use_pcl, use_attention));
        dec2 = register_module("dec2", GeometryDecoderBlock(f * 4, f * 2, camera_dim, use_pcl, use_attention));
        dec1 = register_module("dec1", GeometryDecoderBlock(f * 2, f, camera_dim, use_pcl, use_attention));

        out_conv = register_module("out_conv", torch::nn::Conv2d(torch::nn::Conv2dOptions(f, 1, 1)));
        initDepthOutputBias(out_conv, max_depth_);
    }

    torch::Tensor forward(torch::Tensor rgb,
                          torch::Tensor ray_directions,
                          torch::Tensor camera_intrinsics) {
        auto cam = normalizeIntrinsics(camera_intrinsics, rgb.size(3), rgb.size(2));

        auto skip1 = enc1(rgb, cam, ray_directions);
        auto skip2 = enc2(skip1, cam);
        auto skip3 = enc3(skip2, cam);
        auto skip4 = enc4(skip3, cam);

        auto x = bottleneck(skip4, cam);

        x = dec4(x, skip4, cam, ray_directions);
        x = dec3(x, skip3, cam, ray_directions);
        x = dec2(x, skip2, cam, ray_directions);
        x = dec1(x, skip1, cam, ray_directions);

        return torch::sigmoid(out_conv(x)) * max_depth_;
    }

    int64_t count_parameters() {
        int64_t total = 0;
        for (const auto& param : this->parameters()) {
            total += param.numel();
        }
        return total;
    }
};
TORCH_MODULE(GeometryAwareNetwork);

/**
 * @brief Geometry-aware network with a default width of 32
 *
 * Same architecture as GeometryAwareNetwork with all components enabled; only
 * the default number of features differs.
 */
struct LightweightGeometryNetworkImpl : GeometryAwareNetworkImpl {
    LightweightGeometryNetworkImpl(int in_channels = 3,
                                   int init_features = 32,
                                   int camera_dim = 4,
                                   float max_depth = 10.0f)
        : GeometryAwareNetworkImpl(in_channels, init_features, camera_dim, max_depth, true, true) {}
};
TORCH_MODULE(LightweightGeometryNetwork);

} // namespace camera_aware_depth

#endif // GEOMETRY_AWARE_NETWORK_H
