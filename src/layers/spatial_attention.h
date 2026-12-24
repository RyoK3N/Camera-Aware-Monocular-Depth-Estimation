#ifndef SPATIAL_ATTENTION_H
#define SPATIAL_ATTENTION_H

#include <torch/torch.h>

namespace camera_aware_depth {

/**
 * @brief Channel and spatial attention (CBAM) in residual form
 *
 * Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018, compute
 * a channel gate from the average- and max-pooled feature vector and a spatial
 * gate from the channel-wise average and maximum:
 *
 *   z_c = MLP(AvgPool(F)) + MLP(MaxPool(F))          (B, C)
 *   z_s = Conv7x7([mean_c(F); max_c(F)])             (B, 1, H, W)
 *
 * The original gates are sigmoid(z), which lie in (0, 1) and can only
 * attenuate. In the paper the block sits inside a residual branch, so the
 * identity path is untouched. This U-Net has no residual branches: a
 * sigmoid gate on the main path starts by scaling every feature map by about
 * 0.25 (two gates near 0.5), and the last decoder block feeds the depth head
 * directly, without a normalisation layer in between.
 *
 * I therefore use the residual attention form of Wang et al., "Residual
 * Attention Network for Image Classification", CVPR 2017, F' = (1 + M) F, with
 * a zero-centred mask M = tanh(z / 2) in (-1, 1). Since 1 + tanh(z / 2) =
 * 2 sigmoid(z), the gate is
 *
 *   g = 2 sigmoid(z)   in (0, 2)
 *
 * and the last layer that produces z is initialised to zero, so g = 1 and the
 * block is the identity at initialisation, like the FiLM and perspective
 * correction layers. The block can amplify as well as attenuate.
 */

/// Channel gate g_c = 2 sigmoid(MLP(avg) + MLP(max)), shape (B, C, 1, 1)
struct ChannelAttentionImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr};
    torch::nn::Linear fc2{nullptr};

    explicit ChannelAttentionImpl(int channels, int reduction_ratio = 16) {
        int reduced = std::max(1, channels / reduction_ratio);
        fc1 = register_module("fc1", torch::nn::Linear(channels, reduced));
        fc2 = register_module("fc2", torch::nn::Linear(reduced, channels));
        torch::nn::init::zeros_(fc2->weight);
        torch::nn::init::zeros_(fc2->bias);
    }

    torch::Tensor forward(torch::Tensor x) {
        auto avg = x.mean({2, 3});
        auto max = x.amax({2, 3});
        auto z = fc2(torch::relu(fc1(avg))) + fc2(torch::relu(fc1(max)));
        return (2.0 * torch::sigmoid(z)).unsqueeze(-1).unsqueeze(-1);
    }
};
TORCH_MODULE(ChannelAttention);

/// Spatial gate g_s = 2 sigmoid(Conv([mean_c; max_c])), shape (B, 1, H, W)
struct SpatialAttentionImpl : torch::nn::Module {
    torch::nn::Conv2d conv{nullptr};

    explicit SpatialAttentionImpl(int kernel_size = 7) {
        conv = register_module("conv", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(2, 1, kernel_size).padding(kernel_size / 2).bias(false)));
        torch::nn::init::zeros_(conv->weight);
    }

    torch::Tensor forward(torch::Tensor x) {
        auto avg = x.mean(1, true);
        auto max = x.amax(1, true);
        return 2.0 * torch::sigmoid(conv(torch::cat({avg, max}, 1)));
    }
};
TORCH_MODULE(SpatialAttention);

/**
 * @brief CBAM: channel gate followed by spatial gate
 *
 *   F'  = g_c(F)  * F
 *   F'' = g_s(F') * F'
 *
 * With `record` set, the gates of the last forward pass are kept in
 * `last_channel_gate` (B, C, 1, 1) and `last_spatial_gate` (B, 1, H, W) for
 * visualisation.
 */
struct CBAMImpl : torch::nn::Module {
    ChannelAttention channel_attention{nullptr};
    SpatialAttention spatial_attention{nullptr};

    bool record = false;
    torch::Tensor last_channel_gate, last_spatial_gate;

    explicit CBAMImpl(int channels, int reduction_ratio = 16, int spatial_kernel = 7) {
        channel_attention = register_module("channel_attention",
            ChannelAttention(channels, reduction_ratio));
        spatial_attention = register_module("spatial_attention",
            SpatialAttention(spatial_kernel));
    }

    torch::Tensor forward(torch::Tensor x) {
        auto gc = channel_attention(x);
        x = x * gc;
        auto gs = spatial_attention(x);
        if (record) {
            last_channel_gate = gc.detach();
            last_spatial_gate = gs.detach();
        }
        return x * gs;
    }

    /// Channel gate (B, C, 1, 1) and spatial gate (B, 1, H, W) for an input
    std::pair<torch::Tensor, torch::Tensor> getAttentionMaps(torch::Tensor x) {
        auto gc = channel_attention(x);
        return std::make_pair(gc, spatial_attention(x * gc));
    }
};
TORCH_MODULE(CBAM);

} // namespace camera_aware_depth

#endif // SPATIAL_ATTENTION_H
