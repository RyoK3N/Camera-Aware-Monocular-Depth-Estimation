#ifndef PCL_LAYER_H
#define PCL_LAYER_H

#include <torch/torch.h>
#include "camera_utils.h"

namespace camera_aware_depth {

/**
 * @brief Perspective Correction Layer (PCL)
 *
 * A per-pixel affine correction of a feature map whose coefficients are a
 * function of the viewing ray of every feature cell only:
 *
 *   R            = unit rays at the resolution of F                (B, 3, h, w)
 *   h            = ReLU(W2 ReLU(W1 R))                             1x1 convolutions
 *   gamma, beta  = Wg h, Wb h                                      (B, C, h, w)
 *   F'           = F + gamma * F + beta
 *
 * Wg and Wb are initialised to zero, so the layer is the identity at
 * initialisation.
 *
 * Why this form. Depth along the optical axis and distance along the ray
 * differ by the factor r_z of the ray, and the size at which an object appears
 * depends on where in the image it is seen. Both are corrections that depend
 * on the ray of the pixel and act on the features as a scale and a shift. FiLM
 * (Perez et al., AAAI 2018) applies one scale and shift per image from the
 * intrinsics; this layer applies one per pixel from the ray, in the way
 * spatially-adaptive normalisation modulates features with a per-pixel map
 * (Park et al., CVPR 2019). Feeding per-pixel camera maps to the decoder at
 * every scale follows CAM-Convs (Facil et al., CVPR 2019).
 *
 * The convolutions are 1x1 and there is no normalisation layer, so the
 * correction of a cell depends only on its own ray and features and not on
 * the other images of the batch. Without the rays the layer cannot produce a
 * correction that varies over the image: an ablation that removes it therefore
 * measures the effect of the rays and not of additional convolutions on the
 * features.
 *
 * The layer never resamples the feature map, so features stay aligned with the
 * skip connections and with the output pixels.
 */
struct PerspectiveCorrectionLayerImpl : torch::nn::Module {
    torch::nn::Conv2d ray1{nullptr};
    torch::nn::Conv2d ray2{nullptr};
    torch::nn::Conv2d to_gamma{nullptr};
    torch::nn::Conv2d to_beta{nullptr};

    /// With `record` set, the correction of the last forward pass is kept for visualisation
    bool record = false;
    torch::Tensor last_correction, last_input, last_gamma;

    explicit PerspectiveCorrectionLayerImpl(int feature_channels, int hidden = 64) {
        ray1 = register_module("ray1", torch::nn::Conv2d(torch::nn::Conv2dOptions(3, hidden, 1)));
        ray2 = register_module("ray2", torch::nn::Conv2d(torch::nn::Conv2dOptions(hidden, hidden, 1)));
        to_gamma = register_module("to_gamma", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(hidden, feature_channels, 1)));
        to_beta = register_module("to_beta", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(hidden, feature_channels, 1)));

        torch::nn::init::zeros_(to_gamma->weight);
        torch::nn::init::zeros_(to_gamma->bias);
        torch::nn::init::zeros_(to_beta->weight);
        torch::nn::init::zeros_(to_beta->bias);
    }

    /// gamma and beta, each (B, C, h, w), for a ray map (B, 3, h, w)
    std::pair<torch::Tensor, torch::Tensor> modulation(torch::Tensor rays) {
        auto h = torch::relu(ray2(torch::relu(ray1(rays))));
        return std::make_pair(to_gamma(h), to_beta(h));
    }

    /**
     * @param features Feature map (B, C, h, w)
     * @param ray_directions Unit rays (B, 3, H, W) with H = k h, W = k w for an integer k >= 1
     * @return Corrected features (B, C, h, w)
     */
    torch::Tensor forward(torch::Tensor features, torch::Tensor ray_directions) {
        auto [gamma, beta] = modulation(raysForFeatures(ray_directions, features));
        auto correction = gamma * features + beta;
        if (record) {
            last_correction = correction.detach();
            last_input = features.detach();
            last_gamma = gamma.detach();
        }
        return features + correction;
    }
};
TORCH_MODULE(PerspectiveCorrectionLayer);

} // namespace camera_aware_depth

#endif // PCL_LAYER_H
