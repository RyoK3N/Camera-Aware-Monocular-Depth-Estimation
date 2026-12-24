#ifndef PCL_LAYER_H
#define PCL_LAYER_H

#include <torch/torch.h>
#include "camera_utils.h"

namespace camera_aware_depth {

/**
 * @brief Perspective Correction Layer (PCL)
 *
 * A residual block that corrects a feature map with the viewing ray of every
 * feature cell:
 *
 *   R  = unit rays at the resolution of F                  (B, 3, h, w)
 *   F' = F + W2 * ReLU(BN(W1 * [F, R]))
 *
 * W1 is a 3x3 convolution over the concatenation of features and rays, W2 is a
 * 1x1 convolution initialised to zero, so the layer is the identity at
 * initialisation and learns the correction during training.
 *
 * Feeding per-pixel camera maps to the decoder at every scale follows
 * CAM-Convs (Facil et al., CVPR 2019); concatenating coordinate channels
 * follows CoordConv (Liu et al., NeurIPS 2018); the residual form follows
 * He et al. (CVPR 2016).
 *
 * The layer never resamples the feature map, so features stay aligned with the
 * skip connections and with the output pixels.
 */
struct PerspectiveCorrectionLayerImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::BatchNorm2d bn{nullptr};
    torch::nn::Conv2d conv2{nullptr};

    explicit PerspectiveCorrectionLayerImpl(int feature_channels) {
        conv1 = register_module("conv1", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(feature_channels + 3, feature_channels, 3).padding(1).bias(false)));
        bn = register_module("bn", torch::nn::BatchNorm2d(feature_channels));
        conv2 = register_module("conv2", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(feature_channels, feature_channels, 1)));

        torch::nn::init::zeros_(conv2->weight);
        torch::nn::init::zeros_(conv2->bias);
    }

    /**
     * @param features Feature map (B, C, h, w)
     * @param ray_directions Unit rays (B, 3, H, W) with H = k h, W = k w for an integer k >= 1
     * @return Corrected features (B, C, h, w)
     */
    torch::Tensor forward(torch::Tensor features, torch::Tensor ray_directions) {
        auto rays = raysForFeatures(ray_directions, features);
        auto r = conv1(torch::cat({features, rays}, 1));
        r = torch::relu(bn(r));
        return features + conv2(r);
    }
};
TORCH_MODULE(PerspectiveCorrectionLayer);

} // namespace camera_aware_depth

#endif // PCL_LAYER_H
