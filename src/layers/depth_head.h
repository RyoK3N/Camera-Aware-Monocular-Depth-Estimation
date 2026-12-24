#ifndef DEPTH_HEAD_H
#define DEPTH_HEAD_H

#include <torch/torch.h>
#include <cmath>

namespace camera_aware_depth {

/**
 * @brief Initialise the bias of the depth output convolution.
 *
 * Every model ends with depth = max_depth * sigmoid(out_conv(x)). With a zero
 * bias the untrained network predicts max_depth / 2 everywhere (5 m for the
 * default 10 m range), about twice the typical indoor depth. The first few
 * hundred steps are then spent on moving one global scale, and how fast that
 * happens depends on the random initialisation.
 *
 * I set the bias so that the untrained network predicts `initial_depth`
 * instead, the same idea as the prior-probability bias of Lin et al.,
 * "Focal Loss for Dense Object Detection", ICCV 2017 (Section 4.1).
 *
 * @param out_conv Final 1x1 convolution
 * @param max_depth Upper bound of the sigmoid output (metres)
 * @param initial_depth Depth predicted at initialisation (metres); by default
 *        max_depth / 4, i.e. 2.5 m for the 10 m indoor range (the median depth
 *        of SUN RGB-D is 2.1 m)
 */
inline void initDepthOutputBias(torch::nn::Conv2d& out_conv, float max_depth, float initial_depth = -1.0f) {
    if (initial_depth <= 0.0f || initial_depth >= max_depth) initial_depth = 0.25f * max_depth;
    float p = initial_depth / max_depth;
    torch::NoGradGuard no_grad;
    out_conv->bias.fill_(std::log(p / (1.0f - p)));
}

} // namespace camera_aware_depth

#endif // DEPTH_HEAD_H
