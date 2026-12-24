#ifndef CAMERA_UTILS_H
#define CAMERA_UTILS_H

#include <torch/torch.h>

namespace camera_aware_depth {

/**
 * @brief Camera helpers shared by the models, the loader and the trainer.
 *
 * Convention: pixel (u, v) has integer coordinates at the pixel centre and the
 * principal point (cx, cy) is expressed in the same coordinates, so the
 * normalised image coordinates of a pixel are x = (u - cx) / fx, y = (v - cy) / fy.
 */

/// (B,3,3) intrinsics matrix -> (B,4) vector [fx, fy, cx, cy]
inline torch::Tensor intrinsicsVector(const torch::Tensor& K) {
    using torch::indexing::Slice;
    return torch::stack({K.index({Slice(), 0, 0}), K.index({Slice(), 1, 1}),
                         K.index({Slice(), 0, 2}), K.index({Slice(), 1, 2})}, 1);
}

/**
 * @brief Resolution-independent encoding of [fx, fy, cx, cy] in pixels.
 *
 * Output: [fx / W, fy / H, 2 cx / W - 1, 2 cy / H - 1]. The first two entries
 * equal 1 / (2 tan(FOV / 2)), so they describe the field of view and do not
 * change when the image is resized.
 */
inline torch::Tensor normalizeIntrinsics(const torch::Tensor& k4, int width, int height) {
    using torch::indexing::Slice;
    auto fx = k4.index({Slice(), 0}) / static_cast<float>(width);
    auto fy = k4.index({Slice(), 1}) / static_cast<float>(height);
    auto cx = k4.index({Slice(), 2}) / static_cast<float>(width) * 2.0f - 1.0f;
    auto cy = k4.index({Slice(), 3}) / static_cast<float>(height) * 2.0f - 1.0f;
    return torch::stack({fx, fy, cx, cy}, 1);
}

/**
 * @brief Nearest-neighbour resize of (..., h, w) to (..., H, W) with pixel centres.
 *
 * Target pixel i takes source pixel floor((i + 0.5) * h / H), the source pixel
 * under its centre. This is the convention of the bilinear image resize and of
 * the intrinsics update u' = (u + 0.5) s - 0.5, so depth, image and intrinsics
 * stay registered. No values are interpolated, so depth is never mixed across
 * object boundaries or sensor holes.
 */
inline torch::Tensor resizeNearestCentre(const torch::Tensor& t, int64_t H, int64_t W) {
    const int64_t h = t.size(-2), w = t.size(-1);
    if (h == H && w == W) return t;
    auto index = [&](int64_t out, int64_t in) {
        auto i = (torch::arange(out, torch::kFloat64) + 0.5) * (static_cast<double>(in) / out);
        return torch::clamp(i.floor().to(torch::kLong), 0, in - 1).to(t.device());
    };
    return t.index_select(-2, index(H, h)).index_select(-1, index(W, w));
}

/**
 * @brief Bilinear, anti-aliased resize of an image (3, h, w) in [0, 1] to (3, H, W).
 *
 * The anti-aliasing filter matters when the image is reduced: plain bilinear
 * sampling aliases fine texture.
 */
inline torch::Tensor resizeImageAntialiased(const torch::Tensor& rgb, int64_t H, int64_t W) {
    if (rgb.size(1) == H && rgb.size(2) == W) return rgb;
    return torch::clamp(torch::nn::functional::interpolate(
        rgb.unsqueeze(0),
        torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>{H, W})
            .mode(torch::kBilinear)
            .align_corners(false)
            .antialias(true)
    ).squeeze(0), 0.0f, 1.0f);
}

/**
 * @brief Intrinsics (3, 3) of an image resized from (h, w) to (H, W).
 *
 * Pixel centres have integer coordinates, so a resize by s maps u to
 * (u + 0.5) s - 0.5; the focal length is multiplied by s.
 */
inline torch::Tensor resizeIntrinsics(const torch::Tensor& K, int64_t h, int64_t w, int64_t H, int64_t W) {
    const float sx = static_cast<float>(W) / w, sy = static_cast<float>(H) / h;
    auto out = K.clone();
    out[0][0] = K[0][0].item<float>() * sx;
    out[1][1] = K[1][1].item<float>() * sy;
    out[0][2] = (K[0][2].item<float>() + 0.5f) * sx - 0.5f;
    out[1][2] = (K[1][2].item<float>() + 0.5f) * sy - 0.5f;
    return out;
}

/// Unit ray directions (B,3,H,W) for intrinsics K (B,3,3): r = K^-1 [u v 1]^T / ||.||
inline torch::Tensor raysFromIntrinsics(const torch::Tensor& K, int H, int W) {
    using torch::indexing::Slice;
    int B = K.size(0);
    auto opts = K.options();
    auto v = torch::arange(0, H, opts).view({1, H, 1}).expand({B, H, W});
    auto u = torch::arange(0, W, opts).view({1, 1, W}).expand({B, H, W});
    auto fx = K.index({Slice(), 0, 0}).view({B, 1, 1});
    auto fy = K.index({Slice(), 1, 1}).view({B, 1, 1});
    auto cx = K.index({Slice(), 0, 2}).view({B, 1, 1});
    auto cy = K.index({Slice(), 1, 2}).view({B, 1, 1});
    auto x = (u - cx) / fx;
    auto y = (v - cy) / fy;
    auto n = torch::sqrt(x * x + y * y + 1.0);
    return torch::stack({x / n, y / n, 1.0 / n}, 1);
}

/**
 * @brief Ray directions of a feature map that is `factor` times smaller.
 *
 * The normalised image coordinates (x, y) = (r_x / r_z, r_y / r_z) are linear in
 * the pixel coordinates, so their average over a factor x factor block is
 * exactly the coordinate of the block centre. I average (x, y) and normalise
 * again, which gives the unit ray through the centre of every feature cell.
 * Averaging the unit vectors directly would not give unit vectors.
 */
inline torch::Tensor downsampleRays(const torch::Tensor& rays, int factor) {
    if (factor <= 1) return rays;
    using torch::indexing::Slice;
    auto z = rays.index({Slice(), Slice(2, 3)});
    auto xy = rays.index({Slice(), Slice(0, 2)}) / z;
    xy = torch::nn::functional::avg_pool2d(
        xy, torch::nn::functional::AvgPool2dFuncOptions(factor).stride(factor));
    auto n = torch::sqrt((xy * xy).sum(1, true) + 1.0);
    return torch::cat({xy / n, 1.0 / n}, 1);
}

/// Ray map matched to the spatial size of `features` (integer downsampling factor)
inline torch::Tensor raysForFeatures(const torch::Tensor& rays, const torch::Tensor& features) {
    int factor = static_cast<int>(rays.size(2) / features.size(2));
    auto r = downsampleRays(rays, factor);
    if (r.size(2) != features.size(2) || r.size(3) != features.size(3)) {
        throw std::runtime_error("Ray map and feature map sizes are not related by an integer factor; "
                                 "use an input size divisible by 16");
    }
    return r;
}

} // namespace camera_aware_depth

#endif // CAMERA_UTILS_H
