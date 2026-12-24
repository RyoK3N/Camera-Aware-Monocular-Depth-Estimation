#ifndef DEPTH_LOSS_H
#define DEPTH_LOSS_H

#include <cmath>
#include <map>
#include <string>
#include <torch/torch.h>

namespace camera_aware_depth {

namespace loss_detail {
/// Zero that stays connected to the graph of `pred` (used when no pixel is valid)
inline torch::Tensor zeroLike(const torch::Tensor& pred) { return (pred * 0.0).sum(); }

inline torch::Tensor validMask(const torch::Tensor& gt, const torch::optional<torch::Tensor>& mask,
                               float eps) {
    return mask.has_value() ? mask.value() : (gt > eps);
}
} // namespace loss_detail

/**
 * @brief Scale-invariant logarithmic loss
 *
 * Eigen et al., "Depth Map Prediction from a Single Image using a Multi-Scale
 * Deep Network", NeurIPS 2014.
 *
 *   L_si = (1/n) sum d_i^2 - (lambda / n^2) (sum d_i)^2,   d_i = log(pred_i) - log(gt_i)
 *
 * lambda = 1 ignores a global scale factor completely, lambda = 0 is a plain
 * L2 loss in log space. I use lambda = 0.5, which keeps half of the scale term.
 */
class ScaleInvariantLoss {
public:
    ScaleInvariantLoss(float lambda = 0.5f, float eps = 1e-6f) : lambda_(lambda), eps_(eps) {}

    torch::Tensor forward(torch::Tensor pred_depth,
                          torch::Tensor gt_depth,
                          torch::optional<torch::Tensor> valid_mask = torch::nullopt) {
        auto mask = loss_detail::validMask(gt_depth, valid_mask, eps_);

        auto log_diff = torch::log(torch::clamp(pred_depth, eps_, 1000.0f)) -
                        torch::log(torch::clamp(gt_depth, eps_, 1000.0f));
        auto d = log_diff.masked_select(mask);

        int64_t n = d.numel();
        if (n == 0) {
            return loss_detail::zeroLike(pred_depth);
        }

        auto term1 = torch::pow(d, 2).sum() / static_cast<double>(n);
        auto term2 = lambda_ * torch::pow(d.sum(), 2) / (static_cast<double>(n) * static_cast<double>(n));
        return term1 - term2;
    }

private:
    float lambda_;
    float eps_;
};

/**
 * @brief Multi-scale gradient matching loss in log-depth space
 *
 * Ranftl et al., "Towards Robust Monocular Depth Estimation: Mixing Datasets
 * for Zero-shot Cross-dataset Transfer", TPAMI 2022 (Eq. 11).
 *
 *   L_grad = (1/K) sum_k mean( |d_x R^k| + |d_y R^k| ),   R = log(pred) - log(gt)
 *
 * Pixels without ground truth are excluded: at every scale the depth is a
 * masked average of the valid pixels of each block, a block is valid when more
 * than half of its pixels are valid, and a finite difference counts only when
 * both of its pixels are valid.
 */
class GradientMatchingLoss {
public:
    GradientMatchingLoss(int num_scales = 4, float eps = 1e-6f)
        : num_scales_(num_scales), eps_(eps) {}

    torch::Tensor forward(torch::Tensor pred_depth,
                          torch::Tensor gt_depth,
                          torch::optional<torch::Tensor> valid_mask = torch::nullopt) {
        using torch::indexing::None;
        using torch::indexing::Slice;

        auto m = loss_detail::validMask(gt_depth, valid_mask, eps_).to(pred_depth.dtype());
        torch::Tensor total = loss_detail::zeroLike(pred_depth);

        for (int scale = 0; scale < num_scales_; ++scale) {
            auto pred_scale = pred_depth;
            auto gt_scale = gt_depth;
            auto m_scale = m;
            if (scale > 0) {
                int factor = 1 << scale;
                auto opts = torch::nn::functional::AvgPool2dFuncOptions(factor).stride(factor);
                auto frac = torch::nn::functional::avg_pool2d(m, opts);
                auto denom = torch::clamp_min(frac, 1e-6);
                pred_scale = torch::nn::functional::avg_pool2d(pred_depth * m, opts) / denom;
                gt_scale = torch::nn::functional::avg_pool2d(gt_depth * m, opts) / denom;
                m_scale = (frac > 0.5).to(pred_depth.dtype());
            }

            auto diff = (torch::log(torch::clamp(pred_scale, eps_, 1000.0f)) -
                         torch::log(torch::clamp(gt_scale, eps_, 1000.0f))) * m_scale;

            auto mx = m_scale.index({Slice(), Slice(), Slice(), Slice(1, None)}) *
                      m_scale.index({Slice(), Slice(), Slice(), Slice(0, -1)});
            auto my = m_scale.index({Slice(), Slice(), Slice(1, None), Slice()}) *
                      m_scale.index({Slice(), Slice(), Slice(0, -1), Slice()});
            auto gx = torch::abs(diff.index({Slice(), Slice(), Slice(), Slice(1, None)}) -
                                 diff.index({Slice(), Slice(), Slice(), Slice(0, -1)})) * mx;
            auto gy = torch::abs(diff.index({Slice(), Slice(), Slice(1, None), Slice()}) -
                                 diff.index({Slice(), Slice(), Slice(0, -1), Slice()})) * my;

            total = total + gx.sum() / torch::clamp_min(mx.sum(), 1.0) +
                            gy.sum() / torch::clamp_min(my.sum(), 1.0);
        }

        return total / num_scales_;
    }

private:
    int num_scales_;
    float eps_;
};

/**
 * @brief Edge-aware smoothness loss
 *
 * Godard et al., "Unsupervised Monocular Depth Estimation with Left-Right
 * Consistency", CVPR 2017.
 *
 *   L_smooth = mean( |d_x D| exp(-|d_x I|) + |d_y D| exp(-|d_y I|) )
 *
 * D is the prediction divided by its mean, I the RGB image. The term depends
 * only on the prediction, so it needs no validity mask.
 */
class SmoothnessLoss {
public:
    SmoothnessLoss(float eps = 1e-6f) : eps_(eps) {}

    torch::Tensor forward(torch::Tensor pred_depth, torch::Tensor image) {
        using torch::indexing::None;
        using torch::indexing::Slice;

        auto depth_mean = pred_depth.mean({2, 3}, true);
        auto depth_norm = pred_depth / (depth_mean + eps_);

        auto dx = [](const torch::Tensor& t) {
            return torch::abs(t.index({Slice(), Slice(), Slice(), Slice(1, None)}) -
                              t.index({Slice(), Slice(), Slice(), Slice(0, -1)}));
        };
        auto dy = [](const torch::Tensor& t) {
            return torch::abs(t.index({Slice(), Slice(), Slice(1, None), Slice()}) -
                              t.index({Slice(), Slice(), Slice(0, -1), Slice()}));
        };

        auto weight_x = torch::exp(-dx(image).mean(1, true));
        auto weight_y = torch::exp(-dy(image).mean(1, true));

        return (dx(depth_norm) * weight_x).mean() + (dy(depth_norm) * weight_y).mean();
    }

private:
    float eps_;
};

/**
 * @brief Back-projected point loss
 *
 * Prediction and ground truth are back-projected with the same intrinsics,
 * P = D K^-1 [u v 1]^T, and the loss is the mean Euclidean distance between
 * the two 3D points of every valid pixel. Both points lie on the same viewing
 * ray, so the distance equals
 *
 *   ||P_pred - P_gt|| = |D_pred - D_gt| * sqrt(x^2 + y^2 + 1),
 *
 * with (x, y) the normalised image coordinates of the pixel. It is an L1 loss
 * on the distance along the ray (range) in metres: an absolute-scale term whose
 * per-pixel weight comes from the camera. Supervising depth through
 * back-projected points follows Yin et al., "Enforcing Geometric Constraints
 * of Virtual Normal for Depth Prediction", ICCV 2019.
 */
class BackProjectionLoss {
public:
    BackProjectionLoss(float eps = 1e-6f) : eps_(eps) {}

    /**
     * @param intrinsics (B, 3, 3) or (3, 3), in pixels of the given depth maps
     */
    torch::Tensor forward(torch::Tensor pred_depth,
                          torch::Tensor gt_depth,
                          torch::Tensor intrinsics,
                          torch::optional<torch::Tensor> valid_mask = torch::nullopt) {
        using torch::indexing::Slice;
        int B = pred_depth.size(0);
        int H = pred_depth.size(2);
        int W = pred_depth.size(3);

        if (intrinsics.dim() == 2) {
            intrinsics = intrinsics.unsqueeze(0).expand({B, 3, 3});
        }

        auto v = torch::arange(0, H, pred_depth.options()).view({1, 1, H, 1});
        auto u = torch::arange(0, W, pred_depth.options()).view({1, 1, 1, W});
        auto fx = intrinsics.index({Slice(), 0, 0}).view({B, 1, 1, 1});
        auto fy = intrinsics.index({Slice(), 1, 1}).view({B, 1, 1, 1});
        auto cx = intrinsics.index({Slice(), 0, 2}).view({B, 1, 1, 1});
        auto cy = intrinsics.index({Slice(), 1, 2}).view({B, 1, 1, 1});

        auto x = (u - cx) / fx;
        auto y = (v - cy) / fy;
        auto ray_length = torch::sqrt(x * x + y * y + 1.0);

        auto point_error = torch::abs(pred_depth - gt_depth) * ray_length;

        auto mask = loss_detail::validMask(gt_depth, valid_mask, eps_);
        auto masked_error = point_error.masked_select(mask);
        if (masked_error.numel() == 0) {
            return loss_detail::zeroLike(pred_depth);
        }
        return masked_error.mean();
    }

private:
    float eps_;
};

/// Total loss and its unweighted terms, all computed in one pass
struct LossTerms {
    torch::Tensor total;
    torch::Tensor si;
    torch::Tensor grad;
    torch::Tensor smooth;
    torch::Tensor point;
};

/**
 * @brief Weighted sum of the four loss terms
 *
 *   L = w_si L_si + w_grad L_grad + w_smooth L_smooth + w_point L_point
 */
class CombinedDepthLoss {
public:
    CombinedDepthLoss(float si_weight = 1.0f,
                      float grad_weight = 0.1f,
                      float smooth_weight = 0.001f,
                      float point_weight = 0.01f)
        : si_weight_(si_weight),
          grad_weight_(grad_weight),
          smooth_weight_(smooth_weight),
          point_weight_(point_weight) {}

    /**
     * @brief All terms and the weighted total
     *
     * @param pred_depth (B, 1, H, W) metres
     * @param gt_depth (B, 1, H, W) metres
     * @param image (B, 3, H, W)
     * @param intrinsics (B, 3, 3) or (3, 3)
     * @param valid_mask (B, 1, H, W) bool; defaults to gt > 0
     */
    LossTerms forwardTerms(torch::Tensor pred_depth,
                           torch::Tensor gt_depth,
                           torch::Tensor image,
                           torch::Tensor intrinsics,
                           torch::optional<torch::Tensor> valid_mask = torch::nullopt) {
        LossTerms t;
        t.si = si_loss_.forward(pred_depth, gt_depth, valid_mask);
        t.grad = grad_loss_.forward(pred_depth, gt_depth, valid_mask);
        t.smooth = smooth_loss_.forward(pred_depth, image);
        t.point = point_loss_.forward(pred_depth, gt_depth, intrinsics, valid_mask);
        t.total = si_weight_ * t.si + grad_weight_ * t.grad + smooth_weight_ * t.smooth +
                  point_weight_ * t.point;
        return t;
    }

    /// Weighted total without the point term (no intrinsics needed)
    torch::Tensor forward(torch::Tensor pred_depth,
                          torch::Tensor gt_depth,
                          torch::Tensor image,
                          torch::optional<torch::Tensor> valid_mask = torch::nullopt) {
        return si_weight_ * si_loss_.forward(pred_depth, gt_depth, valid_mask) +
               grad_weight_ * grad_loss_.forward(pred_depth, gt_depth, valid_mask) +
               smooth_weight_ * smooth_loss_.forward(pred_depth, image);
    }

    /// Weighted total with the point term
    torch::Tensor forwardWithIntrinsics(torch::Tensor pred_depth,
                                        torch::Tensor gt_depth,
                                        torch::Tensor image,
                                        torch::Tensor intrinsics,
                                        torch::optional<torch::Tensor> valid_mask = torch::nullopt) {
        return forwardTerms(pred_depth, gt_depth, image, intrinsics, valid_mask).total;
    }

    /// Unweighted terms as floats, for logging
    std::map<std::string, float> getComponentsWithIntrinsics(
        torch::Tensor pred_depth,
        torch::Tensor gt_depth,
        torch::Tensor image,
        torch::Tensor intrinsics,
        torch::optional<torch::Tensor> valid_mask = torch::nullopt) {
        auto t = forwardTerms(pred_depth, gt_depth, image, intrinsics, valid_mask);
        return {{"si_loss", t.si.item<float>()},
                {"grad_loss", t.grad.item<float>()},
                {"smooth_loss", t.smooth.item<float>()},
                {"point_loss", t.point.item<float>()}};
    }

private:
    float si_weight_;
    float grad_weight_;
    float smooth_weight_;
    float point_weight_;

    ScaleInvariantLoss si_loss_;
    GradientMatchingLoss grad_loss_;
    SmoothnessLoss smooth_loss_;
    BackProjectionLoss point_loss_;
};

} // namespace camera_aware_depth

#endif // DEPTH_LOSS_H
