#ifndef FEATURE_VIZ_H
#define FEATURE_VIZ_H

/**
 * @file feature_viz.h
 * @brief Figures of what each camera component of a network does on one image.
 *
 * Ray field           ray directions on the image, off-axis angle, ray pyramid
 * Back-projection     top view of the scene with the rays cast from the camera
 * FiLM                gamma and beta of every block for the camera of the image
 * Attention (CBAM)    spatial and channel gates of every block
 * Perspective corr.   size of the correction and how much of it comes from the rays
 * Intrinsics sweep    prediction when the focal length given to the network changes
 * Ray ablation        prediction when the rays are replaced by the optical axis
 *
 * All functions work on CPU tensors and return 8-bit BGR images.
 */

#include "../inference/inference_utils.h"

namespace camera_aware_depth {
namespace viz {

constexpr int kCellWidth = 400;
const cv::Scalar kInk(40, 40, 40);
const cv::Scalar kWhite(255, 255, 255);

// ----------------------------------------------------------------------------
// Basic drawing
// ----------------------------------------------------------------------------
inline void put(cv::Mat& img, const std::string& text, int x, int y, double scale = 0.42,
                cv::Scalar colour = kInk) {
    cv::putText(img, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv::LINE_AA);
}

inline std::string fmt(double v, int digits = 2) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(digits) << v;
    return ss.str();
}

/// RGB tensor (3, H, W) in [0, 1] -> BGR image
inline cv::Mat toBgr(torch::Tensor rgb) {
    auto u8 = torch::clamp(rgb.cpu().permute({1, 2, 0}) * 255.0, 0, 255).to(torch::kU8).contiguous();
    cv::Mat m(static_cast<int>(u8.size(0)), static_cast<int>(u8.size(1)), CV_8UC3, u8.data_ptr());
    cv::Mat bgr;
    cv::cvtColor(m, bgr, cv::COLOR_RGB2BGR);
    return bgr;
}

/// Grey version of an image, still three channels, lightened so overlays stay readable
inline cv::Mat greyBase(const cv::Mat& bgr) {
    cv::Mat g, out;
    cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
    cv::cvtColor(g, out, cv::COLOR_GRAY2BGR);
    return out;
}

/// Scalar map (H, W) with a sequential colour map between lo and hi
inline cv::Mat sequential(torch::Tensor v, float lo, float hi, int colormap = cv::COLORMAP_VIRIDIS) {
    v = v.cpu().to(torch::kFloat32);
    auto u8 = torch::clamp((v - lo) / std::max(hi - lo, 1e-12f) * 255.0, 0, 255).to(torch::kU8).contiguous();
    cv::Mat g(static_cast<int>(u8.size(0)), static_cast<int>(u8.size(1)), CV_8UC1, u8.data_ptr());
    cv::Mat out;
    cv::applyColorMap(g, out, colormap);
    return out.clone();
}

/// Scalar map (H, W) with a blue - white - red map: blue below `centre`, red above
inline cv::Mat diverging(torch::Tensor v, float centre, float half_range) {
    v = v.cpu().to(torch::kFloat32);
    auto t = torch::clamp((v - centre) / std::max(half_range, 1e-12f), -1.0, 1.0);
    auto a = torch::abs(t).unsqueeze(-1);                       // (H, W, 1)
    auto pos = (t > 0).to(torch::kFloat32).unsqueeze(-1);
    // BGR end colours: red (43, 24, 178) above the centre, blue (172, 102, 33) below
    auto red = torch::tensor({43.0f, 24.0f, 178.0f}).view({1, 1, 3});
    auto blue = torch::tensor({172.0f, 102.0f, 33.0f}).view({1, 1, 3});
    auto end = pos * red + (1.0 - pos) * blue;
    auto img = (255.0 + a * (end - 255.0)).to(torch::kU8).contiguous();
    cv::Mat m(static_cast<int>(img.size(0)), static_cast<int>(img.size(1)), CV_8UC3, img.data_ptr());
    return m.clone();
}

/// Resize to the cell width, keeping the aspect ratio
inline cv::Mat cell(const cv::Mat& img, int interpolation = cv::INTER_LINEAR, int width = kCellWidth) {
    cv::Mat out;
    int height = static_cast<int>(std::lround(static_cast<double>(img.rows) * width / img.cols));
    cv::resize(img, out, cv::Size(width, height), 0, 0, interpolation);
    return out;
}

inline cv::Mat overlay(const cv::Mat& base, const cv::Mat& heat, double alpha) {
    cv::Mat out;
    cv::addWeighted(heat, alpha, base, 1.0 - alpha, 0.0, out);
    return out;
}

/// Add one or two lines of text above an image
inline cv::Mat titled(const cv::Mat& img, const std::string& title, const std::string& sub = "") {
    const int bar = sub.empty() ? 22 : 40;
    cv::Mat out(img.rows + bar, img.cols, CV_8UC3, kWhite);
    img.copyTo(out(cv::Rect(0, bar, img.cols, img.rows)));
    put(out, title, 4, 15, 0.45);
    if (!sub.empty()) put(out, sub, 4, 33, 0.38, cv::Scalar(90, 90, 90));
    return out;
}

inline cv::Mat hcat(const std::vector<cv::Mat>& imgs, int gap = 8) {
    int h = 0, w = 0;
    for (auto& m : imgs) {
        h = std::max(h, m.rows);
        w += m.cols + gap;
    }
    cv::Mat out(h, std::max(1, w - gap), CV_8UC3, kWhite);
    int x = 0;
    for (auto& m : imgs) {
        m.copyTo(out(cv::Rect(x, 0, m.cols, m.rows)));
        x += m.cols + gap;
    }
    return out;
}

inline cv::Mat vcat(const std::vector<cv::Mat>& imgs, int gap = 8) {
    int h = 0, w = 0;
    for (auto& m : imgs) {
        w = std::max(w, m.cols);
        h += m.rows + gap;
    }
    cv::Mat out(std::max(1, h - gap), w, CV_8UC3, kWhite);
    int y = 0;
    for (auto& m : imgs) {
        m.copyTo(out(cv::Rect(0, y, m.cols, m.rows)));
        y += m.rows + gap;
    }
    return out;
}

/// Horizontal colour bar with the two end values written below
inline cv::Mat colourBar(bool is_diverging, float lo, float hi, const std::string& unit, int width = kCellWidth,
                         int colormap = cv::COLORMAP_VIRIDIS) {
    auto ramp = torch::linspace(lo, hi, width).view({1, width}).expand({10, width});
    cv::Mat bar = is_diverging ? diverging(ramp, 0.5f * (lo + hi), 0.5f * (hi - lo))
                               : sequential(ramp, lo, hi, colormap);
    cv::Mat out(28, width, CV_8UC3, kWhite);
    bar.copyTo(out(cv::Rect(0, 0, width, 10)));
    put(out, fmt(lo) + " " + unit, 2, 24, 0.36);
    std::string right = fmt(hi) + " " + unit;
    put(out, right, width - 8 * static_cast<int>(right.size()), 24, 0.36);
    return out;
}

struct Series {
    std::string name;
    std::vector<double> y;
    cv::Scalar colour;
    bool dashed = false;
};

/// Fixed order of line colours (BGR)
inline cv::Scalar seriesColour(size_t i) {
    static const std::vector<cv::Scalar> c = {
        {180, 119, 31}, {14, 127, 255}, {44, 160, 44}, {40, 39, 214}, {189, 103, 148},
        {75, 86, 140}, {194, 119, 227}, {127, 127, 127}, {34, 189, 188}, {207, 190, 23}};
    return c[i % c.size()];
}

/// Line plot with axes, ticks and a legend
inline cv::Mat linePlot(const std::vector<double>& x, const std::vector<Series>& series, const std::string& title,
                        const std::string& xlabel, const std::string& ylabel, int width = 620, int height = 360) {
    const int left = 62, right = 170, top = 30, bottom = 44;
    cv::Mat img(height, width, CV_8UC3, kWhite);
    double x0 = *std::min_element(x.begin(), x.end()), x1 = *std::max_element(x.begin(), x.end());
    double y0 = 1e300, y1 = -1e300;
    for (auto& s : series) {
        for (double v : s.y) {
            if (!std::isfinite(v)) continue;
            y0 = std::min(y0, v);
            y1 = std::max(y1, v);
        }
    }
    if (y0 > y1) { y0 = 0; y1 = 1; }
    if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
    double pad = 0.06 * (y1 - y0);
    y0 -= pad;
    y1 += pad;
    const int pw = width - left - right, ph = height - top - bottom;
    auto px = [&](double v) { return left + static_cast<int>(std::lround((v - x0) / std::max(x1 - x0, 1e-12) * pw)); };
    auto py = [&](double v) { return top + ph - static_cast<int>(std::lround((v - y0) / (y1 - y0) * ph)); };

    for (int i = 0; i <= 4; ++i) {
        double v = y0 + (y1 - y0) * i / 4.0;
        cv::line(img, {left, py(v)}, {left + pw, py(v)}, cv::Scalar(228, 228, 228), 1);
        put(img, fmt(v, std::abs(y1 - y0) < 0.5 ? 3 : 2), 6, py(v) + 4, 0.36);
    }
    for (double v : x) {
        cv::line(img, {px(v), top + ph}, {px(v), top + ph + 4}, kInk, 1);
        put(img, fmt(v), px(v) - 12, top + ph + 18, 0.36);
    }
    cv::rectangle(img, {left, top}, {left + pw, top + ph}, cv::Scalar(120, 120, 120), 1);
    put(img, title, left, 18, 0.45);
    put(img, xlabel, left + pw / 2 - 4 * static_cast<int>(xlabel.size()), height - 8, 0.4);
    put(img, ylabel, left + pw + 10, top + 10, 0.38, cv::Scalar(90, 90, 90));

    int ly = top + 34;
    for (auto& s : series) {
        for (size_t i = 0; i + 1 < x.size() && i + 1 < s.y.size(); ++i) {
            if (!std::isfinite(s.y[i]) || !std::isfinite(s.y[i + 1])) continue;
            cv::Point a(px(x[i]), py(s.y[i])), b(px(x[i + 1]), py(s.y[i + 1]));
            if (s.dashed) {
                for (int k = 0; k < 10; k += 2) {
                    cv::line(img, a + (b - a) * k / 10, a + (b - a) * (k + 1) / 10, s.colour, 1, cv::LINE_AA);
                }
            } else {
                cv::line(img, a, b, s.colour, 2, cv::LINE_AA);
            }
        }
        if (!s.dashed) {
            for (size_t i = 0; i < x.size() && i < s.y.size(); ++i) {
                if (std::isfinite(s.y[i])) cv::circle(img, {px(x[i]), py(s.y[i])}, 3, s.colour, -1, cv::LINE_AA);
            }
        }
        cv::line(img, {left + pw + 10, ly - 4}, {left + pw + 28, ly - 4}, s.colour, s.dashed ? 1 : 2, cv::LINE_AA);
        put(img, s.name, left + pw + 34, ly, 0.36);
        ly += 16;
    }
    return img;
}

// ----------------------------------------------------------------------------
// Recording the intermediate quantities of the camera components
// ----------------------------------------------------------------------------
struct FilmRecord {
    std::string name;
    torch::Tensor gamma, beta;  // (C)
};
struct AttentionRecord {
    std::string name;
    torch::Tensor channel;  // (C)
    torch::Tensor spatial;  // (h, w)
};
struct CorrectionRecord {
    std::string name;
    torch::Tensor input, correction;  // (C, h, w)
    PerspectiveCorrectionLayerImpl* layer = nullptr;
};
struct FeatureRecords {
    std::vector<FilmRecord> film;
    std::vector<AttentionRecord> attention;
    std::vector<CorrectionRecord> correction;
};

/// Switch the recording of FiLM, CBAM and perspective correction layers on or off
inline void setRecording(torch::nn::Module& model, bool on) {
    for (auto& item : model.named_modules("", false)) {
        if (auto* f = item.value()->as<FiLMLayerImpl>()) f->record = on;
        if (auto* a = item.value()->as<CBAMImpl>()) a->record = on;
        if (auto* p = item.value()->as<PerspectiveCorrectionLayerImpl>()) p->record = on;
    }
}

/// Quantities of the first image of the last forward pass, in the order of the network
inline FeatureRecords collectRecords(torch::nn::Module& model) {
    FeatureRecords r;
    for (auto& item : model.named_modules("", false)) {
        if (auto* f = item.value()->as<FiLMLayerImpl>()) {
            if (f->last_gamma.defined()) {
                r.film.push_back({item.key(), f->last_gamma[0].cpu(), f->last_beta[0].cpu()});
            }
        }
        if (auto* a = item.value()->as<CBAMImpl>()) {
            if (a->last_spatial_gate.defined()) {
                r.attention.push_back({item.key(), a->last_channel_gate[0].flatten().cpu(),
                                       a->last_spatial_gate[0][0].cpu()});
            }
        }
        if (auto* p = item.value()->as<PerspectiveCorrectionLayerImpl>()) {
            if (p->last_correction.defined()) {
                r.correction.push_back({item.key(), p->last_input[0], p->last_correction[0], p});
            }
        }
    }
    return r;
}

/// Forward pass of one sample with recording; returns depth (1, H, W) on the CPU
inline torch::Tensor forwardRecorded(DepthModel& model, const InputSample& s, torch::Device device,
                                     FeatureRecords& records) {
    setRecording(*model.mod, true);
    auto depth = predictDepth(model, s, device);
    records = collectRecords(*model.mod);
    setRecording(*model.mod, false);
    return depth;
}

// ----------------------------------------------------------------------------
// Ray field
// ----------------------------------------------------------------------------
struct CameraInfo {
    float fx, fy, cx, cy;
    float hfov_deg, vfov_deg;
};

inline CameraInfo cameraInfo(const torch::Tensor& K, int H, int W) {
    CameraInfo c;
    c.fx = K[0][0].item<float>();
    c.fy = K[1][1].item<float>();
    c.cx = K[0][2].item<float>();
    c.cy = K[1][2].item<float>();
    const float deg = 180.0f / static_cast<float>(M_PI);
    c.hfov_deg = (std::atan((W - 1 - c.cx) / c.fx) + std::atan(c.cx / c.fx)) * deg;
    c.vfov_deg = (std::atan((H - 1 - c.cy) / c.fy) + std::atan(c.cy / c.fy)) * deg;
    return c;
}

/// Angle between each ray and the optical axis in degrees, (H, W)
inline torch::Tensor offAxisAngle(const torch::Tensor& rays) {
    return torch::acos(torch::clamp(rays[2], -1.0, 1.0)) * (180.0 / M_PI);
}

/// Draw the iso-lines of a scalar map on an image of any size
inline void drawIsoLines(cv::Mat& img, torch::Tensor value, const std::vector<float>& levels,
                         cv::Scalar colour, const std::string& unit) {
    value = value.cpu().to(torch::kFloat32).contiguous();
    cv::Mat v(static_cast<int>(value.size(0)), static_cast<int>(value.size(1)), CV_32FC1, value.data_ptr());
    cv::Mat big;
    cv::resize(v, big, img.size(), 0, 0, cv::INTER_LINEAR);
    for (float level : levels) {
        cv::Mat mask = big < level;
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
        for (auto& c : contours) {
            if (c.size() < 40) continue;
            // Contours that run along the image border are not iso-lines
            std::vector<cv::Point> inside;
            for (auto& p : c) {
                if (p.x > 0 && p.y > 0 && p.x < img.cols - 1 && p.y < img.rows - 1) inside.push_back(p);
            }
            for (auto& p : inside) img.at<cv::Vec3b>(p) = cv::Vec3b(colour[0], colour[1], colour[2]);
            if (!inside.empty()) {
                auto top = *std::min_element(inside.begin(), inside.end(),
                                             [](const cv::Point& a, const cv::Point& b) { return a.y < b.y; });
                put(img, fmt(level, 0) + unit, std::min(top.x + 3, img.cols - 34), std::max(top.y + 12, 12), 0.34,
                    colour);
            }
        }
    }
}

/**
 * @brief Ray field of one image
 *
 * Panel 1: image with the principal point, arrows that show the sideways
 *          component (r_x, r_y) of the unit ray, and iso-lines of the angle to
 *          the optical axis. Panels 2 to 4: the three ray components that the
 *          network receives.
 */
inline cv::Mat raysFigure(const InputSample& s) {
    const int H = static_cast<int>(s.rgb.size(1)), W = static_cast<int>(s.rgb.size(2));
    auto rays = raysFromIntrinsics(s.K.unsqueeze(0), H, W).squeeze(0);
    auto cam = cameraInfo(s.K, H, W);
    auto angle = offAxisAngle(rays);
    const float max_angle = angle.max().item<float>();
    std::vector<float> levels;
    for (float a = 5.0f; a < max_angle; a += (max_angle > 30 ? 10.0f : 5.0f)) levels.push_back(a);

    cv::Mat field = cell(toBgr(s.rgb));
    const double sc = static_cast<double>(field.cols) / W;
    drawIsoLines(field, angle, levels, cv::Scalar(255, 255, 255), " deg");
    const int step = std::max(16, W / 10);
    for (int v = step / 2; v < H; v += step) {
        for (int u = step / 2; u < W; u += step) {
            const float rx = rays[0][v][u].item<float>(), ry = rays[1][v][u].item<float>();
            cv::Point a(static_cast<int>(u * sc), static_cast<int>(v * sc));
            cv::Point b(a.x + static_cast<int>(rx * 70), a.y + static_cast<int>(ry * 70));
            cv::arrowedLine(field, a, b, cv::Scalar(0, 255, 255), 1, cv::LINE_AA, 0, 0.3);
        }
    }
    cv::Point pp(static_cast<int>(cam.cx * sc), static_cast<int>(cam.cy * sc));
    cv::drawMarker(field, pp, cv::Scalar(0, 0, 255), cv::MARKER_CROSS, 16, 2, cv::LINE_AA);

    const float rx_max = torch::abs(rays[0]).max().item<float>();
    const float ry_max = torch::abs(rays[1]).max().item<float>();
    const float rz_min = rays[2].min().item<float>();
    auto withBar = [](const cv::Mat& m, const cv::Mat& bar) { return vcat({m, bar}, 2); };

    cv::Mat p1 = titled(field, "Ray field: principal point (red), sideways ray component (arrows)",
                        "fx " + fmt(cam.fx, 1) + "  fy " + fmt(cam.fy, 1) + "  cx " + fmt(cam.cx, 1) + "  cy " +
                            fmt(cam.cy, 1) + "  FOV " + fmt(cam.hfov_deg, 1) + " x " + fmt(cam.vfov_deg, 1) +
                            " deg");
    cv::Mat p2 = titled(withBar(cell(diverging(rays[0], 0.0f, rx_max)), colourBar(true, -rx_max, rx_max, "")),
                        "Ray component r_x (right is positive)", "network input channel 1 of the ray map");
    cv::Mat p3 = titled(withBar(cell(diverging(rays[1], 0.0f, ry_max)), colourBar(true, -ry_max, ry_max, "")),
                        "Ray component r_y (down is positive)", "network input channel 2 of the ray map");
    cv::Mat p4 = titled(withBar(cell(sequential(rays[2], rz_min, 1.0f)), colourBar(false, rz_min, 1.0f, "")),
                        "Ray component r_z (along the optical axis)", "network input channel 3 of the ray map");
    return vcat({hcat({p1, p2}), hcat({p3, p4})});
}

/**
 * @brief Ray maps at the four decoder scales
 *
 * Shows the off-axis angle of the ray map each perspective correction layer
 * receives. `max_error` returns the largest difference between the pooled ray
 * map and the rays computed directly for the centres of the feature cells.
 */
inline cv::Mat rayScalesFigure(const InputSample& s, double& max_error) {
    const int H = static_cast<int>(s.rgb.size(1)), W = static_cast<int>(s.rgb.size(2));
    auto rays = raysFromIntrinsics(s.K.unsqueeze(0), H, W);
    const float max_angle = offAxisAngle(rays.squeeze(0)).max().item<float>();
    std::vector<cv::Mat> cells;
    max_error = 0.0;
    for (int factor : {1, 2, 4, 8}) {
        auto pooled = downsampleRays(rays, factor).squeeze(0);
        auto direct = raysFromIntrinsics(resizeIntrinsics(s.K, H, W, H / factor, W / factor).unsqueeze(0),
                                         H / factor, W / factor).squeeze(0);
        const double err = torch::abs(pooled - direct).max().item<double>();
        max_error = std::max(max_error, err);
        std::ostringstream e;
        e << std::scientific << std::setprecision(1) << err;
        cells.push_back(titled(cell(sequential(offAxisAngle(pooled), 0.0f, max_angle), cv::INTER_NEAREST, 300),
                               "1/" + std::to_string(factor) + " resolution: " + std::to_string(W / factor) + " x " +
                                   std::to_string(H / factor),
                               "max |pooled - cell centre ray| = " + e.str()));
    }
    cv::Mat row = hcat(cells);
    return titled(vcat({row, colourBar(false, 0.0f, max_angle, "deg off axis", row.cols)}, 2),
                  "Ray maps given to the perspective correction layers (angle to the optical axis)");
}

// ----------------------------------------------------------------------------
// Back-projection: top view with the rays cast from the camera
// ----------------------------------------------------------------------------
/**
 * @brief Top view (x to the right, z forward) of the back-projected scene
 *
 * Every pixel is placed at P = d * r / r_z. Grey points use the ground truth
 * depth, orange points the prediction. For the image row through the principal
 * point I draw the ray of every 16th pixel from the camera to the predicted
 * point; the green dot on the same ray is where the ground truth lies.
 */
inline cv::Mat topViewFigure(const InputSample& s, torch::Tensor pred, float max_depth) {
    const int H = static_cast<int>(s.rgb.size(1)), W = static_cast<int>(s.rgb.size(2));
    const bool has_gt = s.depth.defined();
    auto cam = cameraInfo(s.K, H, W);
    auto Pp = backProject(pred, s.K);
    torch::Tensor Pg, valid;
    if (has_gt) {
        Pg = backProject(s.depth, s.K);
        valid = s.depth.squeeze() > 0;
    }

    float zmax = pred.max().item<float>();
    if (has_gt && valid.any().item<bool>()) {
        zmax = std::max(zmax, s.depth.squeeze().masked_select(valid).max().item<float>());
    }
    zmax = std::clamp(std::ceil(zmax * 1.05f), 2.0f, max_depth);

    const int size = 560, margin = 30;
    cv::Mat img(size + margin, size, CV_8UC3, kWhite);
    const double ppm = static_cast<double>(size - 10) / zmax;  // pixels per metre
    auto at = [&](double x, double z) {
        return cv::Point(size / 2 + static_cast<int>(std::lround(x * ppm)),
                         size - static_cast<int>(std::lround(z * ppm)));
    };
    for (int m = 1; m <= static_cast<int>(zmax); ++m) {
        cv::line(img, at(-zmax, m), at(zmax, m), cv::Scalar(230, 230, 230), 1);
        put(img, std::to_string(m) + " m", 4, at(0, m).y - 3, 0.34, cv::Scalar(120, 120, 120));
    }
    for (int m = -static_cast<int>(zmax); m <= static_cast<int>(zmax); ++m) {
        cv::line(img, at(m, 0), at(m, zmax), cv::Scalar(238, 238, 238), 1);
    }

    auto drawPoints = [&](const torch::Tensor& P, const torch::Tensor* mask, cv::Vec3b colour) {
        auto x = P[0].contiguous(), z = P[2].contiguous();
        const float* xp = x.data_ptr<float>();
        const float* zp = z.data_ptr<float>();
        torch::Tensor mk;
        const bool* mp = nullptr;
        if (mask) {
            mk = mask->contiguous();
            mp = mk.data_ptr<bool>();
        }
        for (int64_t i = 0; i < x.numel(); ++i) {
            if (mp && !mp[i]) continue;
            cv::Point p = at(xp[i], zp[i]);
            if (p.x >= 0 && p.y >= 0 && p.x < img.cols && p.y < size) img.at<cv::Vec3b>(p) = colour;
        }
    };
    if (has_gt) drawPoints(Pg, &valid, cv::Vec3b(150, 150, 150));
    drawPoints(Pp, nullptr, cv::Vec3b(60, 150, 255));

    // Edges of the field of view
    const double xl = (0 - cam.cx) / cam.fx, xr = (W - 1 - cam.cx) / cam.fx;
    cv::line(img, at(0, 0), at(xl * zmax, zmax), kInk, 1, cv::LINE_AA);
    cv::line(img, at(0, 0), at(xr * zmax, zmax), kInk, 1, cv::LINE_AA);

    // Rays of the row through the principal point
    const int v0 = std::clamp(static_cast<int>(std::lround(cam.cy)), 0, H - 1);
    for (int u = 8; u < W; u += 16) {
        cv::Point hit = at(Pp[0][v0][u].item<float>(), Pp[2][v0][u].item<float>());
        cv::line(img, at(0, 0), hit, cv::Scalar(200, 170, 60), 1, cv::LINE_AA);
        if (has_gt && valid[v0][u].item<bool>()) {
            cv::circle(img, at(Pg[0][v0][u].item<float>(), Pg[2][v0][u].item<float>()), 4,
                       cv::Scalar(60, 160, 40), -1, cv::LINE_AA);
        }
        cv::circle(img, hit, 3, cv::Scalar(40, 40, 220), -1, cv::LINE_AA);
    }
    cv::circle(img, at(0, 0), 5, kInk, -1, cv::LINE_AA);

    int lx = 8, ly = size + 20;
    auto legend = [&](cv::Scalar c, const std::string& text) {
        cv::circle(img, {lx + 4, ly - 4}, 4, c, -1, cv::LINE_AA);
        put(img, text, lx + 12, ly, 0.36);
        lx += 22 + 7 * static_cast<int>(text.size());
    };
    legend(cv::Scalar(60, 150, 255), "predicted points");
    if (has_gt) legend(cv::Scalar(150, 150, 150), "ground truth points");
    legend(cv::Scalar(40, 40, 220), "prediction on a ray");
    if (has_gt) legend(cv::Scalar(60, 160, 40), "ground truth on the ray");

    // Mark the row whose rays are drawn
    cv::Mat rgb = cell(toBgr(s.rgb), cv::INTER_LINEAR, 300);
    const int row_y = static_cast<int>(v0 * 300.0 / W);
    cv::line(rgb, {0, row_y}, {rgb.cols - 1, row_y}, cv::Scalar(200, 170, 60), 1, cv::LINE_AA);
    return hcat({titled(img, "Top view of the back-projected scene, camera at the bottom",
                        "P = d r / r_z; lines are the rays of the marked image row"),
                 titled(rgb, "Image row whose rays are drawn")});
}

// ----------------------------------------------------------------------------
// FiLM
// ----------------------------------------------------------------------------
/// One row per layer: a strip with one cell per channel
inline cv::Mat channelStrips(const std::vector<std::pair<std::string, torch::Tensor>>& rows, float centre,
                             float half_range, const std::string& title) {
    const int label = 190, strip = 520, row_h = 20, stats = 230;
    cv::Mat img(static_cast<int>(rows.size()) * (row_h + 4) + 4, label + strip + stats, CV_8UC3, kWhite);
    int y = 4;
    for (auto& [name, values] : rows) {
        cv::Mat s = diverging(values.view({1, -1}), centre, half_range);
        cv::Mat big;
        cv::resize(s, big, cv::Size(strip, row_h), 0, 0, cv::INTER_NEAREST);
        big.copyTo(img(cv::Rect(label, y, strip, row_h)));
        cv::rectangle(img, cv::Rect(label, y, strip, row_h), cv::Scalar(170, 170, 170), 1);
        put(img, name, 4, y + 14, 0.38);
        put(img, std::to_string(values.numel()) + " ch  mean " + fmt(values.mean().item<double>(), 3) + "  [" +
                     fmt(values.min().item<double>(), 2) + ", " + fmt(values.max().item<double>(), 2) + "]",
            label + strip + 6, y + 14, 0.34, cv::Scalar(90, 90, 90));
        y += row_h + 4;
    }
    cv::Mat bar(28, img.cols, CV_8UC3, kWhite);
    colourBar(true, centre - half_range, centre + half_range, "", strip).copyTo(bar(cv::Rect(label, 0, strip, 28)));
    return titled(vcat({img, bar}, 2), title);
}

inline float maxDeviation(const std::vector<std::pair<std::string, torch::Tensor>>& rows, float centre) {
    float m = 0.0f;
    for (auto& r : rows) m = std::max(m, torch::abs(r.second - centre).max().item<float>());
    return std::max(m, 1e-3f);
}

/// gamma and beta of every FiLM layer for the camera of this image
inline cv::Mat filmFigure(const FeatureRecords& rec) {
    std::vector<std::pair<std::string, torch::Tensor>> g, b;
    for (auto& f : rec.film) {
        g.emplace_back(f.name, f.gamma);
        b.emplace_back(f.name, f.beta);
    }
    return vcat({channelStrips(g, 1.0f, maxDeviation(g, 1.0f),
                               "FiLM scale gamma per channel (white = 1, the identity)"),
                 channelStrips(b, 0.0f, maxDeviation(b, 0.0f),
                               "FiLM shift beta per channel (white = 0, the identity)")},
                14);
}

// ----------------------------------------------------------------------------
// Attention
// ----------------------------------------------------------------------------
/// Spatial gate of every CBAM block over the image
inline cv::Mat attentionFigure(const InputSample& s, const FeatureRecords& rec) {
    float dev = 0.05f;
    for (auto& a : rec.attention) dev = std::max(dev, torch::abs(a.spatial - 1.0).max().item<float>());
    cv::Mat base = greyBase(cell(toBgr(s.rgb), cv::INTER_LINEAR, 300));
    std::vector<cv::Mat> rows, row;
    for (auto& a : rec.attention) {
        cv::Mat heat = diverging(a.spatial, 1.0f, dev);
        cv::resize(heat, heat, base.size(), 0, 0, cv::INTER_LINEAR);
        row.push_back(titled(overlay(base, heat, 0.7), a.name,
                             std::to_string(a.spatial.size(1)) + " x " + std::to_string(a.spatial.size(0)) +
                                 "  gate " + fmt(a.spatial.min().item<double>()) + " to " +
                                 fmt(a.spatial.max().item<double>())));
        if (row.size() == 4) {
            rows.push_back(hcat(row));
            row.clear();
        }
    }
    if (!row.empty()) rows.push_back(hcat(row));
    cv::Mat grid = vcat(rows);
    return titled(vcat({grid, colourBar(true, 1.0f - dev, 1.0f + dev, "", std::min(grid.cols, 600))}, 2),
                  "Spatial attention gate of every block (white = 1 leaves the features unchanged, "
                  "red amplifies, blue attenuates)");
}

inline cv::Mat attentionChannelFigure(const FeatureRecords& rec) {
    std::vector<std::pair<std::string, torch::Tensor>> rows;
    for (auto& a : rec.attention) rows.emplace_back(a.name, a.channel);
    return channelStrips(rows, 1.0f, maxDeviation(rows, 1.0f),
                         "Channel attention gate per channel (white = 1, red amplifies, blue attenuates)");
}

// ----------------------------------------------------------------------------
// Perspective correction layers
// ----------------------------------------------------------------------------
struct CorrectionStats {
    std::string name;
    double relative_size = 0;   // mean ||correction|| / mean ||input||
    double ray_share = 0;       // mean ||correction - correction without rays|| / mean ||correction||
};

/**
 * @brief Size of the correction of every perspective correction layer and the
 *        part of it that comes from the rays
 *
 * Row 1: per-cell norm of the correction, relative to the mean norm of the
 *        features the layer receives.
 * Row 2: per-cell norm of the change of the correction when the ray map is
 *        replaced by the optical axis (0, 0, 1) everywhere, same scale. A layer
 *        that ignores the rays gives an empty second row.
 */
inline cv::Mat correctionFigure(const InputSample& s, FeatureRecords& rec, std::vector<CorrectionStats>& stats) {
    const int H = static_cast<int>(s.rgb.size(1)), W = static_cast<int>(s.rgb.size(2));
    torch::NoGradGuard ng;
    cv::Mat base = greyBase(cell(toBgr(s.rgb), cv::INTER_LINEAR, 300));
    std::vector<cv::Mat> top, bottom;
    float scale = 1e-6f;
    std::vector<std::pair<torch::Tensor, torch::Tensor>> maps;
    for (auto& c : rec.correction) {
        auto device = c.input.device();
        auto axis = torch::zeros({1, 3, H, W}, torch::TensorOptions().device(device));
        axis.select(1, 2).fill_(1.0);
        auto without = c.layer->forward(c.input.unsqueeze(0), axis).squeeze(0) - c.input;
        const double in_norm = c.input.norm(2, 0).mean().item<double>();
        auto size = (c.correction.norm(2, 0) / in_norm).cpu();
        auto from_rays = ((c.correction - without).norm(2, 0) / in_norm).cpu();
        CorrectionStats st;
        st.name = c.name;
        st.relative_size = size.mean().item<double>();
        st.ray_share = from_rays.mean().item<double>() / std::max(st.relative_size, 1e-12);
        stats.push_back(st);
        scale = std::max(scale, size.max().item<float>());
        maps.emplace_back(size, from_rays);
    }
    for (size_t i = 0; i < maps.size(); ++i) {
        auto draw = [&](const torch::Tensor& m) {
            cv::Mat heat = sequential(m, 0.0f, scale);
            cv::resize(heat, heat, base.size(), 0, 0, cv::INTER_NEAREST);
            return overlay(base, heat, 0.75);
        };
        top.push_back(titled(draw(maps[i].first), rec.correction[i].name,
                             "correction / features: mean " + fmt(stats[i].relative_size, 3)));
        bottom.push_back(titled(draw(maps[i].second), "change without rays",
                                fmt(100.0 * stats[i].ray_share, 0) + " % of the correction"));
    }
    cv::Mat grid = vcat({hcat(top), hcat(bottom)});
    return titled(vcat({grid, colourBar(false, 0.0f, scale, "x mean feature norm", std::min(grid.cols, 600))}, 2),
                  "Perspective correction layers: size of the correction (top) and the part that depends on "
                  "the rays (bottom)");
}

// ----------------------------------------------------------------------------
// Depth
// ----------------------------------------------------------------------------
/// Upper end of the depth colour scale: the largest depth shown, rounded up to a full metre
inline float displayMax(const std::vector<torch::Tensor>& depths, float max_depth) {
    float top = 0.0f;
    for (auto& d : depths) {
        if (d.defined()) top = std::max(top, d.max().item<float>());
    }
    return std::clamp(std::ceil(top), 1.0f, max_depth);
}

inline cv::Mat depthColour(torch::Tensor depth, float max_depth) {
    return sequential(depth.squeeze(), 0.0f, max_depth, cv::COLORMAP_TURBO);
}

/// Image | ground truth | prediction | absolute error, or image | prediction without ground truth
inline cv::Mat depthFigure(const InputSample& s, torch::Tensor pred, float max_depth) {
    max_depth = displayMax({pred, s.depth}, max_depth);
    std::vector<cv::Mat> cells = {titled(cell(toBgr(s.rgb), cv::INTER_LINEAR, 300), "Image")};
    if (s.depth.defined()) {
        auto hole = (s.depth.squeeze() <= 0).to(torch::kU8).contiguous();
        cv::Mat holem(static_cast<int>(hole.size(0)), static_cast<int>(hole.size(1)), CV_8UC1, hole.data_ptr());
        cv::Mat gt = depthColour(s.depth, max_depth);
        gt.setTo(cv::Scalar(0, 0, 0), holem);
        cv::Mat err = sequential(torch::abs(pred - s.depth).squeeze(), 0.0f, max_depth / 4.0f, cv::COLORMAP_TURBO);
        err.setTo(cv::Scalar(0, 0, 0), holem);
        cells.push_back(titled(cell(gt, cv::INTER_NEAREST, 300), "Ground truth (black = no measurement)"));
        cells.push_back(titled(cell(depthColour(pred, max_depth), cv::INTER_NEAREST, 300), "Prediction"));
        cells.push_back(titled(cell(err, cv::INTER_NEAREST, 300),
                               "Absolute error, 0 to " + fmt(max_depth / 4.0f, 1) + " m"));
    } else {
        cells.push_back(titled(cell(depthColour(pred, max_depth), cv::INTER_NEAREST, 300), "Prediction"));
    }
    cv::Mat row = hcat(cells);
    return vcat({row, colourBar(false, 0.0f, max_depth, "m", std::min(row.cols, 600), cv::COLORMAP_TURBO)}, 2);
}

// ----------------------------------------------------------------------------
// Sensitivity to the camera
// ----------------------------------------------------------------------------
struct SweepResult {
    std::vector<double> scales, mean_depth;
    std::vector<std::vector<double>> film_gamma_dev, film_beta_abs;  // [layer][scale]
    std::vector<std::string> film_names;
};

/**
 * @brief Predictions when only the focal length given to the network changes
 *
 * The image is the same in every column. Row 1 shows the prediction, row 2 its
 * difference to the prediction with the true focal length.
 */
inline cv::Mat focalSweepFigure(DepthModel& model, const InputSample& s, torch::Device device, float max_depth,
                                SweepResult& out) {
    out.scales = {0.5, 0.75, 1.0, 1.25, 1.5, 2.0};
    std::vector<torch::Tensor> preds;
    for (double k : out.scales) {
        auto K = s.K.clone();
        K[0][0] = K[0][0] * k;
        K[1][1] = K[1][1] * k;
        InputSample scaled = s;
        scaled.K = K;
        FeatureRecords rec;
        preds.push_back(forwardRecorded(model, scaled, device, rec));
        out.mean_depth.push_back(preds.back().mean().item<double>());
        if (out.film_names.empty()) {
            for (auto& f : rec.film) out.film_names.push_back(f.name);
            out.film_gamma_dev.resize(rec.film.size());
            out.film_beta_abs.resize(rec.film.size());
        }
        for (size_t i = 0; i < rec.film.size(); ++i) {
            out.film_gamma_dev[i].push_back(torch::abs(rec.film[i].gamma - 1.0).mean().item<double>());
            out.film_beta_abs[i].push_back(torch::abs(rec.film[i].beta).mean().item<double>());
        }
    }
    max_depth = displayMax(preds, max_depth);
    const auto& reference = preds[2];
    float dev = 0.1f;
    for (auto& p : preds) dev = std::max(dev, torch::abs(p - reference).max().item<float>());
    std::vector<cv::Mat> top, bottom;
    for (size_t i = 0; i < preds.size(); ++i) {
        top.push_back(titled(cell(depthColour(preds[i], max_depth), cv::INTER_NEAREST, 240),
                             "focal length x " + fmt(out.scales[i]),
                             "mean depth " + fmt(out.mean_depth[i]) + " m"));
        bottom.push_back(titled(cell(diverging((preds[i] - reference).squeeze(), 0.0f, dev), cv::INTER_NEAREST, 240),
                                "difference to x 1.00"));
    }
    cv::Mat grid = vcat({hcat(top), colourBar(false, 0.0f, max_depth, "m", 600, cv::COLORMAP_TURBO), hcat(bottom),
                         colourBar(true, -dev, dev, "m", 600)}, 4);

    std::vector<Series> series;
    series.push_back({"prediction", out.mean_depth, seriesColour(0)});
    std::vector<double> proportional;
    for (double k : out.scales) proportional.push_back(out.mean_depth[2] * k);
    series.push_back({"proportional to f", proportional, cv::Scalar(120, 120, 120), true});
    if (s.depth.defined()) {
        auto valid = s.depth > 0;
        if (valid.any().item<bool>()) {
            double gt = s.depth.masked_select(valid).mean().item<double>();
            series.push_back({"ground truth mean", std::vector<double>(out.scales.size(), gt), seriesColour(2), true});
        }
    }
    cv::Mat plot = linePlot(out.scales, series, "Mean predicted depth against the focal length given to the network",
                            "focal length factor", "metres");
    return titled(vcat({grid, plot}, 12), "Same image, different focal length given to the network");
}

/// Strength of the FiLM modulation of every layer against the focal length factor
inline cv::Mat filmSweepFigure(const SweepResult& sweep) {
    std::vector<Series> g, b;
    for (size_t i = 0; i < sweep.film_names.size(); ++i) {
        g.push_back({sweep.film_names[i], sweep.film_gamma_dev[i], seriesColour(i)});
        b.push_back({sweep.film_names[i], sweep.film_beta_abs[i], seriesColour(i)});
    }
    return hcat({linePlot(sweep.scales, g, "FiLM scale: mean |gamma - 1| per layer", "focal length factor", ""),
                 linePlot(sweep.scales, b, "FiLM shift: mean |beta| per layer", "focal length factor", "")},
                12);
}

/**
 * @brief Prediction with the true ray map and with every ray replaced by the
 *        optical axis; the intrinsics vector given to FiLM is unchanged.
 * @return figure; `mean_abs_change` is the mean absolute change of the depth in metres
 */
inline cv::Mat rayAblationFigure(DepthModel& model, const InputSample& s, torch::Tensor pred, torch::Device device,
                                 float max_depth, double& mean_abs_change) {
    torch::NoGradGuard ng;
    auto rgb = s.rgb.unsqueeze(0).to(device);
    auto K = s.K.unsqueeze(0).to(device);
    auto axis = torch::zeros_like(raysFromIntrinsics(K, rgb.size(2), rgb.size(3)));
    axis.select(1, 2).fill_(1.0);
    auto without = model.fwd(rgb, axis, intrinsicsVector(K)).squeeze(0).to(torch::kCPU);
    auto diff = (without - pred).squeeze();
    mean_abs_change = torch::abs(diff).mean().item<double>();
    const float dev = std::max(0.1f, torch::abs(diff).max().item<float>());
    max_depth = displayMax({pred, without}, max_depth);
    return titled(
        hcat({titled(vcat({cell(depthColour(pred, max_depth), cv::INTER_NEAREST, 300),
                           colourBar(false, 0.0f, max_depth, "m", 300, cv::COLORMAP_TURBO)}, 2),
                     "Prediction with the ray map"),
              titled(vcat({cell(depthColour(without, max_depth), cv::INTER_NEAREST, 300),
                           colourBar(false, 0.0f, max_depth, "m", 300, cv::COLORMAP_TURBO)}, 2),
                     "Every ray replaced by the optical axis"),
              titled(vcat({cell(diverging(diff, 0.0f, dev), cv::INTER_NEAREST, 300),
                           colourBar(true, -dev, dev, "m", 300)}, 2),
                     "Difference, mean |change| " + fmt(mean_abs_change, 3) + " m")}),
        "What the ray map contributes to the prediction");
}

} // namespace viz
} // namespace camera_aware_depth

#endif // FEATURE_VIZ_H
