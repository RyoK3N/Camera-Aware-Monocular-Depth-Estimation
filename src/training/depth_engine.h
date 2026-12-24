#ifndef DEPTH_ENGINE_H
#define DEPTH_ENGINE_H

/**
 * @file depth_engine.h
 * @brief Training and evaluation engine shared by `train`, `bench` and `evaluate`.
 *
 * One implementation of model construction, batch loading, the optimisation
 * loop, the metrics and the camera diagnostics, so that every executable
 * trains and measures in exactly the same way.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <torch/torch.h>

#include "../data/sunrgbd_loader.h"
#include "../layers/camera_utils.h"
#include "../loss/depth_loss.h"
#include "../models/baseline_unet.h"
#include "../models/geometry_aware_network.h"
#include "../models/intrinsics_unet.h"
#include "tensorboard_logger_v2.h"

namespace camera_aware_depth {

namespace engine_detail {
using Clock = std::chrono::steady_clock;
inline double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}
} // namespace engine_detail

// ----------------------------------------------------------------------------
// Model construction: one forward signature for every architecture
// ----------------------------------------------------------------------------
struct DepthModel {
    std::shared_ptr<torch::nn::Module> mod;
    /// rgb (B,3,H,W), unit rays (B,3,H,W), intrinsics (B,4) in pixels -> depth (B,1,H,W)
    std::function<torch::Tensor(torch::Tensor, torch::Tensor, torch::Tensor)> fwd;
    std::string kind;
    int features = 0;
    bool uses_camera = false;

    int64_t parameterCount() const {
        int64_t n = 0;
        for (auto& p : mod->parameters()) n += p.numel();
        return n;
    }
};

inline const std::vector<std::string>& modelKinds() {
    static const std::vector<std::string> kinds = {"baseline", "intrinsics", "intrinsics_att",
                                                   "geometry", "geometry_nopcl", "geometry_noatt",
                                                   "geometry_rays"};
    return kinds;
}

/**
 * @brief Build a model by name
 *
 * baseline        U-Net, RGB only
 * intrinsics      U-Net with FiLM conditioning on the intrinsics
 * intrinsics_att  intrinsics + CBAM in the decoder
 * geometry        rays at the input + FiLM + perspective correction layers + CBAM
 * geometry_nopcl  geometry without the perspective correction layers
 * geometry_noatt  geometry without CBAM
 * geometry_rays   geometry without perspective correction layers and without CBAM
 */
inline DepthModel buildModel(const std::string& kind, int features, float max_depth) {
    DepthModel m;
    m.kind = kind;
    m.features = features;
    if (kind == "baseline") {
        auto impl = std::make_shared<BaselineUNetImpl>(3, features, max_depth);
        m.mod = impl;
        m.fwd = [impl](torch::Tensor rgb, torch::Tensor, torch::Tensor) { return impl->forward(rgb); };
    } else if (kind == "intrinsics") {
        auto impl = std::make_shared<IntrinsicsConditionedUNetImpl>(3, features, 4, max_depth);
        m.mod = impl;
        m.uses_camera = true;
        m.fwd = [impl](torch::Tensor rgb, torch::Tensor, torch::Tensor k4) { return impl->forward(rgb, k4); };
    } else if (kind == "intrinsics_att") {
        auto impl = std::make_shared<IntrinsicsAttentionUNetImpl>(3, features, 4, max_depth);
        m.mod = impl;
        m.uses_camera = true;
        m.fwd = [impl](torch::Tensor rgb, torch::Tensor, torch::Tensor k4) { return impl->forward(rgb, k4); };
    } else if (kind == "geometry" || kind == "geometry_nopcl" || kind == "geometry_noatt" ||
               kind == "geometry_rays") {
        bool use_pcl = (kind == "geometry" || kind == "geometry_noatt");
        bool use_attention = (kind == "geometry" || kind == "geometry_nopcl");
        auto impl = std::make_shared<GeometryAwareNetworkImpl>(3, features, 4, max_depth, use_pcl,
                                                               use_attention);
        m.mod = impl;
        m.uses_camera = true;
        m.fwd = [impl](torch::Tensor rgb, torch::Tensor rays, torch::Tensor k4) {
            return impl->forward(rgb, rays, k4);
        };
    } else {
        std::string all;
        for (auto& k : modelKinds()) all += (all.empty() ? "" : ", ") + k;
        throw std::runtime_error("Unknown model '" + kind + "'. Available: " + all);
    }
    return m;
}

inline torch::Device selectDevice(const std::string& name, int gpu_id = 0) {
    if (name == "cuda") {
        if (!torch::cuda::is_available()) throw std::runtime_error("CUDA requested but not available");
        return torch::Device(torch::kCUDA, gpu_id);
    }
    if (name == "mps") {
        if (!torch::mps::is_available()) throw std::runtime_error("MPS requested but not available");
        return torch::Device(torch::kMPS);
    }
    if (name == "auto") {
        if (torch::cuda::is_available()) return torch::Device(torch::kCUDA, gpu_id);
        if (torch::mps::is_available()) return torch::Device(torch::kMPS);
        return torch::Device(torch::kCPU);
    }
    if (name == "cpu") return torch::Device(torch::kCPU);
    throw std::runtime_error("Unknown device '" + name + "' (use auto, cpu, cuda or mps)");
}

// ----------------------------------------------------------------------------
// Multi-threaded batch loading on top of SunRGBDLoader
// ----------------------------------------------------------------------------
struct Batch {
    torch::Tensor rgb, depth, K;
    std::vector<std::string> sensors;
};

class LoaderPool {
public:
    /**
     * @param augmentation nullptr disables augmentation; otherwise every worker
     *        gets its own random stream derived from `seed`
     */
    LoaderPool(const std::string& manifest, const std::string& split, int H, int W, int workers,
               const AugmentationConfig* augmentation, int seed,
               const std::vector<std::string>& sensors = {}) {
        for (int i = 0; i < std::max(1, workers); ++i) {
            auto l = std::make_shared<SunRGBDLoader>("", manifest, split);
            if (!sensors.empty()) l->filterBySensorType(sensors);
            l->setTargetDimensions(H, W);
            l->setComputeRays(false);  // rays are computed on the device from K
            if (augmentation) {
                AugmentationConfig aug = *augmentation;
                aug.random_seed = seed + 1000 * i;
                l->enableAugmentation(aug);
            } else {
                l->disableAugmentation();
            }
            loaders_.push_back(l);
        }
        if (loaders_[0]->size() == 0) {
            throw std::runtime_error("No samples for split '" + split + "' in " + manifest);
        }
    }

    size_t size() const { return loaders_[0]->size(); }

    Batch fetch(const std::vector<size_t>& indices) {
        int T = static_cast<int>(loaders_.size());
        std::vector<SunRGBDSample> samples(indices.size());
        std::vector<std::future<void>> jobs;
        for (int t = 0; t < T; ++t) {
            jobs.push_back(std::async(std::launch::async, [&, t]() {
                for (size_t i = t; i < indices.size(); i += T) {
                    samples[i] = loaders_[t]->getSample(indices[i]);
                }
            }));
        }
        for (auto& j : jobs) j.get();

        std::vector<torch::Tensor> rgb, depth, K;
        Batch b;
        for (auto& s : samples) {
            rgb.push_back(s.rgb);
            depth.push_back(s.depth);
            K.push_back(s.intrinsics);
            b.sensors.push_back(s.sensor_type);
        }
        b.rgb = torch::stack(rgb);
        b.depth = torch::stack(depth);
        b.K = torch::stack(K);
        return b;
    }

private:
    std::vector<std::shared_ptr<SunRGBDLoader>> loaders_;
};

/// Background producer with a bounded queue so the device never waits on decoding
class Prefetcher {
public:
    Prefetcher(LoaderPool& pool, std::vector<std::vector<size_t>> batches, size_t capacity = 6)
        : pool_(pool), batches_(std::move(batches)), capacity_(capacity) {
        thread_ = std::thread([this]() {
            try {
                for (auto& idx : batches_) {
                    Batch b = pool_.fetch(idx);
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this]() { return queue_.size() < capacity_ || stop_; });
                    if (stop_) return;
                    queue_.push_back(std::move(b));
                    cv_.notify_all();
                }
            } catch (...) {
                std::unique_lock<std::mutex> lk(mu_);
                error_ = std::current_exception();
            }
            std::unique_lock<std::mutex> lk(mu_);
            done_ = true;
            cv_.notify_all();
        });
    }
    ~Prefetcher() {
        {
            std::unique_lock<std::mutex> lk(mu_);
            stop_ = true;
            cv_.notify_all();
        }
        if (thread_.joinable()) thread_.join();
    }
    bool next(Batch& out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return !queue_.empty() || done_; });
        if (queue_.empty()) {
            if (error_) std::rethrow_exception(error_);
            return false;
        }
        out = std::move(queue_.front());
        queue_.pop_front();
        cv_.notify_all();
        return true;
    }

private:
    LoaderPool& pool_;
    std::vector<std::vector<size_t>> batches_;
    size_t capacity_;
    std::deque<Batch> queue_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool done_ = false, stop_ = false;
    std::exception_ptr error_;
    std::thread thread_;
};

inline std::vector<std::vector<size_t>> makeBatches(const std::vector<size_t>& order, int bs, bool drop_last) {
    std::vector<std::vector<size_t>> out;
    for (size_t i = 0; i < order.size(); i += bs) {
        size_t e = std::min(order.size(), i + bs);
        if (drop_last && e - i < static_cast<size_t>(bs)) break;
        out.emplace_back(order.begin() + i, order.begin() + e);
    }
    return out;
}

// ----------------------------------------------------------------------------
// Metrics: computed per image, then averaged over images
// ----------------------------------------------------------------------------
struct MetricSum {
    double abs_rel = 0, sq_rel = 0, rmse = 0, rmse_log = 0, log10 = 0, d1 = 0, d2 = 0, d3 = 0, silog = 0;
    double abs_rel_ms = 0, d1_ms = 0;  // after per-image median scaling (scale-free quality)
    double scale_err_log = 0;          // |log(median pred / median gt)|: pure scale error
    double mean_pred = 0, mean_gt = 0;
    long n = 0;

    void add(const MetricSum& o) {
        abs_rel += o.abs_rel; sq_rel += o.sq_rel; rmse += o.rmse; rmse_log += o.rmse_log; log10 += o.log10;
        d1 += o.d1; d2 += o.d2; d3 += o.d3; silog += o.silog;
        abs_rel_ms += o.abs_rel_ms; d1_ms += o.d1_ms; scale_err_log += o.scale_err_log;
        mean_pred += o.mean_pred; mean_gt += o.mean_gt; n += o.n;
    }
    /// Averages over images, keyed by metric name
    std::map<std::string, double> means() const {
        double d = static_cast<double>(std::max<long>(n, 1));
        return {{"abs_rel", abs_rel / d}, {"sq_rel", sq_rel / d}, {"rmse", rmse / d},
                {"rmse_log", rmse_log / d}, {"log10", log10 / d}, {"d1", d1 / d}, {"d2", d2 / d},
                {"d3", d3 / d}, {"silog", silog / d}, {"abs_rel_medscaled", abs_rel_ms / d},
                {"d1_medscaled", d1_ms / d}, {"scale_err_log", scale_err_log / d},
                {"mean_pred", mean_pred / d}, {"mean_gt", mean_gt / d}};
    }
    nlohmann::ordered_json json() const {
        nlohmann::ordered_json j;
        j["n"] = n;
        auto m = means();
        for (const char* k : {"abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "d1", "d2", "d3", "silog",
                              "abs_rel_medscaled", "d1_medscaled", "scale_err_log", "mean_pred", "mean_gt"}) {
            j[k] = std::round(m[k] * 1e4) / 1e4;
        }
        return j;
    }
};

/// Metrics of one image; returns false when fewer than 100 pixels are valid
inline bool imageMetrics(torch::Tensor pred, torch::Tensor gt, float min_d, float max_d, MetricSum& out) {
    auto mask = (gt > min_d) & (gt < max_d);
    auto g = gt.masked_select(mask);
    if (g.numel() < 100) return false;
    auto p = torch::clamp(pred.masked_select(mask), min_d, max_d);

    auto compute = [&](torch::Tensor pp, double& abs_rel, double& d1) {
        abs_rel = (torch::abs(pp - g) / g).mean().item<double>();
        auto ratio = torch::max(pp / g, g / pp);
        d1 = (ratio < 1.25).to(torch::kFloat32).mean().item<double>();
        return ratio;
    };
    MetricSum m;
    auto ratio = compute(p, m.abs_rel, m.d1);
    m.d2 = (ratio < 1.25 * 1.25).to(torch::kFloat32).mean().item<double>();
    m.d3 = (ratio < 1.25 * 1.25 * 1.25).to(torch::kFloat32).mean().item<double>();
    m.sq_rel = (torch::pow(p - g, 2) / g).mean().item<double>();
    m.rmse = torch::sqrt(torch::pow(p - g, 2).mean()).item<double>();
    m.log10 = torch::abs(torch::log10(p) - torch::log10(g)).mean().item<double>();
    auto ld = torch::log(p) - torch::log(g);
    double ld_sq = (ld * ld).mean().item<double>(), ld_mean = ld.mean().item<double>();
    m.rmse_log = std::sqrt(ld_sq);
    m.silog = std::sqrt(std::max(0.0, ld_sq - ld_mean * ld_mean)) * 100.0;
    double med_p = p.median().item<double>(), med_g = g.median().item<double>();
    m.scale_err_log = std::abs(std::log(med_p / med_g));
    auto ps = torch::clamp(p * (med_g / med_p), min_d, max_d);
    compute(ps, m.abs_rel_ms, m.d1_ms);
    m.mean_pred = p.mean().item<double>();
    m.mean_gt = g.mean().item<double>();
    m.n = 1;
    out.add(m);
    return true;
}

struct EvalOptions {
    float zoom = 1.0f;      // centre-crop zoom factor (>1 = longer focal length)
    float k_scale = 1.0f;   // multiply the focal length GIVEN to the network (image unchanged)
    int batch = 16;
    size_t max_images = 0;  // 0 = all (otherwise an evenly strided subset)
    std::string dump_dir;   // if set, write a few qualitative panels there
    std::string per_image_csv;  // if set, write the metrics of every image there
    CombinedDepthLoss* loss_fn = nullptr;  // if set, also average the training loss
};

struct EvalResult {
    std::map<std::string, MetricSum> by_group;  // "all" and one entry per sensor
    double loss = -1.0;                         // mean combined loss (when loss_fn is given)

    nlohmann::ordered_json json() const {
        nlohmann::ordered_json j;
        for (auto& [k, v] : by_group) j[k] = v.json();
        return j;
    }
};

/// Centre-crop by `zoom` and resize back: same pixels, focal length multiplied by zoom
inline void applyZoom(Batch& b, float zoom) {
    if (zoom <= 1.0f) return;
    using torch::indexing::Slice;
    int H = b.rgb.size(2), W = b.rgb.size(3);
    int ch = static_cast<int>(std::round(H / zoom)), cw = static_cast<int>(std::round(W / zoom));
    int y0 = (H - ch) / 2, x0 = (W - cw) / 2;
    auto crop = [&](torch::Tensor t) {
        return t.index({Slice(), Slice(), Slice(y0, y0 + ch), Slice(x0, x0 + cw)});
    };
    namespace F = torch::nn::functional;
    b.rgb = F::interpolate(crop(b.rgb), F::InterpolateFuncOptions()
                                            .size(std::vector<int64_t>{H, W})
                                            .mode(torch::kBilinear)
                                            .align_corners(false));
    b.depth = resizeNearestCentre(crop(b.depth), H, W);
    auto K = b.K.clone();
    float sx = static_cast<float>(W) / cw, sy = static_cast<float>(H) / ch;
    K.index_put_({Slice(), 0, 2}, (K.index({Slice(), 0, 2}) - x0 + 0.5f) * sx - 0.5f);
    K.index_put_({Slice(), 1, 2}, (K.index({Slice(), 1, 2}) - y0 + 0.5f) * sy - 0.5f);
    K.index_put_({Slice(), 0, 0}, K.index({Slice(), 0, 0}) * sx);
    K.index_put_({Slice(), 1, 1}, K.index({Slice(), 1, 1}) * sy);
    b.K = K;
}

/**
 * @brief Panel RGB | ground truth | prediction | absolute error as an 8-bit BGR image
 *
 * Ground truth and prediction share one colour scale (0 to max_d metres), the
 * error map uses 0 to max_d / 4 metres. Pixels without ground truth are black.
 */
inline cv::Mat makePanel(torch::Tensor rgb, torch::Tensor gt, torch::Tensor pred, float max_d) {
    auto colour = [](torch::Tensor d, float scale) {
        auto u8 = torch::clamp(d / scale * 255.0, 0, 255).to(torch::kU8).contiguous();
        cv::Mat gray(u8.size(0), u8.size(1), CV_8UC1, u8.data_ptr());
        cv::Mat out;
        cv::applyColorMap(gray, out, cv::COLORMAP_TURBO);
        return out.clone();
    };
    rgb = rgb.cpu();
    gt = gt.cpu();
    pred = pred.cpu();
    auto rgb8 = torch::clamp(rgb.permute({1, 2, 0}) * 255.0, 0, 255).to(torch::kU8).contiguous();
    cv::Mat rgbm(rgb8.size(0), rgb8.size(1), CV_8UC3, rgb8.data_ptr());
    cv::Mat bgr;
    cv::cvtColor(rgbm, bgr, cv::COLOR_RGB2BGR);
    cv::Mat g = colour(gt[0], max_d), p = colour(pred[0], max_d);
    cv::Mat e = colour(torch::abs(pred[0] - gt[0]), max_d / 4.0f);
    auto hole = (gt[0] <= 0.0).to(torch::kU8).contiguous();
    cv::Mat holem(hole.size(0), hole.size(1), CV_8UC1, hole.data_ptr());
    g.setTo(cv::Scalar(0, 0, 0), holem);
    e.setTo(cv::Scalar(0, 0, 0), holem);
    cv::Mat panel;
    cv::hconcat(std::vector<cv::Mat>{bgr, g, p, e}, panel);
    return panel;
}

/// 8-bit BGR image -> float RGB tensor (3, H, W) in [0, 1]
inline torch::Tensor panelToTensor(const cv::Mat& bgr) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    auto t = torch::from_blob(rgb.data, {rgb.rows, rgb.cols, 3}, torch::kU8).clone();
    return t.permute({2, 0, 1}).to(torch::kFloat32) / 255.0f;
}

inline EvalResult evaluateModel(DepthModel& model, LoaderPool& pool, torch::Device device,
                                float min_d, float max_d, const EvalOptions& opt) {
    namespace fs = std::filesystem;
    model.mod->eval();
    torch::NoGradGuard ng;
    std::vector<size_t> order;
    size_t N = pool.size();
    size_t stride = (opt.max_images > 0 && N > opt.max_images) ? N / opt.max_images : 1;
    for (size_t i = 0; i < N; i += stride) order.push_back(i);
    if (opt.max_images > 0 && order.size() > opt.max_images) order.resize(opt.max_images);

    EvalResult res;
    double loss_sum = 0;
    long loss_images = 0;
    Prefetcher pf(pool, makeBatches(order, opt.batch, false));
    Batch b;
    int dumped = 0, batch_i = 0;
    size_t image_i = 0;
    std::ofstream per_image;
    if (!opt.per_image_csv.empty()) {
        per_image.open(opt.per_image_csv);
        per_image << "index,sensor,abs_rel,sq_rel,rmse,rmse_log,log10,d1,d2,d3,silog,"
                     "abs_rel_medscaled,d1_medscaled,scale_err_log,mean_pred,mean_gt\n";
    }
    while (pf.next(b)) {
        applyZoom(b, opt.zoom);
        auto rgb = b.rgb.to(device);
        auto K = b.K.to(device);
        auto Kin = K.clone();
        if (opt.k_scale != 1.0f) {
            using torch::indexing::Slice;
            Kin.index_put_({Slice(), 0, 0}, Kin.index({Slice(), 0, 0}) * opt.k_scale);
            Kin.index_put_({Slice(), 1, 1}, Kin.index({Slice(), 1, 1}) * opt.k_scale);
        }
        auto pred_dev = model.fwd(rgb, raysFromIntrinsics(Kin, rgb.size(2), rgb.size(3)), intrinsicsVector(Kin));
        if (opt.loss_fn) {
            auto gt = b.depth.to(device);
            auto mask = (gt > min_d) & (gt < max_d);
            float lv = opt.loss_fn->forwardWithIntrinsics(pred_dev, gt, rgb, K, mask).item<float>();
            if (std::isfinite(lv)) {
                loss_sum += static_cast<double>(lv) * rgb.size(0);
                loss_images += rgb.size(0);
            }
        }
        auto pred = pred_dev.to(torch::kCPU);
        for (int i = 0; i < pred.size(0); ++i) {
            MetricSum one;
            const size_t index = order[image_i++];
            if (!imageMetrics(pred[i], b.depth[i], min_d, max_d, one)) continue;
            res.by_group["all"].add(one);
            res.by_group[b.sensors[i]].add(one);
            if (per_image.is_open()) {
                per_image << index << ',' << b.sensors[i] << ',' << one.abs_rel << ',' << one.sq_rel << ','
                          << one.rmse << ',' << one.rmse_log << ',' << one.log10 << ',' << one.d1 << ','
                          << one.d2 << ',' << one.d3 << ',' << one.silog << ',' << one.abs_rel_ms << ','
                          << one.d1_ms << ',' << one.scale_err_log << ',' << one.mean_pred << ','
                          << one.mean_gt << '\n';
            }
        }
        if (!opt.dump_dir.empty() && dumped < 12 && batch_i % 5 == 0) {
            fs::create_directories(opt.dump_dir);
            cv::imwrite(opt.dump_dir + "/panel_" + std::to_string(dumped) + ".png",
                        makePanel(b.rgb[0], b.depth[0], pred[0], max_d));
            ++dumped;
        }
        ++batch_i;
    }
    if (loss_images > 0) res.loss = loss_sum / loss_images;
    return res;
}

/**
 * @brief Camera diagnostics on (a subset of) one evaluation set
 *
 * zoom_z          centre crop by z and resize back, intrinsics updated: the
 *                 focal length grows by z while the scene is unchanged
 * kscale_s        image unchanged, focal length given to the network multiplied by s
 * zoom_1.5_wrongK zoomed image, but the network receives the original focal length
 * batch1          batch size 1 instead of 16: must reproduce zoom_1 exactly
 */
inline nlohmann::ordered_json runDiagnostics(DepthModel& model, LoaderPool& pool, torch::Device device,
                                             float min_d, float max_d, size_t max_images = 1000) {
    nlohmann::ordered_json out;
    auto run = [&](const std::string& label, EvalOptions eo) {
        eo.max_images = max_images;
        auto r = evaluateModel(model, pool, device, min_d, max_d, eo).by_group["all"];
        out[label] = r.json();
        std::cout << "[diag " << label << "] " << out[label].dump() << std::endl;
    };
    for (float z : {1.0f, 1.25f, 1.5f, 2.0f}) {
        EvalOptions eo;
        eo.zoom = z;
        std::ostringstream l;
        l << "zoom_" << z;
        run(l.str(), eo);
    }
    for (float ks : {0.5f, 0.75f, 1.5f, 2.0f}) {
        EvalOptions eo;
        eo.k_scale = ks;
        std::ostringstream l;
        l << "kscale_" << ks;
        run(l.str(), eo);
    }
    {
        EvalOptions eo;
        eo.zoom = 1.5f;
        eo.k_scale = 1.0f / 1.5f;
        run("zoom_1.5_wrongK", eo);
    }
    {
        EvalOptions eo;
        eo.batch = 1;
        run("batch1", eo);
    }
    return out;
}

// ----------------------------------------------------------------------------
// Training
// ----------------------------------------------------------------------------
struct TrainOptions {
    // Optimisation
    std::string optimizer = "adamw";  // adamw | adam | sgd
    double lr = 2e-4;
    double weight_decay = 1e-5;
    double beta1 = 0.9, beta2 = 0.999, adam_eps = 1e-8;
    double sgd_momentum = 0.9;
    std::string lr_scheduler = "step";  // step | cosine | none
    int lr_step_size = 10;
    double lr_gamma = 0.5;
    double lr_min = 1e-6;
    int warmup_epochs = 2;
    bool grad_clip = true;
    double grad_clip_value = 1.0;

    // Schedule
    int epochs = 30;
    int batch = 16;
    long max_steps = 0;        // 0 = no limit
    size_t max_batches_per_epoch = 0;  // 0 = whole training set (debug runs use a small number)
    double max_minutes = 1e9;  // wall-time limit
    int seed = 42;

    // Loss
    float si_weight = 1.0f, grad_weight = 0.1f, smooth_weight = 0.001f, point_weight = 0.01f;
    float min_depth = 0.1f, max_depth = 10.0f;

    // Validation and early stopping
    int val_interval = 1;         // epochs
    size_t val_max_images = 0;    // 0 = whole validation split
    std::string monitor = "abs_rel";
    bool monitor_lower_is_better = true;
    bool early_stopping = false;
    int patience = 10;            // epochs without improvement
    double min_delta = 1e-4;

    // Output
    std::string checkpoint_dir;   // best.pt, last.pt (+ optimiser and state), epoch_N.pt
    int save_interval = 0;        // epochs between epoch_N.pt files, 0 = none
    int keep_last_n = 3;          // number of epoch_N.pt files kept
    std::string csv_path;         // per-epoch metrics
    std::string resume;           // checkpoint to continue from

    // Logging
    int log_interval = 10;        // steps between batch-level scalars
    int viz_interval = 1;         // epochs between image panels (0 = none)
    int num_viz_samples = 4;
    int histogram_interval = 0;   // epochs between histograms (0 = none)
};

struct TrainResult {
    long steps = 0;
    long skipped_batches = 0;
    int epochs_run = 0;
    double minutes = 0;
    double img_per_s = 0;
    double best_metric = std::numeric_limits<double>::quiet_NaN();
    int best_epoch = 0;
    bool stopped_early = false;
};

/// Learning rate for a 1-based epoch and a 0-based global step
inline double learningRate(const TrainOptions& o, int epoch, long step, size_t steps_per_epoch) {
    const double pi = 3.14159265358979323846;
    double lr = o.lr;
    if (o.lr_scheduler == "step") {
        lr = o.lr * std::pow(o.lr_gamma, (epoch - 1) / std::max(1, o.lr_step_size));
    } else if (o.lr_scheduler == "cosine") {
        double t = static_cast<double>(epoch - 1) / std::max(1, o.epochs);
        lr = o.lr_min + 0.5 * (o.lr - o.lr_min) * (1.0 + std::cos(pi * t));
    } else if (o.lr_scheduler != "none") {
        throw std::runtime_error("Unknown lr_scheduler '" + o.lr_scheduler + "' (use step, cosine or none)");
    }
    if (o.warmup_epochs > 0) {
        double warm_steps = static_cast<double>(o.warmup_epochs) * steps_per_epoch;
        lr *= std::min(1.0, (step + 1.0) / warm_steps);
    }
    return lr;
}

inline std::unique_ptr<torch::optim::Optimizer> makeOptimizer(const TrainOptions& o,
                                                             std::vector<torch::Tensor> params) {
    if (o.optimizer == "adamw") {
        return std::make_unique<torch::optim::AdamW>(
            params, torch::optim::AdamWOptions(o.lr).weight_decay(o.weight_decay)
                        .betas({o.beta1, o.beta2}).eps(o.adam_eps));
    }
    if (o.optimizer == "adam") {
        return std::make_unique<torch::optim::Adam>(
            params, torch::optim::AdamOptions(o.lr).weight_decay(o.weight_decay)
                        .betas({o.beta1, o.beta2}).eps(o.adam_eps));
    }
    if (o.optimizer == "sgd") {
        return std::make_unique<torch::optim::SGD>(
            params, torch::optim::SGDOptions(o.lr).momentum(o.sgd_momentum).weight_decay(o.weight_decay));
    }
    throw std::runtime_error("Unknown optimizer '" + o.optimizer + "' (use adamw, adam or sgd)");
}

/**
 * @brief Train `model` on `train_pool`, validating on `val_pool` (may be null)
 *
 * Every epoch visits the training set once in a new random order. The
 * learning rate follows warmup + the chosen schedule, gradients are clipped by
 * global norm, and the best checkpoint according to the monitored validation
 * metric is kept. `tb` may be null.
 */
inline TrainResult trainModel(DepthModel& model, LoaderPool& train_pool, LoaderPool* val_pool,
                              torch::Device device, const TrainOptions& o,
                              TensorBoardLoggerV2* tb = nullptr) {
    namespace fs = std::filesystem;
    using engine_detail::Clock;
    using engine_detail::secondsSince;

    TrainResult result;
    CombinedDepthLoss loss_fn(o.si_weight, o.grad_weight, o.smooth_weight, o.point_weight);
    auto opt = makeOptimizer(o, model.mod->parameters());

    int start_epoch = 1;
    long step = 0;
    double best = std::numeric_limits<double>::quiet_NaN();
    int best_epoch = 0;

    auto stateFile = [](const std::string& ckpt) { return fs::path(ckpt).replace_extension("").string() + "_state.json"; };
    auto optimFile = [](const std::string& ckpt) { return fs::path(ckpt).replace_extension("").string() + "_optim.pt"; };

    if (!o.resume.empty()) {
        torch::load(model.mod, o.resume);
        model.mod->to(device);
        std::cout << "Resumed weights from " << o.resume << std::endl;
        if (fs::exists(stateFile(o.resume)) && fs::exists(optimFile(o.resume))) {
            nlohmann::json st;
            std::ifstream(stateFile(o.resume)) >> st;
            torch::load(*opt, optimFile(o.resume));
            start_epoch = st.value("epoch", 0) + 1;
            step = st.value("step", 0L);
            if (st.contains("best_metric") && !st["best_metric"].is_null()) best = st["best_metric"].get<double>();
            best_epoch = st.value("best_epoch", 0);
            std::cout << "Resumed optimiser state; continuing at epoch " << start_epoch << std::endl;
        } else {
            std::cout << "No optimiser state next to the checkpoint; starting a new schedule" << std::endl;
        }
    }

    if (!o.checkpoint_dir.empty()) fs::create_directories(o.checkpoint_dir);
    std::ofstream csv;
    if (!o.csv_path.empty()) {
        if (fs::path(o.csv_path).has_parent_path()) fs::create_directories(fs::path(o.csv_path).parent_path());
        bool append = start_epoch > 1 && fs::exists(o.csv_path);
        csv.open(o.csv_path, append ? std::ios::app : std::ios::out);
        if (!append) {
            csv << "epoch,step,lr,train_loss,si_loss,grad_loss,smooth_loss,point_loss,grad_norm,"
                   "val_loss,val_abs_rel,val_rmse,val_d1,val_d2,val_d3,img_per_s,minutes\n";
        }
    }

    auto better = [&](double v) {
        if (std::isnan(best)) return true;
        return o.monitor_lower_is_better ? v < best - o.min_delta : v > best + o.min_delta;
    };

    std::mt19937 rng(o.seed + 7919 * (start_epoch - 1));
    auto t0 = Clock::now();
    bool stop = false;
    std::deque<std::string> periodic;

    for (int epoch = start_epoch; epoch <= o.epochs && !stop; ++epoch) {
        model.mod->train();
        std::vector<size_t> order(train_pool.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        auto batches = makeBatches(order, o.batch, /*drop_last=*/true);
        if (o.max_batches_per_epoch > 0 && batches.size() > o.max_batches_per_epoch) {
            batches.resize(o.max_batches_per_epoch);
        }
        const size_t nb = batches.size();
        if (nb == 0) throw std::runtime_error("Training set is smaller than one batch");
        Prefetcher pf(train_pool, std::move(batches));

        double sum_loss = 0, sum_gnorm = 0, lr = o.lr;
        auto sum_terms = torch::zeros({4}, torch::TensorOptions().device(device));
        long count = 0;
        size_t bi = 0;
        auto te = Clock::now();
        Batch b;
        while (pf.next(b)) {
            lr = learningRate(o, epoch, step, nb);
            for (auto& g : opt->param_groups()) g.options().set_lr(lr);

            auto rgb = b.rgb.to(device);
            auto gt = b.depth.to(device);
            auto K = b.K.to(device);
            auto mask = (gt > o.min_depth) & (gt < o.max_depth);

            opt->zero_grad();
            auto pred = model.fwd(rgb, raysFromIntrinsics(K, rgb.size(2), rgb.size(3)), intrinsicsVector(K));
            auto terms = loss_fn.forwardTerms(pred, gt, rgb, K, mask);
            float lv = terms.total.item<float>();
            ++bi;
            if (!std::isfinite(lv)) {
                ++result.skipped_batches;
                continue;
            }
            terms.total.backward();
            // Global gradient norm before clipping (clip_grad_norm_ returns it)
            double gnorm = 0;
            if (o.grad_clip) {
                gnorm = torch::nn::utils::clip_grad_norm_(model.mod->parameters(), o.grad_clip_value);
            } else {
                for (auto& p : model.mod->parameters()) {
                    if (p.grad().defined()) gnorm += std::pow(p.grad().norm().item<double>(), 2);
                }
                gnorm = std::sqrt(gnorm);
            }
            if (!std::isfinite(gnorm)) {
                ++result.skipped_batches;
                continue;
            }
            opt->step();

            sum_loss += lv;
            sum_gnorm += gnorm;
            sum_terms += torch::stack({terms.si, terms.grad, terms.smooth, terms.point}).detach();
            ++count;
            ++step;

            if (tb && o.log_interval > 0 && step % o.log_interval == 0) {
                tb->addScalar("batch_loss/train", lv, static_cast<int>(step));
                tb->addScalar("training/gradient_norm", static_cast<float>(gnorm), static_cast<int>(step));
            }
            if (bi % 50 == 0) {
                std::cout << "\r  epoch " << epoch << " [" << bi << "/" << nb << "] loss " << std::fixed
                          << std::setprecision(4) << lv << " lr " << std::scientific << std::setprecision(2)
                          << lr << std::flush;
            }
            if (o.max_steps > 0 && step >= o.max_steps) { stop = true; break; }
            if (secondsSince(t0) / 60.0 > o.max_minutes) { stop = true; break; }
        }
        double epoch_seconds = secondsSince(te);
        double c = static_cast<double>(std::max<long>(count, 1));
        result.img_per_s = count * o.batch / std::max(1e-9, epoch_seconds);
        result.minutes = secondsSince(t0) / 60.0;
        result.epochs_run = epoch;
        auto terms_cpu = (sum_terms / c).to(torch::kCPU);
        double train_loss = sum_loss / c;

        if (tb) {
            tb->addScalar("loss/train", static_cast<float>(train_loss), epoch);
            tb->addScalar("training/learning_rate", static_cast<float>(lr), epoch);
            tb->addScalar("training/epoch_time_seconds", static_cast<float>(epoch_seconds), epoch);
            tb->addScalar("training/images_per_second", static_cast<float>(result.img_per_s), epoch);
            tb->addScalar("loss_components/si_loss", terms_cpu[0].item<float>(), epoch);
            tb->addScalar("loss_components/grad_loss", terms_cpu[1].item<float>(), epoch);
            tb->addScalar("loss_components/smooth_loss", terms_cpu[2].item<float>(), epoch);
            tb->addScalar("loss_components/point_loss", terms_cpu[3].item<float>(), epoch);
            if (o.histogram_interval > 0 && epoch % o.histogram_interval == 0) {
                for (const auto& np : model.mod->named_parameters()) {
                    std::string name = np.key();
                    std::replace(name.begin(), name.end(), '.', '/');
                    tb->addHistogram("weights/" + name, np.value(), epoch);
                    if (np.value().grad().defined()) {
                        tb->addHistogram("gradients/" + name, np.value().grad(), epoch);
                    }
                }
            }
        }

        // ---- validation ----
        std::map<std::string, double> vm;
        double val_loss = -1;
        bool validated = false;
        bool last_epoch = (epoch == o.epochs) || stop;
        if (val_pool && (epoch % std::max(1, o.val_interval) == 0 || last_epoch)) {
            EvalOptions eo;
            eo.batch = o.batch;
            eo.max_images = o.val_max_images;
            eo.loss_fn = &loss_fn;
            auto r = evaluateModel(model, *val_pool, device, o.min_depth, o.max_depth, eo);
            vm = r.by_group["all"].means();
            val_loss = r.loss;
            validated = true;
            if (tb) {
                tb->addScalar("loss/val", static_cast<float>(val_loss), epoch);
                for (const char* k : {"abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "d1", "d2", "d3",
                                      "silog", "scale_err_log"}) {
                    tb->addScalar(std::string("metrics/") + k, static_cast<float>(vm[k]), epoch);
                }
                for (auto& [group, sum] : r.by_group) {
                    if (group == "all") continue;
                    auto gm = sum.means();
                    tb->addScalar("metrics_by_sensor/abs_rel_" + group, static_cast<float>(gm["abs_rel"]), epoch);
                    tb->addScalar("metrics_by_sensor/d1_" + group, static_cast<float>(gm["d1"]), epoch);
                }
            }
            if (!vm.count(o.monitor)) throw std::runtime_error("Unknown monitored metric '" + o.monitor + "'");
            double v = vm[o.monitor];
            if (better(v)) {
                best = v;
                best_epoch = epoch;
                if (!o.checkpoint_dir.empty()) torch::save(model.mod, o.checkpoint_dir + "/best.pt");
            } else if (o.early_stopping && epoch - best_epoch >= o.patience) {
                std::cout << "\nEarly stopping: no improvement of " << o.monitor << " for "
                          << epoch - best_epoch << " epochs" << std::endl;
                result.stopped_early = true;
                stop = true;
            }
        }

        // ---- image panels ----
        if (tb && val_pool && o.viz_interval > 0 && o.num_viz_samples > 0 &&
            (epoch % o.viz_interval == 0 || last_epoch)) {
            model.mod->eval();
            torch::NoGradGuard ng;
            std::vector<size_t> idx;
            size_t stride = std::max<size_t>(1, val_pool->size() / o.num_viz_samples);
            for (int i = 0; i < o.num_viz_samples && i * stride < val_pool->size(); ++i) idx.push_back(i * stride);
            auto vb = val_pool->fetch(idx);
            auto K = vb.K.to(device);
            auto pred = model.fwd(vb.rgb.to(device), raysFromIntrinsics(K, vb.rgb.size(2), vb.rgb.size(3)),
                                  intrinsicsVector(K)).to(torch::kCPU);
            for (size_t i = 0; i < idx.size(); ++i) {
                tb->addImage("predictions/sample_" + std::to_string(i),
                             panelToTensor(makePanel(vb.rgb[i], vb.depth[i], pred[i], o.max_depth)), epoch);
            }
        }

        // ---- checkpoints ----
        if (!o.checkpoint_dir.empty()) {
            std::string last = o.checkpoint_dir + "/last.pt";
            torch::save(model.mod, last);
            torch::save(*opt, optimFile(last));
            nlohmann::json st = {{"epoch", epoch}, {"step", step}, {"best_epoch", best_epoch}};
            if (std::isnan(best)) st["best_metric"] = nullptr; else st["best_metric"] = best;
            std::ofstream(stateFile(last)) << st.dump(2) << std::endl;
            if (o.save_interval > 0 && epoch % o.save_interval == 0) {
                std::string p = o.checkpoint_dir + "/epoch_" + std::to_string(epoch) + ".pt";
                torch::save(model.mod, p);
                periodic.push_back(p);
                while (o.keep_last_n > 0 && static_cast<int>(periodic.size()) > o.keep_last_n) {
                    fs::remove(periodic.front());
                    periodic.pop_front();
                }
            }
        }

        auto val = [&](const char* k) { return validated ? vm[k] : -1.0; };
        if (csv.is_open()) {
            csv << epoch << "," << step << "," << lr << "," << train_loss << "," << terms_cpu[0].item<float>()
                << "," << terms_cpu[1].item<float>() << "," << terms_cpu[2].item<float>() << ","
                << terms_cpu[3].item<float>() << "," << sum_gnorm / c << "," << val_loss << ","
                << val("abs_rel") << "," << val("rmse") << "," << val("d1") << "," << val("d2") << ","
                << val("d3") << "," << result.img_per_s << "," << result.minutes << std::endl;
        }
        std::cout << "\rEpoch " << epoch << "/" << o.epochs << std::fixed << std::setprecision(4) << " loss "
                  << train_loss;
        if (validated) {
            std::cout << " | val loss " << val_loss << " abs_rel " << vm["abs_rel"] << " d1 " << vm["d1"]
                      << " rmse " << vm["rmse"];
        }
        std::cout << " | " << std::setprecision(1) << result.img_per_s << " img/s | " << result.minutes
                  << " min" << std::string(12, ' ') << std::endl;
    }

    result.steps = step;
    result.best_metric = best;
    result.best_epoch = best_epoch;
    return result;
}

} // namespace camera_aware_depth

#endif // DEPTH_ENGINE_H
