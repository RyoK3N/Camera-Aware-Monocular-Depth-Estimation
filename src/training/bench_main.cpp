/**
 * @file bench_main.cpp
 * @brief Benchmark trainer/evaluator for all model families (validation harness).
 *
 * Unlike train_main.cpp (which always builds BaselineUNet and runs on CPU), this
 * driver can train and evaluate every architecture in src/models on CPU/CUDA/MPS,
 * with shuffled, multi-threaded loading, a proper validity mask and an official
 * train/test split. It also runs the camera-awareness diagnostics:
 *   - per-sensor metrics
 *   - synthetic zoom (centre crop + resize => longer effective focal length)
 *   - intrinsics perturbation (does the network react to K at all?)
 *   - batch-size-1 evaluation (exposes batch-dependent code paths)
 *
 * Usage:
 *   ./bench --model intrinsics --epochs 30 --out results/intrinsics \
 *           --train_manifest data/manifests/sunrgbd_split.json \
 *           --eval "sun=data/manifests/sunrgbd_split.json:test,scannet=data/manifests/scannet.json:test"
 */

#include <algorithm>
#include <chrono>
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

#include <cxxopts.hpp>
#include <opencv2/opencv.hpp>
#include <torch/torch.h>

#include "../data/sunrgbd_loader.h"
#include "../loss/depth_loss.h"
#include "../models/baseline_unet.h"
#include "../models/geometry_aware_network.h"
#include "../models/intrinsics_unet.h"

using namespace camera_aware_depth;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ----------------------------------------------------------------------------
// Model wrapper: one forward signature for every architecture
// ----------------------------------------------------------------------------
struct Model {
    std::shared_ptr<torch::nn::Module> mod;
    std::function<torch::Tensor(torch::Tensor, torch::Tensor, torch::Tensor)> fwd;  // rgb, rays, k4
    bool uses_camera = false;
};

static Model buildModel(const std::string& kind, int features, float max_depth) {
    Model m;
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
    } else if (kind == "geometry" || kind == "geometry_nopcl") {
        auto impl = std::make_shared<GeometryAwareNetworkImpl>(3, features, 4, max_depth,
                                                               kind == "geometry", true);
        m.mod = impl;
        m.uses_camera = true;
        m.fwd = [impl](torch::Tensor rgb, torch::Tensor rays, torch::Tensor k4) {
            return impl->forward(rgb, rays, k4);
        };
    } else if (kind == "geometry_light") {
        auto impl = std::make_shared<LightweightGeometryNetworkImpl>(3, features, 4, max_depth);
        m.mod = impl;
        m.uses_camera = true;
        m.fwd = [impl](torch::Tensor rgb, torch::Tensor rays, torch::Tensor k4) {
            return impl->forward(rgb, rays, k4);
        };
    } else {
        throw std::runtime_error("Unknown model: " + kind);
    }
    return m;
}

// ----------------------------------------------------------------------------
// Geometry helpers
// ----------------------------------------------------------------------------
/// (B,3,3) -> (B,4) [fx, fy, cx, cy]
static torch::Tensor k4FromK(torch::Tensor K) {
    using torch::indexing::Slice;
    return torch::stack({K.index({Slice(), 0, 0}), K.index({Slice(), 1, 1}),
                         K.index({Slice(), 0, 2}), K.index({Slice(), 1, 2})}, 1);
}

/// Unit ray directions (B,3,H,W) from K, same convention as RayDirectionComputer
static torch::Tensor raysFromK(torch::Tensor K, int H, int W) {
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
    auto z = torch::ones_like(x);
    auto n = torch::sqrt(x * x + y * y + 1.0);
    return torch::stack({x / n, y / n, z / n}, 1);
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
    LoaderPool(const std::string& manifest, const std::string& split, int H, int W, int workers,
               bool augment, bool sun_depth_decoding, int seed) {
        for (int i = 0; i < workers; ++i) {
            auto l = std::make_shared<SunRGBDLoader>("", manifest, split);
            l->setTargetDimensions(H, W);
            l->setSunDepthDecoding(sun_depth_decoding);
            if (augment) {
                AugmentationConfig aug;
                aug.random_seed = seed + 1000 * i;  // independent streams per worker
                l->enableAugmentation(aug);
            } else {
                l->disableAugmentation();
            }
            loaders_.push_back(l);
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

/// Background producer with a bounded queue so the GPU never waits on decoding
class Prefetcher {
public:
    Prefetcher(LoaderPool& pool, std::vector<std::vector<size_t>> batches, size_t capacity = 6)
        : pool_(pool), batches_(std::move(batches)), capacity_(capacity) {
        thread_ = std::thread([this]() {
            for (auto& idx : batches_) {
                Batch b = pool_.fetch(idx);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return queue_.size() < capacity_ || stop_; });
                if (stop_) return;
                queue_.push_back(std::move(b));
                cv_.notify_all();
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
        if (queue_.empty()) return false;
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
    std::thread thread_;
};

static std::vector<std::vector<size_t>> makeBatches(const std::vector<size_t>& order, int bs, bool drop_last) {
    std::vector<std::vector<size_t>> out;
    for (size_t i = 0; i < order.size(); i += bs) {
        size_t e = std::min(order.size(), i + bs);
        if (drop_last && e - i < static_cast<size_t>(bs)) break;
        out.emplace_back(order.begin() + i, order.begin() + e);
    }
    return out;
}

// ----------------------------------------------------------------------------
// Metrics (per-image, then averaged over images - the standard protocol)
// ----------------------------------------------------------------------------
struct MetricSum {
    double abs_rel = 0, rmse = 0, log10 = 0, d1 = 0, d2 = 0, d3 = 0, silog = 0;
    double abs_rel_ms = 0, d1_ms = 0;  // after per-image median scaling (scale-free quality)
    double scale_ratio_log = 0;        // mean |log(median pred / median gt)| : pure scale error
    double mean_pred = 0, mean_gt = 0;
    long n = 0;

    void add(const MetricSum& o) {
        abs_rel += o.abs_rel; rmse += o.rmse; log10 += o.log10; d1 += o.d1; d2 += o.d2; d3 += o.d3;
        silog += o.silog; abs_rel_ms += o.abs_rel_ms; d1_ms += o.d1_ms;
        scale_ratio_log += o.scale_ratio_log; mean_pred += o.mean_pred; mean_gt += o.mean_gt; n += o.n;
    }
    std::string json() const {
        std::ostringstream ss;
        double d = std::max<long>(n, 1);
        ss << std::fixed << std::setprecision(4) << "{\"n\": " << n << ", \"abs_rel\": " << abs_rel / d
           << ", \"rmse\": " << rmse / d << ", \"log10\": " << log10 / d << ", \"d1\": " << d1 / d
           << ", \"d2\": " << d2 / d << ", \"d3\": " << d3 / d << ", \"silog\": " << silog / d
           << ", \"abs_rel_medscaled\": " << abs_rel_ms / d << ", \"d1_medscaled\": " << d1_ms / d
           << ", \"scale_err_log\": " << scale_ratio_log / d << ", \"mean_pred\": " << mean_pred / d
           << ", \"mean_gt\": " << mean_gt / d << "}";
        return ss.str();
    }
};

static bool imageMetrics(torch::Tensor pred, torch::Tensor gt, float min_d, float max_d, MetricSum& out) {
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
    m.rmse = torch::sqrt(torch::pow(p - g, 2).mean()).item<double>();
    m.log10 = torch::abs(torch::log10(p) - torch::log10(g)).mean().item<double>();
    auto ld = torch::log(p) - torch::log(g);
    m.silog = std::sqrt(std::max(0.0, (ld * ld).mean().item<double>() -
                                          std::pow(ld.mean().item<double>(), 2))) * 100.0;
    double med_p = p.median().item<double>(), med_g = g.median().item<double>();
    m.scale_ratio_log = std::abs(std::log(med_p / med_g));
    auto ps = torch::clamp(p * (med_g / med_p), min_d, max_d);
    compute(ps, m.abs_rel_ms, m.d1_ms);
    m.mean_pred = p.mean().item<double>();
    m.mean_gt = g.mean().item<double>();
    m.n = 1;
    out.add(m);
    return true;
}

struct EvalOptions {
    float zoom = 1.0f;     // centre-crop zoom factor (>1 = longer focal length)
    float k_scale = 1.0f;  // multiply the focal length GIVEN to the network (image unchanged)
    int batch = 16;
    size_t max_images = 0;  // 0 = all (otherwise evenly strided subset)
    std::string dump_dir;   // if set, write a few qualitative panels
};

/// Centre-crop by `zoom` and resize back: same pixels, focal length multiplied by zoom
static void applyZoom(Batch& b, float zoom) {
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
    b.depth = F::interpolate(crop(b.depth),
                             F::InterpolateFuncOptions().size(std::vector<int64_t>{H, W}).mode(torch::kNearest));
    auto K = b.K.clone();
    float sx = static_cast<float>(W) / cw, sy = static_cast<float>(H) / ch;
    K.index_put_({Slice(), 0, 2}, (K.index({Slice(), 0, 2}) - x0) * sx);
    K.index_put_({Slice(), 1, 2}, (K.index({Slice(), 1, 2}) - y0) * sy);
    K.index_put_({Slice(), 0, 0}, K.index({Slice(), 0, 0}) * sx);
    K.index_put_({Slice(), 1, 1}, K.index({Slice(), 1, 1}) * sy);
    b.K = K;
}

static void dumpPanel(const std::string& path, torch::Tensor rgb, torch::Tensor gt, torch::Tensor pred,
                      float max_d) {
    auto toMat = [&](torch::Tensor d) {
        auto u8 = torch::clamp(d / max_d * 255.0, 0, 255).to(torch::kU8).contiguous();
        cv::Mat gray(u8.size(0), u8.size(1), CV_8UC1, u8.data_ptr());
        cv::Mat color;
        cv::applyColorMap(gray, color, cv::COLORMAP_TURBO);
        return color.clone();
    };
    auto rgb8 = torch::clamp(rgb.permute({1, 2, 0}) * 255.0, 0, 255).to(torch::kU8).contiguous();
    cv::Mat rgbm(rgb8.size(0), rgb8.size(1), CV_8UC3, rgb8.data_ptr());
    cv::Mat bgr;
    cv::cvtColor(rgbm, bgr, cv::COLOR_RGB2BGR);
    cv::Mat g = toMat(gt[0]), p = toMat(pred[0]);
    auto hole = (gt[0] <= 0.0).to(torch::kU8).contiguous();
    cv::Mat holem(hole.size(0), hole.size(1), CV_8UC1, hole.data_ptr());
    g.setTo(cv::Scalar(0, 0, 0), holem);
    cv::Mat panel;
    cv::hconcat(std::vector<cv::Mat>{bgr, g, p}, panel);
    cv::imwrite(path, panel);
}

static std::map<std::string, MetricSum> evaluate(Model& model, LoaderPool& pool, torch::Device device,
                                                 float min_d, float max_d, const EvalOptions& opt) {
    model.mod->eval();
    torch::NoGradGuard ng;
    std::vector<size_t> order;
    size_t N = pool.size();
    size_t stride = (opt.max_images > 0 && N > opt.max_images) ? N / opt.max_images : 1;
    for (size_t i = 0; i < N; i += stride) order.push_back(i);
    if (opt.max_images > 0 && order.size() > opt.max_images) order.resize(opt.max_images);

    std::map<std::string, MetricSum> res;
    Prefetcher pf(pool, makeBatches(order, opt.batch, false));
    Batch b;
    int dumped = 0, batch_i = 0;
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
        auto pred = model.fwd(rgb, raysFromK(Kin, rgb.size(2), rgb.size(3)), k4FromK(Kin)).to(torch::kCPU);
        for (int i = 0; i < pred.size(0); ++i) {
            MetricSum one;
            if (!imageMetrics(pred[i], b.depth[i], min_d, max_d, one)) continue;
            res["all"].add(one);
            res[b.sensors[i]].add(one);
        }
        if (!opt.dump_dir.empty() && dumped < 12 && batch_i % 5 == 0) {
            fs::create_directories(opt.dump_dir);
            dumpPanel(opt.dump_dir + "/panel_" + std::to_string(dumped) + ".png", b.rgb[0], b.depth[0],
                      pred[0], max_d);
            ++dumped;
        }
        ++batch_i;
    }
    return res;
}

static std::string jsonOf(const std::map<std::string, MetricSum>& r) {
    std::ostringstream ss;
    ss << "{";
    bool first = true;
    for (auto& [k, v] : r) {
        if (!first) ss << ", ";
        first = false;
        ss << "\"" << k << "\": " << v.json();
    }
    ss << "}";
    return ss.str();
}

// ----------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    cxxopts::Options options("bench", "Train/evaluate all camera-aware depth models");
    options.add_options()
        ("model", "baseline|intrinsics|intrinsics_att|geometry|geometry_nopcl|geometry_light",
            cxxopts::value<std::string>()->default_value("baseline"))
        ("features", "init features", cxxopts::value<int>()->default_value("64"))
        ("device", "cpu|mps|cuda", cxxopts::value<std::string>()->default_value("mps"))
        ("train_manifest", "manifest for training", cxxopts::value<std::string>()->default_value(""))
        ("eval", "comma list name=manifest:split", cxxopts::value<std::string>()->default_value(""))
        ("out", "output directory", cxxopts::value<std::string>()->default_value("results/bench"))
        ("epochs", "epochs", cxxopts::value<int>()->default_value("30"))
        ("max_minutes", "stop training after this wall time", cxxopts::value<double>()->default_value("1e9"))
        ("max_steps", "stop after N steps (smoke test)", cxxopts::value<long>()->default_value("0"))
        ("batch", "batch size", cxxopts::value<int>()->default_value("16"))
        ("lr", "learning rate", cxxopts::value<double>()->default_value("2e-4"))
        ("weight_decay", "weight decay", cxxopts::value<double>()->default_value("1e-5"))
        ("warmup_epochs", "linear warmup epochs", cxxopts::value<int>()->default_value("2"))
        ("lr_step", "step decay period (epochs)", cxxopts::value<int>()->default_value("10"))
        ("lr_gamma", "step decay factor", cxxopts::value<double>()->default_value("0.5"))
        ("height", "input height", cxxopts::value<int>()->default_value("240"))
        ("width", "input width", cxxopts::value<int>()->default_value("320"))
        ("min_depth", "min valid depth", cxxopts::value<float>()->default_value("0.1"))
        ("max_depth", "max depth", cxxopts::value<float>()->default_value("10.0"))
        ("workers", "loader threads", cxxopts::value<int>()->default_value("8"))
        ("seed", "seed", cxxopts::value<int>()->default_value("42"))
        ("val_every", "quick validation period (epochs)", cxxopts::value<int>()->default_value("5"))
        ("legacy", "reproduce original pipeline: no shuffle, undecoded depth, unmasked losses",
            cxxopts::value<bool>()->default_value("false"))
        ("ckpt", "checkpoint to load (eval only when --epochs 0)", cxxopts::value<std::string>()->default_value(""))
        ("diagnostics", "run zoom / K-perturbation / batch-1 diagnostics on the first eval set",
            cxxopts::value<bool>()->default_value("true"))
        ("h,help", "help");
    auto args = options.parse(argc, argv);
    if (args.count("help")) {
        std::cout << options.help() << std::endl;
        return 0;
    }

    const std::string kind = args["model"].as<std::string>();
    const std::string out_dir = args["out"].as<std::string>();
    const int H = args["height"].as<int>(), W = args["width"].as<int>();
    const float min_d = args["min_depth"].as<float>(), max_d = args["max_depth"].as<float>();
    const int bs = args["batch"].as<int>(), workers = args["workers"].as<int>();
    const int epochs = args["epochs"].as<int>(), seed = args["seed"].as<int>();
    const bool legacy = args["legacy"].as<bool>();
    const double base_lr = args["lr"].as<double>();
    fs::create_directories(out_dir);

    torch::manual_seed(seed);
    torch::set_num_threads(2);
    torch::Device device(args["device"].as<std::string>());
    std::cout << "Device: " << device << " | model: " << kind << " | legacy: " << legacy << std::endl;

    Model model = buildModel(kind, args["features"].as<int>(), max_d);
    if (!args["ckpt"].as<std::string>().empty()) {
        torch::load(model.mod, args["ckpt"].as<std::string>());
        std::cout << "Loaded checkpoint " << args["ckpt"].as<std::string>() << std::endl;
    }
    model.mod->to(device);
    int64_t n_params = 0;
    for (auto& p : model.mod->parameters()) n_params += p.numel();
    std::cout << "Parameters: " << n_params / 1e6 << "M" << std::endl;

    // ---- evaluation sets ---------------------------------------------------
    std::vector<std::pair<std::string, std::shared_ptr<LoaderPool>>> eval_sets;
    {
        std::stringstream ss(args["eval"].as<std::string>());
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            auto eq = item.find('='), colon = item.rfind(':');
            std::string name = item.substr(0, eq), manifest = item.substr(eq + 1, colon - eq - 1),
                        split = item.substr(colon + 1);
            eval_sets.emplace_back(name, std::make_shared<LoaderPool>(manifest, split, H, W, workers,
                                                                      false, true, seed));
            std::cout << "Eval set " << name << ": " << eval_sets.back().second->size() << " images\n";
        }
    }

    std::ofstream log(out_dir + "/train_log.csv");
    log << "epoch,step,lr,train_loss,si,grad,smooth,point3d,val_abs_rel,val_d1,val_rmse,img_per_s,minutes\n";
    std::ostringstream curve_json;

    // ---- training ----------------------------------------------------------
    long step = 0, skipped = 0;
    double train_minutes = 0, img_per_s = 0;
    if (epochs > 0) {
        LoaderPool train_pool(args["train_manifest"].as<std::string>(), "train", H, W, workers, true,
                              /*sun_depth_decoding=*/!legacy, seed);
        std::cout << "Train images: " << train_pool.size() << std::endl;

        // Recipe weights from configs/train_config_m4pro.yaml
        CombinedDepthLoss loss_fn(1.0f, 0.1f, 0.001f, 0.01f);
        torch::optim::AdamW opt(model.mod->parameters(),
                                torch::optim::AdamWOptions(base_lr).weight_decay(args["weight_decay"].as<double>()));
        const int warm = args["warmup_epochs"].as<int>(), lr_step = args["lr_step"].as<int>();
        const double gamma = args["lr_gamma"].as<double>();
        std::mt19937 rng(seed);
        auto t0 = Clock::now();
        bool stop = false;

        for (int epoch = 1; epoch <= epochs && !stop; ++epoch) {
            model.mod->train();
            std::vector<size_t> order(train_pool.size());
            std::iota(order.begin(), order.end(), 0);
            if (!legacy) std::shuffle(order.begin(), order.end(), rng);  // original code never shuffled
            auto batches = makeBatches(order, bs, /*drop_last=*/true);
            const size_t nb = batches.size();
            Prefetcher pf(train_pool, std::move(batches));

            double sum_loss = 0, sum_si = 0, sum_grad = 0, sum_smooth = 0, sum_p3d = 0;
            long count = 0, comp_count = 0;
            auto te = Clock::now();
            Batch b;
            size_t bi = 0;
            while (pf.next(b)) {
                double lr = base_lr * std::pow(gamma, (epoch - 1) / lr_step);
                if (epoch <= warm) lr *= std::min(1.0, (step + 1.0) / (warm * static_cast<double>(nb)));
                for (auto& g : opt.param_groups()) static_cast<torch::optim::AdamWOptions&>(g.options()).lr(lr);

                auto rgb = b.rgb.to(device);
                auto gt = b.depth.to(device);
                auto K = b.K.to(device);
                torch::optional<torch::Tensor> mask = torch::nullopt;
                if (!legacy) mask = (gt > min_d) & (gt < max_d);

                opt.zero_grad();
                auto pred = model.fwd(rgb, raysFromK(K, H, W), k4FromK(K));
                auto loss = loss_fn.forwardWithIntrinsics(pred, gt, rgb, K, mask);
                float lv = loss.item<float>();
                if (!std::isfinite(lv) || !loss.requires_grad()) {
                    ++skipped;
                    continue;
                }
                loss.backward();
                torch::nn::utils::clip_grad_norm_(model.mod->parameters(), 1.0);
                opt.step();

                sum_loss += lv;
                ++count;
                ++step;
                ++bi;
                if (bi % 50 == 0) {
                    torch::NoGradGuard ng;
                    auto c = loss_fn.getComponentsWithIntrinsics(pred.detach(), gt, rgb, K, mask);
                    sum_si += c["si_loss"]; sum_grad += c["grad_loss"];
                    sum_smooth += c["smooth_loss"]; sum_p3d += c["reproj_loss"];
                    ++comp_count;
                    std::cout << "\r  epoch " << epoch << " [" << bi << "/" << nb << "] loss " << std::fixed
                              << std::setprecision(4) << lv << " lr " << std::scientific << std::setprecision(2)
                              << lr << std::flush;
                }
                if (args["max_steps"].as<long>() > 0 && step >= args["max_steps"].as<long>()) { stop = true; break; }
                if (secondsSince(t0) / 60.0 > args["max_minutes"].as<double>()) { stop = true; break; }
            }
            img_per_s = count * bs / std::max(1e-9, secondsSince(te));
            train_minutes = secondsSince(t0) / 60.0;

            double v_abs = -1, v_d1 = -1, v_rmse = -1;
            if (!eval_sets.empty() && (epoch % args["val_every"].as<int>() == 0 || epoch == epochs || stop)) {
                EvalOptions eo;
                eo.max_images = 500;
                auto r = evaluate(model, *eval_sets[0].second, device, min_d, max_d, eo)["all"];
                v_abs = r.abs_rel / r.n; v_d1 = r.d1 / r.n; v_rmse = r.rmse / r.n;
            }
            double cc = std::max<long>(comp_count, 1);
            double lr_now = base_lr * std::pow(gamma, (epoch - 1) / lr_step);
            log << epoch << "," << step << "," << lr_now << "," << sum_loss / std::max<long>(count, 1) << ","
                << sum_si / cc << "," << sum_grad / cc << "," << sum_smooth / cc << "," << sum_p3d / cc << ","
                << v_abs << "," << v_d1 << "," << v_rmse << "," << img_per_s << "," << train_minutes << std::endl;
            std::cout << "\rEpoch " << epoch << "/" << epochs << std::fixed << std::setprecision(4)
                      << " loss " << sum_loss / std::max<long>(count, 1) << " | val abs_rel " << v_abs
                      << " d1 " << v_d1 << " | " << std::setprecision(1) << img_per_s << " img/s | "
                      << train_minutes << " min" << std::string(20, ' ') << std::endl;
        }
        torch::save(model.mod, out_dir + "/model.pt");
    }

    // ---- final evaluation --------------------------------------------------
    std::ostringstream js;
    js << "{\n  \"model\": \"" << kind << "\", \"legacy\": " << (legacy ? "true" : "false")
       << ", \"params_m\": " << n_params / 1e6 << ", \"steps\": " << step << ", \"skipped_batches\": " << skipped
       << ", \"train_minutes\": " << train_minutes << ", \"img_per_s\": " << img_per_s << ",\n  \"eval\": {";
    for (size_t i = 0; i < eval_sets.size(); ++i) {
        auto& [name, pool] = eval_sets[i];
        EvalOptions eo;
        eo.dump_dir = out_dir + "/panels_" + name;
        auto t0 = Clock::now();
        auto r = evaluate(model, *pool, device, min_d, max_d, eo);
        std::cout << "[" << name << "] " << r["all"].json() << " (" << secondsSince(t0) << "s)" << std::endl;
        js << (i ? ",\n    " : "\n    ") << "\"" << name << "\": " << jsonOf(r);
    }
    js << "\n  }";

    if (args["diagnostics"].as<bool>() && !eval_sets.empty()) {
        auto& pool = *eval_sets[0].second;
        js << ",\n  \"diagnostics\": {";
        bool first = true;
        auto run = [&](const std::string& label, EvalOptions eo) {
            eo.max_images = 1000;
            auto r = evaluate(model, pool, device, min_d, max_d, eo);
            std::cout << "[diag " << label << "] " << r["all"].json() << std::endl;
            js << (first ? "\n    " : ",\n    ") << "\"" << label << "\": " << r["all"].json();
            first = false;
        };
        for (float z : {1.0f, 1.25f, 1.5f, 2.0f}) {
            EvalOptions eo; eo.zoom = z;
            std::ostringstream l; l << "zoom_" << z;
            run(l.str(), eo);
        }
        for (float ks : {0.5f, 0.75f, 1.5f, 2.0f}) {
            EvalOptions eo; eo.k_scale = ks;
            std::ostringstream l; l << "kscale_" << ks;
            run(l.str(), eo);
        }
        {
            // zoomed image but the network is told the ORIGINAL focal length
            EvalOptions eo; eo.zoom = 1.5f; eo.k_scale = 1.0f / 1.5f;
            run("zoom_1.5_wrongK", eo);
        }
        {
            EvalOptions eo; eo.batch = 1;
            run("batch1", eo);
        }
        js << "\n  }";
    }
    js << "\n}\n";
    std::ofstream(out_dir + "/results.json") << js.str();
    std::cout << "Wrote " << out_dir << "/results.json" << std::endl;
    return 0;
}
