/**
 * Data loader checks on the real SUN RGB-D data. Run from the repository root
 * after the dataset is in ./data/sunrgbd:
 *
 *   ./build/test_dataloader
 */
#include <cmath>
#include <iostream>
#include <memory>
#include <set>
#include "../src/data/sunrgbd_loader.h"
#include "../src/layers/camera_utils.h"

using namespace camera_aware_depth;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << what << std::endl;
    if (!ok) ++failures;
}

int main() {
    try {
        const std::string manifest = "./data/manifests/sunrgbd_split.json";
        std::cout << "=== SUN RGB-D data loader ===" << std::endl;

        auto train = std::make_shared<SunRGBDLoader>("./data/sunrgbd", manifest, "train");
        auto test = std::make_shared<SunRGBDLoader>("./data/sunrgbd", manifest, "test");
        check(train->size() == 5285, "official train split has 5,285 images (got " +
                                         std::to_string(train->size()) + ")");
        check(test->size() == 5050, "official test split has 5,050 images (got " +
                                        std::to_string(test->size()) + ")");

        std::set<std::string> train_paths;
        for (size_t i = 0; i < train->size(); i += 97) train_paths.insert(train->getSample(i).image_path);
        bool disjoint = true;
        for (size_t i = 0; i < test->size(); i += 97) {
            if (train_paths.count(test->getSample(i).image_path)) disjoint = false;
        }
        check(disjoint, "sampled train and test images do not overlap");

        // Native resolution: depth in metres, rays consistent with the intrinsics
        test->setTargetDimensions(240, 320);
        auto s = test->getSample(0);
        check(s.rgb.size(0) == 3 && s.rgb.size(1) == 240 && s.rgb.size(2) == 320, "RGB is 3x240x320");
        check(s.depth.size(0) == 1 && s.depth.size(1) == 240 && s.depth.size(2) == 320, "depth is 1x240x320");
        auto valid = s.depth.masked_select(s.depth > 0);
        float mean_depth = valid.mean().item<float>();
        check(mean_depth > 0.3f && mean_depth < 8.0f,
              "mean depth is a plausible indoor distance: " + std::to_string(mean_depth) + " m");
        check(s.rgb.min().item<float>() >= 0.0f && s.rgb.max().item<float>() <= 1.0f, "RGB is in [0, 1]");

        auto expected = raysFromIntrinsics(s.intrinsics.unsqueeze(0), 240, 320).squeeze(0);
        check(s.ray_directions.sizes() == expected.sizes() &&
                  (s.ray_directions - expected).abs().max().item<float>() < 1e-6f,
              "rays equal K^-1 [u v 1] for the resized intrinsics");
        check((s.ray_directions.norm(2, 0) - 1.0f).abs().max().item<float>() < 1e-5f, "rays are unit vectors");

        // Field of view is unchanged by the resize: fx / W equals the native value
        test->setTargetDimensions(480, 640);
        auto s_big = test->getSample(0);
        float fov_small = s.intrinsics[0][0].item<float>() / 320.0f;
        float fov_big = s_big.intrinsics[0][0].item<float>() / 640.0f;
        check(std::abs(fov_small - fov_big) < 1e-4f, "fx / W does not depend on the target size");

        // Augmentation: fixed output size, focal length never shrinks under a crop
        AugmentationConfig aug;
        train->setTargetDimensions(240, 320);
        auto plain = train->getSample(5);
        train->enableAugmentation(aug);
        bool sizes_ok = true, focal_ok = true, rays_ok = true;
        float max_zoom = 1.0f;
        for (int i = 0; i < 20; ++i) {
            auto a = train->getSample(5);
            sizes_ok = sizes_ok && a.rgb.size(1) == 240 && a.rgb.size(2) == 320 &&
                       a.depth.size(1) == 240 && a.depth.size(2) == 320;
            float zoom = a.intrinsics[0][0].item<float>() / plain.intrinsics[0][0].item<float>();
            max_zoom = std::max(max_zoom, zoom);
            focal_ok = focal_ok && zoom > 0.999f && zoom < 1.0f / aug.crop_scale_min + 0.01f;
            auto r = raysFromIntrinsics(a.intrinsics.unsqueeze(0), 240, 320).squeeze(0);
            rays_ok = rays_ok && (a.ray_directions - r).abs().max().item<float>() < 1e-6f;
        }
        check(sizes_ok, "augmented samples keep the target size");
        check(focal_ok, "crop scales the focal length by 1 / crop scale (largest seen: " +
                            std::to_string(max_zoom) + "x)");
        check(rays_ok, "rays follow the augmented intrinsics");

        std::cout << (failures == 0 ? "\n=== Test PASSED ===" : "\n=== Test FAILED ===") << std::endl;
        return failures == 0 ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "\nERROR: " << e.what() << std::endl;
        std::cerr << "=== Test FAILED ===" << std::endl;
        return 1;
    }
}
