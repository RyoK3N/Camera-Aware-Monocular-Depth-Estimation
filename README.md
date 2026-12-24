# Camera-Aware Monocular Depth Estimation

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![LibTorch](https://img.shields.io/badge/LibTorch-2.x-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

In this repository I study metric monocular depth estimation when the camera changes. An image alone does not determine metric depth: the same picture can come from a close scene and a short focal length or from a far scene and a long one. I therefore give a depth network the camera intrinsics in several ways and measure whether it uses them.

Everything is written in C++17 with LibTorch. The repository contains the data pipeline for SUN RGB-D, four model families, the losses, one training and evaluation engine behind three executables, camera-awareness diagnostics, and TensorBoard logging.

## Contents

1. [Models](#models)
2. [Installation](#installation)
3. [Data](#data)
4. [Training](#training)
5. [Evaluation](#evaluation)
6. [Comparing models with bench](#comparing-models-with-bench)
7. [Tests](#tests)
8. [Results](#results)
9. [Repository layout](#repository-layout)
10. [Documentation](#documentation)
11. [References](#references)
12. [License](#license)

## Models

All models are U-Nets with four resolution levels and a bottleneck. They have the same depth and the same channel widths, so a comparison isolates the camera components.

| Model | Camera input | Parameters at 32 / 64 features |
|---|---|---|
| Baseline U-Net | none | 7.76 M / 31.04 M |
| Intrinsics U-Net | FiLM conditioning on the normalised intrinsics in every block | 8.82 M / 32.85 M |
| Intrinsics U-Net with attention | as above, plus CBAM in the decoder | 8.83 M / 32.90 M |
| Geometry-aware network | per-pixel ray directions at the input, FiLM in every block, a ray-conditioned correction layer at every decoder scale, optional CBAM | 9.77 M / 36.59 M |

```mermaid
flowchart LR
    I[RGB image] --> N[U-Net]
    K[Intrinsics K] --> V[Normalised vector<br/>fx/W, fy/H, cx, cy]
    K --> R[Ray map<br/>K^-1 u v 1, unit length]
    V -->|FiLM in every block| N
    R -->|input channels and<br/>decoder correction layers| N
    N --> D[Metric depth<br/>0 to 10 m]
```

The loss is a weighted sum of four terms: the scale-invariant log loss, a multi-scale gradient matching loss, an edge-aware smoothness term and a back-projected point loss that uses the intrinsics. `documents/algorithms_and_theory.md` gives the definition, the theory and the source publication of every component.

## Installation

### Requirements

- A C++17 compiler (Clang 11+ or GCC 9+) and CMake 3.14+
- LibTorch 2.x (the C++ distribution of PyTorch)
- Eigen 3.4+, OpenCV 4.5+, yaml-cpp, nlohmann-json, cxxopts
- Python 3 with `torch`, `tensorboard`, `numpy`, `scipy` and `pillow` for TensorBoard logging and for the dataset preparation script

macOS:

```bash
brew install cmake eigen opencv yaml-cpp nlohmann-json cxxopts
```

Ubuntu:

```bash
sudo apt-get install build-essential cmake libeigen3-dev libopencv-dev libyaml-cpp-dev nlohmann-json3-dev libcxxopts-dev
```

### Build

```bash
git clone https://github.com/RyoK3N/Camera-Aware-Monocular-Depth-Estimation.git
cd Camera-Aware-Monocular-Depth-Estimation

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build -j
```

`/path/to/libtorch` is the directory of an unpacked LibTorch archive. With a Python installation of PyTorch the same files are in the `torch` package directory, which `python -c "import torch; print(torch.utils.cmake_prefix_path)"` prints.

The build produces `train`, `evaluate`, `bench`, `validate_sunrgbd`, `preprocess_rays` and the three test programs in `build/`. All commands below are run from the repository root.

## Data

I train on SUN RGB-D (10,335 RGB-D images from four sensors, official split 5,285 train / 5,050 test).

1. Download SUNRGBD V1 and the SUNRGBDtoolbox from [rgbd.cs.princeton.edu](https://rgbd.cs.princeton.edu/) and unpack the dataset to `data/sunrgbd/`, so that the sensor directories are `data/sunrgbd/kv1`, `kv2`, `realsense` and `xtion`. `scripts/download_sunrgbd.sh` guides through the download.
2. Validate the files and write a manifest:

   ```bash
   ./build/validate_sunrgbd ./data/sunrgbd ./data/sunrgbd_manifest.json
   ```

3. Add the official split from the toolbox (`allsplit.mat`) to the manifest. This writes `data/manifests/sunrgbd_split.json`, the file that all configurations use:

   ```bash
   python scripts/prepare_eval_datasets.py sunrgbd --split-mat /path/to/SUNRGBDtoolbox/traintestSUNRGBD/allsplit.mat
   ```

The same script converts the ScanNet validation frames and the DIODE indoor validation set to the on-disk layout of SUN RGB-D, so that the same loader reads them for cross-dataset evaluation (`python scripts/prepare_eval_datasets.py --help`).

The loader decodes the depth, masks sensor holes, and keeps image, depth and intrinsics consistent through every crop, flip and resize. Ray directions are computed from the final intrinsics of each sample; nothing has to be precomputed.

## Training

`train` reads a YAML configuration. Every key of the files in `configs/` is read by the code and explained in a comment.

```bash
# Baseline U-Net with the settings of the file
./build/train --config configs/train_config_m4pro.yaml

# A named variant from the `experiments` section of the file
./build/train --config configs/train_config_m4pro.yaml --experiment geometry_aware_full

# Two epochs on about a hundred images, to check that everything runs
./build/train --config configs/train_config_m4pro.yaml --debug

# Continue a run
./build/train --config configs/train_config_m4pro.yaml --resume checkpoints/baseline_unet_m4pro/last.pt
```

| Configuration | Intended for | Device | Input | Features |
|---|---|---|---|---|
| `configs/train_config.yaml` | default | chosen automatically | 240 x 320 | 64 |
| `configs/train_config_m4pro.yaml` | Apple Silicon | MPS | 240 x 320 | 64 |
| `configs/train_config_production.yaml` | NVIDIA GPU | CUDA | 480 x 640 | 96 |

The experiments defined in each file are `baseline_small`, `intrinsics_only`, `intrinsics_attention`, `geometry_aware_full`, `ablation_no_pcl`, `ablation_no_attention` and `ablation_rays_only`.

On Apple Silicon I set `PYTORCH_ENABLE_MPS_FALLBACK=1` before starting.

A run writes:

| Path | Content |
|---|---|
| `checkpoints/<experiment>/best.pt` | weights with the best validation AbsRel |
| `checkpoints/<experiment>/last.pt`, `last_optim.pt`, `last_state.json` | last epoch with the optimiser state, for `--resume` |
| `logs/<experiment>/metrics.csv` | loss terms and validation metrics per epoch |
| `logs/<experiment>/final_metrics.json` | metrics of the best checkpoint on the whole validation split, overall and per sensor |
| `runs/<experiment>/` | TensorBoard event files |

TensorBoard logging is on by default (`--tensorboard=false` switches it off). The logger starts `scripts/tensorboard_writer.py` with the interpreter in the environment variable `CAMERA_DEPTH_PYTHON`, or `python` if the variable is not set:

```bash
export CAMERA_DEPTH_PYTHON=/path/to/python/with/torch/and/tensorboard
tensorboard --logdir=./runs --port=6006
```

`documents/tensorboard_complete_guide.md` lists every logged tag.

## Evaluation

```bash
./build/evaluate \
    --checkpoint checkpoints/baseline_unet_m4pro/best.pt \
    --config configs/train_config_m4pro.yaml \
    --output results/eval_baseline
```

When the checkpoint was trained with `--experiment NAME`, I pass the same `--experiment NAME` so that the same architecture is built. Further evaluation sets are added with `--eval "scannet=data/manifests/scannet.json:test"`. `--no-diagnostics` skips the camera diagnostics.

`evaluate` writes a few qualitative panels (image, ground truth, prediction, error) and `results.json` with AbsRel, SqRel, RMSE, RMSE-log, log10, the three threshold accuracies and SILog, overall and per sensor, together with the scale error and the metrics after median scaling.

### Camera diagnostics

Average accuracy on a test set that shares its cameras with the training set says little about whether a network uses the camera. `evaluate` and `bench` therefore run three controlled experiments on 1,000 test images:

- **Zoom.** A centre crop resized back to the input size multiplies the focal length while the metric depth stays the same. A network that relies on apparent object size predicts depths that are too small.
- **Intrinsics perturbation.** The image is unchanged and the focal length given to the network is scaled. A network that ignores its camera input does not react.
- **Batch size 1.** The prediction of an image must not depend on the other images of the batch.

## Comparing models with bench

`bench` runs the same engine as `train` from the command line, without a configuration file, and writes everything into one directory. I use it for quick comparisons.

```bash
./build/bench --model intrinsics --features 32 --epochs 16 --device mps \
    --train_manifest data/manifests/sunrgbd_split.json \
    --eval "sun=data/manifests/sunrgbd_split.json:test" \
    --out results/intrinsics
```

`--model` is one of `baseline`, `intrinsics`, `intrinsics_att`, `geometry`, `geometry_nopcl`, `geometry_noatt` and `geometry_rays`. The run writes `train_log.csv`, `best.pt`, `last.pt`, `model.pt` and `results.json` (overall and per-sensor metrics plus the camera diagnostics). `./build/bench --help` lists all options.

## Tests

```bash
./build/test_models                                  # layers, models, losses, gradient flow (18 tests)
./build/test_dataloader                              # split, depth decoding, intrinsics under resize, crop and flip
./build/test_tensorboard_logger ./runs/logger_test   # logger round trip; needs CAMERA_DEPTH_PYTHON
```

`test_dataloader` needs the dataset and `data/manifests/sunrgbd_split.json`.

## Results

I have not yet run a full-length training with the current code. The numbers below come from short comparison runs made to check that every model family trains and behaves sensibly, and they should be read as a sanity check, not as final results. Numbers produced before the fixes in this branch are not comparable and are no longer quoted.

Setup: 32 base features, 240x320 input, batch size 16, 4 epochs (1,320 steps) on the official training split with augmentation, evaluated on all 5,050 official test images. One seed per model, except the rays-only variant, for which I ran two.

| Model (`bench --model`) | Params (M) | AbsRel | RMSE (m) | δ<1.25 | SILog | AbsRel, median-scaled | Train img/s |
|---|---|---|---|---|---|---|---|
| `intrinsics` | 8.82 | 0.316 | 0.857 | 0.485 | 26.9 | 0.247 | 35.9 |
| `geometry_rays`, seed 42 | 8.82 | 0.336 | 0.868 | 0.476 | 27.1 | 0.248 | 34.6 |
| `geometry_rays`, seed 43 | 8.82 | 0.315 | 0.859 | 0.470 | 26.7 | 0.244 | 35.6 |
| `geometry_nopcl` | 8.88 | 0.353 | 0.884 | 0.471 | 27.3 | 0.243 | 29.5 |
| `geometry_noatt` | 9.71 | 0.341 | 0.850 | 0.486 | 26.2 | 0.229 | 24.2 |
| `geometry` | 9.77 | 0.384 | 0.912 | 0.464 | 27.3 | 0.241 | 21.0 |

How I read this:

- The two seeds of the same model differ by 0.02 in AbsRel, so differences of that size between models mean nothing at this training length. Only the full model's AbsRel (0.384) stands clearly outside that range, and its median-scaled error is no worse than the others, so the gap is in absolute scale, which is still converging after four epochs.
- The variant with the ray-conditioned correction layers and without attention has the lowest scale-invariant errors (SILog and median-scaled AbsRel). With one seed this is a hint, not a result.
- The attention and correction layers cost throughput: the full model trains at 21 images per second against 35 for the FiLM-only models.
- Predictions with batch size 1 are identical to batched predictions for every model.
- All models react to the intrinsics they are given: scaling the focal length fed to the network up or down moves the predicted depth in the same direction.

Limits of these numbers: the runs are short, mostly single-seed, and no baseline without intrinsics was included in this comparison. Per-epoch validation uses a subset of the test split, and `train` by default also selects its best checkpoint on the test split (`val_split: "test"`), since SUN RGB-D has no official validation split. Numbers reported from a checkpoint selected that way are optimistic; for a result meant for publication I would hold out part of the training split for selection.

The full per-sensor metrics and camera diagnostics of each run are written to `results.json` in the run's output directory.

## Repository layout

```
.
├── CMakeLists.txt
├── configs/                      # YAML configurations for train and evaluate
├── documents/
│   ├── algorithms_and_theory.md
│   └── tensorboard_complete_guide.md
├── scripts/                      # dataset preparation, TensorBoard writer, launch helpers
├── src/
│   ├── data/                     # SUN RGB-D loader with augmentation
│   ├── layers/                   # camera helpers, FiLM, CBAM, perspective correction, output prior
│   ├── loss/                     # the four loss terms and their combination
│   ├── models/                   # baseline, intrinsics-conditioned and geometry-aware networks
│   ├── preprocessing/            # ray direction tool
│   ├── training/                 # shared engine, configuration reader, train and bench programs, TensorBoard logger
│   └── evaluation/               # evaluate program
└── tests/
```

`scripts/README.md` describes the helper scripts.

## Documentation

- `documents/algorithms_and_theory.md`: every implemented algorithm with its theory, its source publication, and how I verified it.
- `documents/tensorboard_complete_guide.md`: the logging pipeline, the logged tags and their verification.

## References

The dataset:

- S. Song, S. P. Lichtenberg, J. Xiao. SUN RGB-D: A RGB-D scene understanding benchmark suite. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015.

The methods this code builds on:

- D. Eigen, C. Puhrsch, R. Fergus. Depth map prediction from a single image using a multi-scale deep network. *NeurIPS*, 2014.
- O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, 2015.
- E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville. FiLM: Visual reasoning with a general conditioning layer. *AAAI*, 2018.
- J. M. Fácil, B. Ummenhofer, H. Zhou, L. Montesano, T. Brox, J. Civera. CAM-Convs: Camera-aware multi-scale convolutions for single-view depth. *CVPR*, 2019.
- S. Woo, J. Park, J.-Y. Lee, I. S. Kweon. CBAM: Convolutional block attention module. *ECCV*, 2018.
- R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun. Towards robust monocular depth estimation: Mixing datasets for zero-shot cross-dataset transfer. *IEEE TPAMI*, 2022.
- C. Godard, O. Mac Aodha, G. J. Brostow. Unsupervised monocular depth estimation with left-right consistency. *CVPR*, 2017.

The complete list is in `documents/algorithms_and_theory.md`.

## License

MIT, see `LICENSE`.
