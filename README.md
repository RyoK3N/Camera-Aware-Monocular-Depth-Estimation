# Camera-Aware Monocular Depth Estimation

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![LibTorch](https://img.shields.io/badge/LibTorch-2.x-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

In this repository I study metric monocular depth estimation when the camera changes. An image alone does not determine metric depth: the same picture can come from a close scene and a short focal length or from a far scene and a long one. I therefore give a depth network the camera intrinsics in several ways and measure whether it uses them.

Everything is written in C++17 with LibTorch. The repository contains the data pipeline for SUN RGB-D, four model families, the losses, one training and evaluation engine behind three executables, camera-awareness diagnostics, inference on image files, figures of what each camera component does on an image, and TensorBoard logging.

## Contents

1. [Models](#models)
2. [Installation](#installation)
3. [Data](#data)
4. [Training](#training)
5. [Evaluation](#evaluation)
6. [Inference on my own images](#inference-on-my-own-images)
7. [Visualising the camera components](#visualising-the-camera-components)
8. [Comparing models with bench](#comparing-models-with-bench)
9. [Tests](#tests)
10. [Results](#results)
11. [Repository layout](#repository-layout)
12. [Documentation](#documentation)
13. [References](#references)
14. [License](#license)

## Models

All models are U-Nets with four resolution levels and a bottleneck. They have the same depth and the same channel widths, so a comparison isolates the camera components.

| Model | Camera input | Parameters at 32 / 64 features |
|---|---|---|
| Baseline U-Net | none | 7.76 M / 31.04 M |
| Intrinsics U-Net | FiLM conditioning on the normalised intrinsics in every block | 8.82 M / 32.85 M |
| Intrinsics U-Net with attention | as above, plus CBAM in the decoder | 8.83 M / 32.90 M |
| Geometry-aware network | per-pixel ray directions at the input, FiLM in every block, a per-pixel scale and shift computed from the rays at every decoder scale, optional CBAM | 8.96 M / 33.22 M |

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
# A checkpoint of train: the config (and experiment) used for training describes the model
./build/evaluate \
    --checkpoint checkpoints/baseline_unet_m4pro/best.pt \
    --config configs/train_config_m4pro.yaml \
    --output results/eval_baseline

# A checkpoint of bench: model name and width
./build/evaluate --checkpoint results/geometry/model.pt --model geometry --features 32 \
    --output results/eval_geometry
```

When the checkpoint was trained with `--experiment NAME`, I pass the same `--experiment NAME` so that the same architecture is built. Further evaluation sets are added with `--eval "scannet=data/manifests/scannet.json:test"`. `--max-images N` evaluates an evenly spaced subset, and `--no-diagnostics` skips the camera diagnostics.

`evaluate` writes into the output directory:

| File | Content |
|---|---|
| `results.json` | AbsRel, SqRel, RMSE, RMSE-log, log10, the three threshold accuracies and SILog, overall and per sensor, the scale error and the metrics after median scaling, and the camera diagnostics |
| `metrics.csv`, `report.md` | the same metrics as a table |
| `per_image_<set>.csv` | the metrics of every image |
| `panels_<set>/` | image, ground truth, prediction and error for a few images |

To compare checkpoints image by image:

```bash
python3 scripts/compare_results.py results/eval_baseline results/eval_geometry
```

The first directory is the reference. The script prints the tables per sensor and, for every other run, the mean per-image difference with a 95 % confidence interval from a paired bootstrap over the test images. The interval covers the finite test set only; the variation between training seeds has to be measured by training several seeds.

### Camera diagnostics

Average accuracy on a test set that shares its cameras with the training set says little about whether a network uses the camera. `evaluate` and `bench` therefore run three controlled experiments on 1,000 test images:

- **Zoom.** A centre crop resized back to the input size multiplies the focal length while the metric depth stays the same. A network that relies on apparent object size predicts depths that are too small.
- **Intrinsics perturbation.** The image is unchanged and the focal length given to the network is scaled. A network that ignores its camera input does not react.
- **Batch size 1.** The prediction of an image must not depend on the other images of the batch.

`scripts/analyse_checkpoint.sh <output directory> <model options>` runs `evaluate` and `visualize` for one checkpoint and puts the report and the figures into one directory.

## Inference on my own images

`infer` predicts depth for image files that are not part of a dataset.

```bash
./build/infer --checkpoint results/geometry/model.pt --model geometry --features 32 \
    --input photos/ --fov 60 --output results/infer --ply
```

The camera of the images is given in one of three ways: `--fx --fy --cx --cy` in pixels of the original image, `--intrinsics-file` with the nine numbers of the matrix K (the format of SUN RGB-D's `intrinsics.txt`), or `--fov` with the horizontal field of view in degrees. A camera-aware model stops with an error when none is given, because a guessed camera would silently change the predicted scale. The baseline runs without a camera.

For every image `infer` writes `<name>_depth.png` (16 bit, millimetres, at the resolution of the input image), `<name>_colour.png` (image and coloured depth side by side) and, with `--ply`, a coloured point cloud in camera coordinates. `predictions.json` lists the camera and the depth range of every image.

## Visualising the camera components

`visualize` runs single images through a checkpoint and draws what each camera component did on that image.

```bash
# Four evenly spaced images of the test split, with ground truth
./build/visualize --checkpoint results/geometry/model.pt --model geometry --features 32 \
    --num 4 --output results/viz --ply

# Chosen samples, or an image of my own
./build/visualize --checkpoint results/geometry/model.pt --model geometry --features 32 --indices 10,2500
./build/visualize --checkpoint results/geometry/model.pt --model geometry --features 32 --image photo.jpg --fov 60
```

It writes one directory per image and an `index.html` that shows all figures.

| Figure | What it shows | Models |
|---|---|---|
| `depth.png` | image, ground truth, prediction, absolute error | all |
| `rays.png` | the ray field on the image (principal point, sideways ray component, angle to the optical axis) and the three ray channels | all |
| `ray_scales.png` | the ray map at the four decoder scales | all |
| `top_view.png` | the back-projected scene from above, with the rays of one image row cast from the camera to the predicted and the true surface | all |
| `film.png` | scale and shift of every FiLM layer for the camera of the image | camera-aware |
| `focal_sweep.png`, `film_sweep.png` | the prediction and the FiLM strength when the focal length given to the network changes | camera-aware |
| `attention_spatial.png`, `attention_channel.png` | the attention gates of every block | with attention |
| `correction.png` | size of the per-pixel correction at every decoder scale and the part that depends on the rays | with correction layers |
| `ray_ablation.png` | the prediction with the ray map and with every ray replaced by the optical axis | geometry-aware |

`summary.json` in each directory holds the numbers behind the figures. Section 11 of `documents/algorithms_and_theory.md` defines every quantity.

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
./build/test_visualization                           # back-projection, output files, recording, all figures
./build/test_tensorboard_logger ./runs/logger_test   # logger round trip; needs CAMERA_DEPTH_PYTHON
```

`test_dataloader` needs the dataset and `data/manifests/sunrgbd_split.json`.

## Results

I have not yet run a full-length training with the current code. The numbers below come from short comparison runs made to check that every model family trains and behaves sensibly, and they should be read as a sanity check, not as final results. Numbers produced before the fixes in this branch are not comparable and are no longer quoted.

Setup: 32 base features, 240x320 input, batch size 16, 4 epochs (1,320 steps) on the official training split with augmentation, evaluated on all 5,050 official test images. The three models that contain attention or correction layers were run with two seeds each after I revised those layers (Sections 5.3 and 5.4 of the theory document). The FiLM-only models do not contain those layers, so their runs from before the revision still apply.

| Model (`bench --model`) | Seed | Params (M) | AbsRel | RMSE (m) | δ<1.25 | SILog | AbsRel, median-scaled | Train img/s |
|---|---|---|---|---|---|---|---|---|
| `intrinsics` | 42 | 8.82 | 0.316 | 0.857 | 0.485 | 26.9 | 0.247 | 35.9 |
| `geometry_rays` | 42 | 8.82 | 0.336 | 0.868 | 0.476 | 27.1 | 0.248 | 34.6 |
| `geometry_rays` | 43 | 8.82 | 0.315 | 0.859 | 0.470 | 26.7 | 0.244 | 35.6 |
| `geometry_nopcl` | 42 | 8.88 | 0.379 | 0.905 | 0.462 | 27.7 | 0.242 | 29.9 |
| `geometry_nopcl` | 43 | 8.88 | 0.344 | 0.859 | 0.482 | 26.7 | 0.235 | 30.0 |
| `geometry_noatt` | 42 | 8.90 | 0.328 | 0.857 | 0.476 | 26.7 | 0.240 | 25.2 |
| `geometry_noatt` | 43 | 8.90 | 0.314 | 0.865 | 0.469 | 27.0 | 0.245 | 25.0 |
| `geometry` | 42 | 8.96 | 0.305 | 0.867 | 0.468 | 26.6 | 0.233 | 21.3 |
| `geometry` | 43 | 8.96 | 0.297 | 0.864 | 0.471 | 26.1 | 0.226 | 22.3 |

How I read this:

- Two seeds of the same model differ by 0.01 to 0.035 in AbsRel, so differences of that size between models mean nothing at this training length.
- The full model has the lowest AbsRel and the lowest median-scaled AbsRel in both seeds. Before the revision of the attention and correction layers the same model reached an AbsRel of 0.384 with one seed, the worst of all variants, so the revision removed a real defect. Its margin over the other variants (0.01 to 0.03) is of the size of the seed spread, and RMSE and δ<1.25 do not separate the models at all, so I do not claim that the full model is better, only that it is no longer worse.
- Attention without the correction layers (`geometry_nopcl`) does not help: its AbsRel is the highest in the table in both seeds.
- The attention and correction layers cost throughput: the full model trains at about 22 images per second against 35 for the FiLM-only models.
- Predictions with batch size 1 are identical to batched predictions for every model.
- All models react to the intrinsics they are given: scaling the focal length fed to the network up or down moves the predicted depth in the same direction. The reaction is much weaker than proportional (Section 11.2 of the theory document).

Limits of these numbers: the runs are short, with at most two seeds, and no baseline without intrinsics was included in this comparison. Per-epoch validation uses a subset of the test split, and `train` by default also selects its best checkpoint on the test split (`val_split: "test"`), since SUN RGB-D has no official validation split. Numbers reported from a checkpoint selected that way are optimistic; for a result meant for publication I would hold out part of the training split for selection.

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
│   ├── evaluation/               # evaluate program
│   ├── inference/                # infer program, model and camera options, depth and point cloud writers
│   └── visualization/            # visualize program and the figures of the camera components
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
- F. Wang, M. Jiang, C. Qian, S. Yang, C. Li, H. Zhang, X. Wang, X. Tang. Residual attention network for image classification. *CVPR*, 2017.
- T. Park, M.-Y. Liu, T.-C. Wang, J.-Y. Zhu. Semantic image synthesis with spatially-adaptive normalization. *CVPR*, 2019.
- R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun. Towards robust monocular depth estimation: Mixing datasets for zero-shot cross-dataset transfer. *IEEE TPAMI*, 2022.
- C. Godard, O. Mac Aodha, G. J. Brostow. Unsupervised monocular depth estimation with left-right consistency. *CVPR*, 2017.

The complete list is in `documents/algorithms_and_theory.md`.

## License

MIT, see `LICENSE`.
