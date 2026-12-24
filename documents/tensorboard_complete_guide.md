# TensorBoard Guide

In this guide I explain how TensorBoard logging works in this repository, how I run it, what each plot contains, and how I verified it. All commands are run from the repository root after cloning:

```bash
git clone https://github.com/RyoK3N/Camera-Aware-Monocular-Depth-Estimation.git
cd Camera-Aware-Monocular-Depth-Estimation
```

## Table of Contents

1. [What is covered](#1-what-is-covered)
2. [Design](#2-design)
3. [Setup](#3-setup)
4. [Running](#4-running)
5. [What is logged](#5-what-is-logged)
6. [How I read the plots](#6-how-i-read-the-plots)
7. [Protocol reference](#7-protocol-reference)
8. [Verification](#8-verification)
9. [Troubleshooting](#9-troubleshooting)
10. [References](#10-references)

---

## 1. What is covered

TensorBoard logging is implemented for the `train` executable (`src/training/train_main.cpp`), which trains every model family from a YAML configuration. The training loop itself is in `src/training/depth_engine.h` and is shared with `bench`. `bench`, which I use for quick model comparisons from the command line, runs the same loop without a logger; it writes `train_log.csv` and `results.json` into its output directory instead.

| File | Role |
|---|---|
| `src/training/tensorboard_logger_v2.h` | C++ logger: turns calls into JSON lines and writes them to a pipe |
| `scripts/tensorboard_writer.py` | Python service: reads the JSON lines and writes event files |
| `src/training/depth_engine.h` | Training loop that decides what is logged and when |
| `src/training/train_main.cpp` | Creates the logger and writes the model description and the hyperparameters |
| `scripts/launch_tensorboard.py`, `scripts/start_tensorboard.sh` | Start the TensorBoard server |
| `tests/test_tensorboard_logger.cpp` | Round-trip test of the logger |

---

## 2. Design

LibTorch has no event-file writer. Instead of re-implementing the event format in C++, I start a small Python process that owns a `SummaryWriter` from PyTorch [1], and the trainer talks to it through a pipe. The event files it produces are the summary files of TensorFlow [2] that TensorBoard reads.

```mermaid
sequenceDiagram
    participant T as Trainer (C++)
    participant L as TensorBoardLoggerV2 (C++)
    participant W as tensorboard_writer.py
    participant E as Event files in ./runs
    participant B as TensorBoard server

    T->>L: construct(log_dir)
    L->>W: popen("python tensorboard_writer.py log_dir")
    W->>E: create events.out.tfevents.*
    loop during training
        T->>L: addScalar / addImage / addHistogram / addText
        L->>W: one JSON object per line on stdin
        W->>E: SummaryWriter.add_*, flush
    end
    T->>L: destructor
    L->>W: {"type": "shutdown"}
    W->>E: close
    B-->>E: reads periodically
```

Design choices and their consequences:

- **One JSON object per line.** The protocol is easy to inspect and to replay by hand (Section 8).
- **Images go through a temporary PNG.** The logger writes the tensor to `<log_dir>/temp_<tag>_<step>.png` and sends the path. The writer deletes the file once the image is in the event file. Slashes in the tag are replaced by underscores in the file name.
- **Histograms are subsampled** to at most about 10,000 values before they are sent.
- **The writer flushes after every command**, so plots update within about a second. This costs I/O and is a choice for debugging rather than for throughput.
- **A missing writer does not stop training.** The logger ignores `SIGPIPE`; if the Python process cannot start, training continues without events.

---

## 3. Setup

The writer needs a Python interpreter with `torch` and `tensorboard`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch tensorboard pillow numpy
```

The logger picks the interpreter in this order:

1. the path in the environment variable `CAMERA_DEPTH_PYTHON`,
2. `python` if it is on `PATH`,
3. `python3`.

When I do not activate the environment in the shell that starts training, I set the variable explicitly:

```bash
export CAMERA_DEPTH_PYTHON="$(pwd)/.venv/bin/python"
```

The logger looks for `scripts/tensorboard_writer.py` relative to the current working directory, so I start training from the repository root. If I have to start it from somewhere else, I set `CAMERA_DEPTH_PROJECT_ROOT` to the repository root.

Build the trainer:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build --target train -j
```

---

## 4. Running

Terminal 1, training (TensorBoard logging is on by default):

```bash
./build/train --config configs/train_config_m4pro.yaml
```

Terminal 2, the TensorBoard server:

```bash
tensorboard --logdir=./runs --port=6006
```

Then I open `http://localhost:6006`. To train without TensorBoard:

```bash
./build/train --config configs/train_config_m4pro.yaml --tensorboard=false
```

`scripts/quick_train_m4pro.sh` wraps both steps and opens the monitoring terminals on macOS.

The settings that control logging are read from the YAML config:

| Key | Meaning | Value in `train_config_m4pro.yaml` |
|---|---|---|
| `logging.tensorboard.tensorboard_dir` | Root directory of the event files | `./runs` |
| `experiment.name` | Sub-directory for this run | `baseline_unet_m4pro` |
| `training.log_interval` | Batches between batch-level scalars | 10 |
| `training.val_interval` | Epochs between validation passes | 5 |
| `validation.max_images` | Validation images per pass (0 = whole split) | 0 |
| `logging.tensorboard.log_image_interval` | Epochs between prediction panels (0 = none) | 1 |
| `logging.tensorboard.num_images` | Panels logged each time | 8 |
| `logging.tensorboard.log_histogram_interval` | Epochs between histograms (0 = none) | 0 |

---

## 5. What is logged

```mermaid
flowchart TD
    S[Training starts] --> H[Once: model description as text]
    H --> B[Every log_interval steps:<br/>batch_loss/train, training/gradient_norm]
    B --> EP[End of every epoch:<br/>loss/train, training/learning_rate,<br/>loss_components/*, training/epoch_time_seconds,<br/>training/images_per_second]
    EP --> HI{histogram epoch?}
    HI -- yes --> HG[weights/* and gradients/* histograms]
    HI -- no --> V
    HG --> V{validation epoch?}
    V -- yes --> VM[loss/val, metrics/*, metrics_by_sensor/*]
    V -- no --> IM
    VM --> IM{image epoch?}
    IM -- yes --> PN[predictions/sample_i panels]
    IM -- no --> N{more epochs?}
    PN --> N
    N -- yes --> B
    N -- no --> HP[Once: hyperparameters with the final metrics]
```

| Tag | Tab | Content | Frequency |
|---|---|---|---|
| `batch_loss/train` | Scalars | Combined loss of one batch | every `log_interval` steps |
| `training/gradient_norm` | Scalars | Global gradient norm, measured before clipping | every `log_interval` steps |
| `loss/train` | Scalars | Mean combined loss of the epoch | every epoch |
| `training/learning_rate` | Scalars | Learning rate of the last step of the epoch | every epoch |
| `loss_components/si_loss`, `grad_loss`, `smooth_loss`, `point_loss` | Scalars | Unweighted loss terms, mean over the epoch | every epoch |
| `training/epoch_time_seconds`, `training/images_per_second` | Scalars | Wall time and throughput | every epoch |
| `loss/val` | Scalars | Combined loss on the validation images | every `val_interval` epochs and after the last epoch |
| `metrics/abs_rel`, `sq_rel`, `rmse`, `rmse_log`, `log10`, `d1`, `d2`, `d3`, `silog`, `scale_err_log` | Scalars | Depth metrics on the same images | with `loss/val` |
| `metrics_by_sensor/abs_rel_<sensor>`, `d1_<sensor>` | Scalars | AbsRel and $\delta_1$ per sensor | with `loss/val` |
| `predictions/sample_i` | Images | Panel: RGB, ground truth, prediction, error map | every `log_image_interval` epochs |
| `weights/*`, `gradients/*` | Histograms | Per-parameter distributions | every `log_histogram_interval` epochs |
| `model/architecture` | Text | Model, width, parameter count, input size | once |
| hyperparameters | HParams | Learning rate, batch size, weight decay, width, epochs, with final AbsRel, RMSE and $\delta_1$ | once, at the end |

The definitions of the losses and metrics are in `documents/algorithms_and_theory.md`.

---

## 6. How I read the plots

**`training/gradient_norm`.** I clip the global gradient norm to 1.0 as proposed by Pascanu et al. [3]. The value is logged before clipping, so it shows how large the raw gradient was. Values above 1.0 mean that the step was clipped.

**`loss_components/*`.** These are the unweighted terms averaged over the epoch. Multiplied by the weights of the config they add up to `loss/train`, so they show which term dominates.

**`loss/train` against `loss/val`.** Validation only runs every `val_interval` epochs, so `loss/val` has fewer points. Training images are augmented and validation images are not, so the two curves are not measured on the same distribution.

**`metrics/scale_err_log` against `metrics/abs_rel`.** The scale error is the absolute log ratio of the median prediction to the median ground truth. When AbsRel is high and the scale error is high as well, the network has the structure but not the metric scale, which is the quantity the camera input is supposed to help with.

**`weights/*` and `gradients/*`.** I look for layers whose gradient distribution collapses to zero or whose weights stop changing, following the layer-wise activation and gradient analysis of Glorot and Bengio [4].

**`predictions/sample_i`.** Ground truth and prediction share one colour scale from 0 to the maximum depth of the config, so the panel shows metric scale as well as structure. The error map uses 0 to a quarter of the maximum depth. Pixels without ground truth are black.

---

## 7. Protocol reference

Each command is one JSON object on one line of the writer's standard input.

| `type` | Fields | Used by the trainer |
|---|---|---|
| `scalar` | `tag`, `value`, `step` | yes |
| `scalars` | `main_tag`, `values` (object), `step` | no |
| `image` | `tag`, `step`, and either `path` or `data` + `shape` | yes, with `path` |
| `histogram` | `tag`, `values` (array), `step` | yes |
| `text` | `tag`, `text`, `step` | yes |
| `hparams` | `hparams` (object), `metrics` (object) | yes |
| `pr_curve` | `tag`, `labels`, `predictions`, `step` | no |
| `embedding` | `tag`, `mat`, `metadata`, `step` | no |
| `shutdown` | none | yes, from the destructor |

Examples:

```json
{"type": "scalar", "tag": "loss/train", "value": 0.523, "step": 10}
{"type": "image", "tag": "predictions/sample_0", "path": "runs/exp/temp_predictions_sample_0_3.png", "step": 3}
{"type": "shutdown"}
```

The writer answers every command with `{"status": "success"}` or `{"status": "error", "message": "..."}` on its standard output, which appears in the training console.

C++ usage:

```cpp
#include "training/tensorboard_logger_v2.h"

camera_aware_depth::TensorBoardLoggerV2 logger("./runs/my_experiment");
logger.addScalar("loss/train", 0.523f, epoch);
logger.addImage("predictions/sample_0", image_chw, epoch);   // (C, H, W), values in [0, 1]
logger.addHistogram("weights/conv1", weight_tensor, epoch);
logger.addText("model/architecture", description, 0);
```

---

## 8. Verification

I verified the chain from the C++ call to the event file in two ways.

**Round-trip test.** `tests/test_tensorboard_logger.cpp` sends one command of every type the trainer uses and writes a known image (red increasing from left to right, green from top to bottom).

```bash
cmake --build build --target test_tensorboard_logger
./build/test_tensorboard_logger ./runs/logger_test
```

I then read the event file back:

```python
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ea = EventAccumulator("./runs/logger_test", size_guidance={"images": 0, "histograms": 0, "tensors": 0})
ea.Reload()
print(ea.Tags())
```

The result contains the scalar tag `test/scalar`, the image tag `test/image`, the histogram tag `test/histogram` and the text summary `test/text/text_summary`; the hyperparameter metric is written to a time-stamped sub-directory, which is how `SummaryWriter.add_hparams` stores it. The decoded image has red 0 on the left and 255 on the right, green 0 at the top and 255 at the bottom, and blue 0 everywhere, so channel order and layout survive the pipe.

**Training run.** I ran a debug training on CPU and read the event file back in the same way:

```bash
./build/train --config configs/train_config_m4pro.yaml --experiment baseline_small --debug --device cpu
```

The event file in `./runs/baseline_small` contains every scalar tag of Section 5 (`loss/train`, `loss/val` and `metrics/*` at epochs 1 and 2, `batch_loss/train` and `training/gradient_norm` at step 10, and the per-sensor metrics for all four sensors), the eight image tags `predictions/sample_0` to `predictions/sample_7`, and the text summary `model/architecture`.

This test found two defects that I fixed: images whose tag contains a slash were written to a path that does not exist and were dropped, and the image tensor was handed to OpenCV without being made contiguous after the channel permutation.

---

## 9. Troubleshooting

**Training prints `python: command not found` and no events appear.**
The writer could not start. I set `CAMERA_DEPTH_PYTHON` to an interpreter that has `torch` and `tensorboard` installed (Section 3). Training itself continues.

**`TensorBoard writer script not found`.**
The logger was started from a directory that has no `scripts/tensorboard_writer.py`. I start from the repository root or set `CAMERA_DEPTH_PROJECT_ROOT`.

**`No module named tensorboard` or `No module named torch` in the console.**
The interpreter that was picked does not have the packages. I check with:

```bash
"$CAMERA_DEPTH_PYTHON" -c "import torch, tensorboard; print(tensorboard.__version__)"
```

**TensorBoard fails to import with a protobuf error.**
I hit this with an older TensorBoard build; `scripts/fix_protobuf.sh` pins `protobuf<4` for that case. With the current `tensorboard` release installed as in Section 3 I did not need it.

**The Scalars tab shows only two curves.**
Only `batch_loss/train` and `training/gradient_norm` are written inside an epoch. Everything else appears at the end of the first epoch, and validation metrics at the first multiple of `val_interval`.

**Old runs clutter the plots.**
Each experiment name gets its own sub-directory of `./runs`. I remove the sub-directory of a run I no longer need, or point TensorBoard at a single run with `--logdir=./runs/<experiment name>`.

**Testing the writer on its own.**

```bash
echo '{"type": "scalar", "tag": "test", "value": 1.0, "step": 0}' | python3 scripts/tensorboard_writer.py ./runs/manual_test
```

---

## 10. References

Only peer-reviewed publications are listed.

1. A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, A. Desmaison, A. Köpf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, L. Fang, J. Bai, S. Chintala. PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
2. M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean, M. Devin, S. Ghemawat, G. Irving, M. Isard, M. Kudlur, J. Levenberg, R. Monga, S. Moore, D. G. Murray, B. Steiner, P. Tucker, V. Vasudevan, P. Warden, M. Wicke, Y. Yu, X. Zheng. TensorFlow: A system for large-scale machine learning. *USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2016.
3. R. Pascanu, T. Mikolov, Y. Bengio. On the difficulty of training recurrent neural networks. *International Conference on Machine Learning (ICML)*, 2013.
4. X. Glorot, Y. Bengio. Understanding the difficulty of training deep feedforward neural networks. *International Conference on Artificial Intelligence and Statistics (AISTATS)*, 2010.
