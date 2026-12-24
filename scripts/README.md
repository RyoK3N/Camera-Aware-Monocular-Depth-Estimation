# Scripts

These are the helper scripts of the repository. I run all of them from the repository root. The programs of the repository (`train`, `evaluate`, `bench`, `infer`, `visualize`) are described in the main `README.md`.

## Overview

| Script | Purpose |
|---|---|
| `setup_environment.sh` | Checks that the build dependencies are installed and prints how to install the missing ones |
| `download_sunrgbd.sh` | Guides through the download of SUN RGB-D and creates `data/sunrgbd/` |
| `validate_sunrgbd.cpp` | Source of the `validate_sunrgbd` program, which checks the dataset files and writes the manifest |
| `prepare_eval_datasets.py` | Adds the official train/test split to the manifest; converts ScanNet and DIODE indoor frames to the SUN RGB-D layout |
| `analyse_checkpoint.sh` | Runs `evaluate` and `visualize` for one checkpoint and collects the report and the figures in one directory |
| `compare_results.py` | Compares output directories of `evaluate`: metric tables per sensor and a paired bootstrap interval of the per-image difference to the first run |
| `train.sh` | Starts `train` for one experiment of a configuration, after checking that the build and the configuration exist |
| `train_with_monitoring.sh` | Starts TensorBoard and a log monitor in new terminal windows, then runs `train` |
| `quick_train_m4pro.sh`, `quick_train_production.sh` | `train_with_monitoring.sh` with `configs/train_config_m4pro.yaml` or `configs/train_config_production.yaml` |
| `tensorboard_writer.py` | Python service that the C++ logger starts; turns JSON lines into TensorBoard event files |
| `launch_tensorboard.py`, `start_tensorboard.sh` | Start the TensorBoard server and open the browser |
| `monitor_training.py`, `watch_training.sh` | Follow `logs/training.log` in a terminal |
| `fix_protobuf.sh` | Pins `protobuf<4` for TensorBoard builds that fail to import with a protobuf error |

## Data preparation

```bash
bash scripts/download_sunrgbd.sh

./build/validate_sunrgbd ./data/sunrgbd ./data/sunrgbd_manifest.json

python scripts/prepare_eval_datasets.py sunrgbd --split-mat /path/to/SUNRGBDtoolbox/traintestSUNRGBD/allsplit.mat
python scripts/prepare_eval_datasets.py scannet --src /path/to/scannet/val
python scripts/prepare_eval_datasets.py diode   --src /path/to/diode
```

`prepare_eval_datasets.py` needs `numpy`, `scipy` and `pillow`. The `sunrgbd` command writes `data/manifests/sunrgbd_split.json`, which is the manifest named in every configuration. The other two commands write the converted frames to `data/external/<name>/` and a manifest to `data/manifests/<name>.json`. Depth is stored with the bit rotation of SUN RGB-D, because the loader decodes every dataset in the same way.

## Training

`train.sh` takes the name of an entry of the `experiments` section of the configuration. Without a name it uses the settings of the file as they are.

```bash
./scripts/train.sh                                   # base settings of configs/train_config.yaml
./scripts/train.sh intrinsics_only                   # a named experiment
./scripts/train.sh geometry_aware_full --config configs/train_config_m4pro.yaml
./scripts/train.sh intrinsics_only --debug           # two epochs on about a hundred images
./scripts/train.sh --resume checkpoints/baseline_unet/last.pt
```

The script prints the command and asks for confirmation before it starts.

`train_with_monitoring.sh` takes the configuration file and the TensorBoard port:

```bash
./scripts/train_with_monitoring.sh configs/train_config_m4pro.yaml 6006
```

It opens TensorBoard and, if I confirm, the log monitor in new terminal windows (Terminal on macOS; gnome-terminal, xterm or konsole on Linux), and then runs `train` in the current terminal. The console output of the training is also written to `logs/training.log`, which is the file the monitor follows.

The new windows start Python as `python`, or as the interpreter in `CAMERA_DEPTH_PYTHON` if that variable is set. The interpreter needs `torch` and `tensorboard`:

```bash
export CAMERA_DEPTH_PYTHON=/path/to/python/with/torch/and/tensorboard
```

## TensorBoard

```bash
./scripts/start_tensorboard.sh 6006 ./runs
python scripts/launch_tensorboard.py --port 6006 --logdir ./runs --no-browser
```

`tensorboard_writer.py` is not started by hand during training; the C++ logger starts it. Its protocol and a way to test it on its own are described in `documents/tensorboard_complete_guide.md`.

## Monitoring

```bash
./scripts/watch_training.sh                          # follows logs/training.log
python scripts/monitor_training.py --dashboard --refresh 5
python scripts/monitor_training.py --log logs/training.log --metrics logs/baseline_unet_m4pro/metrics.csv
```

`logs/training.log` exists only for runs started through `train_with_monitoring.sh`. For a run started directly I write it myself:

```bash
./build/train --config configs/train_config_m4pro.yaml 2>&1 | tee logs/training.log
```

The per-epoch metrics of every run are in `logs/<experiment>/metrics.csv`, whichever way it was started.

## What I have and have not run

I ran `prepare_eval_datasets.py`, `tensorboard_writer.py`, `compare_results.py`, `analyse_checkpoint.sh` and the `validate_sunrgbd` program end to end. For the launch helpers I checked the shell syntax and that the commands they build match the options of the current programs; I have not exercised the code that opens new terminal windows on Linux.
