#!/bin/bash
# Evaluate a checkpoint and draw the figures of its camera components.
#
# Usage:
#   scripts/analyse_checkpoint.sh <output directory> <model options>
#
# The model options are the ones `evaluate` and `visualize` share, for example
#   scripts/analyse_checkpoint.sh results/analysis_geometry \
#       --checkpoint results/geometry/model.pt --model geometry --features 32
#   scripts/analyse_checkpoint.sh results/analysis_baseline \
#       --checkpoint checkpoints/baseline_unet/best.pt --config configs/train_config.yaml
#
# Environment variables:
#   BUILD_DIR     directory with the programs          (default: build)
#   MAX_IMAGES    evaluate a subset of this many images (default: 0 = all)
#   NUM_FIGURES   number of images to visualise         (default: 4)
#   DIAGNOSTICS   0 skips the camera diagnostics        (default: 1)
#
# Output:
#   <output directory>/eval      results.json, metrics.csv, report.md, per-image metrics, panels
#   <output directory>/figures   index.html and one directory of figures per image

set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

OUT="$1"
shift

BUILD_DIR="${BUILD_DIR:-build}"
MAX_IMAGES="${MAX_IMAGES:-0}"
NUM_FIGURES="${NUM_FIGURES:-4}"
DIAGNOSTICS="${DIAGNOSTICS:-1}"

for program in evaluate visualize; do
    if [ ! -x "$BUILD_DIR/$program" ]; then
        echo "Error: $BUILD_DIR/$program not found. Build the project first (see README.md)." >&2
        exit 1
    fi
done

EVAL_OPTIONS=(--output "$OUT/eval" --max-images "$MAX_IMAGES")
if [ "$DIAGNOSTICS" = "0" ]; then
    EVAL_OPTIONS+=(--no-diagnostics)
fi

echo "== Evaluation =="
"$BUILD_DIR/evaluate" "$@" "${EVAL_OPTIONS[@]}"

echo
echo "== Figures =="
"$BUILD_DIR/visualize" "$@" --num "$NUM_FIGURES" --output "$OUT/figures"

echo
echo "Report:  $OUT/eval/report.md"
echo "Figures: $OUT/figures/index.html"
