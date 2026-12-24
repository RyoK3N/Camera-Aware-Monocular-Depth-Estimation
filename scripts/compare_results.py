#!/usr/bin/env python3
"""Compare evaluation runs written by `evaluate`.

Usage:
    python3 scripts/compare_results.py results/eval_a results/eval_b [...] [--set test] [--metric abs_rel]

Each argument is an output directory of `evaluate` (it must contain results.json
and per_image_<set>.csv). The first directory is the reference. The script
prints the metric tables in Markdown and, for every other run, the mean
per-image difference to the reference with a 95 % confidence interval from a
paired bootstrap over the test images (Efron, 1979).

The interval describes the uncertainty from the finite test set only. It does
not include the variation between training runs with different random seeds,
which has to be measured by training several seeds.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

COLUMNS = [
    ("abs_rel", "AbsRel", 3),
    ("rmse", "RMSE (m)", 3),
    ("log10", "log10", 3),
    ("d1", "d<1.25", 3),
    ("d2", "d<1.25^2", 3),
    ("d3", "d<1.25^3", 3),
    ("silog", "SILog", 2),
    ("abs_rel_medscaled", "AbsRel (median-scaled)", 3),
]
LOWER_IS_BETTER = {"abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog", "abs_rel_medscaled", "scale_err_log"}


def load_run(directory, set_name):
    with open(os.path.join(directory, "results.json")) as f:
        results = json.load(f)
    sets = results["eval"]
    if set_name is None:
        set_name = next(iter(sets))
    if set_name not in sets:
        sys.exit(f"{directory}: no evaluation set '{set_name}' (available: {', '.join(sets)})")
    per_image = {}
    path = os.path.join(directory, f"per_image_{set_name}.csv")
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                per_image[int(row["index"])] = row
    return {"dir": directory, "name": os.path.basename(os.path.normpath(directory)),
            "model": results.get("model", "?"), "groups": sets[set_name], "per_image": per_image,
            "set": set_name}


def table(runs, group):
    lines = ["| Run | Model | Images | " + " | ".join(c[1] for c in COLUMNS) + " |",
             "|---|---|---|" + "---|" * len(COLUMNS)]
    for r in runs:
        g = r["groups"].get(group)
        if g is None:
            continue
        cells = [f"{g[key]:.{digits}f}" for key, _, digits in COLUMNS]
        lines.append(f"| {r['name']} | {r['model']} | {g['n']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_bootstrap(reference, other, metric, resamples, seed):
    common = sorted(set(reference["per_image"]) & set(other["per_image"]))
    if not common:
        return None
    a = np.array([float(reference["per_image"][i][metric]) for i in common])
    b = np.array([float(other["per_image"][i][metric]) for i in common])
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return len(common), diff.mean(), lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="output directories of evaluate; the first is the reference")
    parser.add_argument("--set", default=None, help="evaluation set (default: the first one in results.json)")
    parser.add_argument("--metric", default="abs_rel", help="per-image metric for the paired comparison")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs = [load_run(d, args.set) for d in args.runs]
    groups = ["all"] + sorted(g for g in runs[0]["groups"] if g != "all")
    for group in groups:
        print(f"\n### {runs[0]['set']} / {group}\n")
        print(table(runs, group))

    if len(runs) > 1:
        better = "lower" if args.metric in LOWER_IS_BETTER else "higher"
        print(f"\n### Paired difference in `{args.metric}` to `{runs[0]['name']}` ({better} is better)\n")
        print("| Run | Images | Mean difference | 95 % interval | Interval excludes 0 |")
        print("|---|---|---|---|---|")
        for r in runs[1:]:
            result = paired_bootstrap(runs[0], r, args.metric, args.resamples, args.seed)
            if result is None:
                print(f"| {r['name']} | 0 | no per-image metrics in common | | |")
                continue
            n, mean, lo, hi = result
            print(f"| {r['name']} | {n} | {mean:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                  f"{'yes' if lo > 0 or hi < 0 else 'no'} |")
        print("\nThe interval covers the sampling of test images only, not the variation between training seeds.")


if __name__ == "__main__":
    main()
