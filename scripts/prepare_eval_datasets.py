#!/usr/bin/env python3
"""Prepare manifests for the bench trainer.

1. SUN RGB-D: adds the official train/test split (allsplit.mat from SUNRGBDtoolbox)
   to the manifest -> data/manifests/sunrgbd_split.json
2. ScanNet (800-image val subset used by Marigold et al.) and DIODE-indoor val are
   converted to the SUN RGB-D on-disk layout (image/, depth/, intrinsics.txt) so the
   same C++ loader reads them -> data/external/<name>/ + data/manifests/<name>.json

Depth PNGs are written with the SUN RGB-D bit rotation (v = d<<3 | d>>13, d in mm)
because the loader decodes every dataset the same way.

Run from the repository root:
    python scripts/prepare_eval_datasets.py sunrgbd --split-mat <allsplit.mat>
    python scripts/prepare_eval_datasets.py scannet --src <dir with sceneXXXX_YY/>
    python scripts/prepare_eval_datasets.py diode   --src <dir with val/indoors/>
"""
import argparse
import glob
import json
import os
import shutil

import cv2
import numpy as np


def encode_sun_depth(depth_m):
    d = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
    return ((d << 3) | (d >> 13)).astype(np.uint16)


def write_sample(dst, rgb_src, depth_m, K, rgb_img=None):
    os.makedirs(os.path.join(dst, "image"), exist_ok=True)
    os.makedirs(os.path.join(dst, "depth"), exist_ok=True)
    if rgb_img is None:
        shutil.copy(rgb_src, os.path.join(dst, "image", "img.jpg"))
    else:
        cv2.imwrite(os.path.join(dst, "image", "img.jpg"), rgb_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(dst, "depth", "depth.png"), encode_sun_depth(depth_m))
    with open(os.path.join(dst, "intrinsics.txt"), "w") as f:
        f.write(" ".join(f"{v:.6f}" for v in np.asarray(K).reshape(-1)) + "\n")


def entry(path, sensor, wh):
    return {"path": path, "sensor_type": sensor, "valid": True, "split": "test",
            "rgb_resolution": list(wh), "depth_resolution": list(wh)}


def do_sunrgbd(args):
    import scipy.io as sio
    m = sio.loadmat(args.split_mat)
    prefix = "/n/fs/sun3d/data/SUNRGBD/"
    split = {}
    for name, key in (("train", "alltrain"), ("test", "alltest")):
        for p in m[key][0]:
            split[str(p[0]).replace(prefix, "").rstrip("/")] = name
    man = json.load(open(args.manifest))
    missing = 0
    for im in man["images"]:
        rel = im["path"].replace("./data/sunrgbd/", "").rstrip("/")
        if rel in split:
            im["split"] = split[rel]
        else:
            im["valid"] = False
            missing += 1
    os.makedirs("data/manifests", exist_ok=True)
    json.dump(man, open("data/manifests/sunrgbd_split.json", "w"))
    counts = {}
    for im in man["images"]:
        if im["valid"]:
            k = (im["split"], im["sensor_type"])
            counts[k] = counts.get(k, 0) + 1
    print("unmatched:", missing, "| counts:", dict(sorted(counts.items())))


def do_scannet(args):
    # Colour frames in this subset are already resized to the 640x480 depth frame.
    # ScanNet per-scene intrinsics are not shipped with it; nominal depth-camera values.
    K = [577.870605, 0, 319.5, 0, 577.870605, 239.5, 0, 0, 1]
    images = []
    for color in sorted(glob.glob(os.path.join(args.src, "scene*", "color", "*.jpg"))):
        scene = color.split(os.sep)[-3]
        frame = os.path.splitext(os.path.basename(color))[0]
        depth = cv2.imread(os.path.join(args.src, scene, "depth", frame + ".png"), cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        dst = f"./data/external/scannet/{scene}_{frame}"
        write_sample(dst, color, depth.astype(np.float32) / 1000.0, K)
        images.append(entry(dst, "scannet", (640, 480)))
    os.makedirs("data/manifests", exist_ok=True)
    json.dump({"dataset": "ScanNet val (800 subset)", "images": images}, open("data/manifests/scannet.json", "w"))
    print("scannet:", len(images))


def do_diode(args):
    # DIODE: 1024x768, fx = fy = 886.81, principal point at the image centre.
    K = [886.81, 0, 512.0, 0, 886.81, 384.0, 0, 0, 1]
    images = []
    for png in sorted(glob.glob(os.path.join(args.src, "**", "indoors", "**", "*.png"), recursive=True)):
        base = png[:-4]
        if not os.path.exists(base + "_depth.npy"):
            continue
        depth = np.load(base + "_depth.npy").squeeze().astype(np.float32)
        mask = np.load(base + "_depth_mask.npy").squeeze() > 0
        depth[~mask] = 0.0
        name = os.path.basename(base)
        dst = f"./data/external/diode_indoor/{name}"
        write_sample(dst, None, depth, K, rgb_img=cv2.imread(png))
        images.append(entry(dst, "diode", (1024, 768)))
    os.makedirs("data/manifests", exist_ok=True)
    json.dump({"dataset": "DIODE indoor val", "images": images}, open("data/manifests/diode_indoor.json", "w"))
    print("diode indoor:", len(images))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["sunrgbd", "scannet", "diode"])
    ap.add_argument("--src", default="")
    ap.add_argument("--split-mat", default="")
    ap.add_argument("--manifest", default="data/sunrgbd_manifest.json")
    a = ap.parse_args()
    {"sunrgbd": do_sunrgbd, "scannet": do_scannet, "diode": do_diode}[a.dataset](a)
