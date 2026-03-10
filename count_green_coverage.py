#!/usr/bin/env python3
"""
Count images whose green coverage is above a threshold.
这个是计算数据集中绿地覆盖率的脚本，可以用来统计满足条件的图像数量和比例。
Example:
    python count_green_coverage.py \
        --dataset /path/to/dataset \
        --threshold 50


Scanned images: 40000
Excluded directories: gt
Threshold: green >= 50.00%
Matched images: 39258
Matched ratio: 98.15%
(base) root@autodl-container-6c0a47a489-f3200576:~/dfs/flickCD# 
(base) root@autodl-container-6c0a47a489-f3200576:~/dfs/flickCD# /root/miniconda3/envs/FlickCD/bin/python count_green_coverage.py --dataset /root/dfs/flickCD/dataset/CDD/CDD --threshold 50 --lower-hsv 25 20 20 --upper-hsv 95 255 255
Scanned images: 31996
Excluded directories: gt
Threshold: green >= 50.00%
Matched images: 13923
Matched ratio: 43.51%
(base) root@autodl-container-6c0a47a489-f3200576:~/dfs/flickCD# /root/miniconda3/envs/FlickCD/bin/python count_green_coverage.py --dataset /root/dfs/flickCD/datasets/LEVIR-CD+ --threshold 50 --lower-hsv 25 20 20 --upper-hsv 95 255 255
Scanned images: 42656
Excluded directories: gt
Threshold: green >= 50.00%
Matched images: 20456
Matched ratio: 47.96%

计算完成（路径：/root/dfs/flickCD/dataset/LEVIR-CD+，已排除 GT）：
Scanned images: 1970
Excluded directories: gt
Threshold: green >= 50.00%
Matched images: 917
Matched ratio: 46.55%
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


DEFAULT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_EXCLUDE_DIRS = {"gt"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traverse a dataset and count images with green coverage >= threshold."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Dataset root folder (images will be searched recursively).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=50.0,
        help="Coverage threshold in percent. Default: 50",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=",".join(sorted(DEFAULT_EXTENSIONS)),
        help="Comma-separated image extensions. Default: common image formats.",
    )
    parser.add_argument(
        "--exclude-dirs",
        type=str,
        default=",".join(sorted(DEFAULT_EXCLUDE_DIRS)),
        help="Comma-separated directory names to skip recursively (case-insensitive). Default: GT",
    )
    parser.add_argument(
        "--lower-hsv",
        type=int,
        nargs=3,
        default=[35, 40, 40],
        metavar=("H", "S", "V"),
        help="Lower HSV bound for green. Default: 35 40 40",
    )
    parser.add_argument(
        "--upper-hsv",
        type=int,
        nargs=3,
        default=[90, 255, 255],
        metavar=("H", "S", "V"),
        help="Upper HSV bound for green. Default: 90 255 255",
    )
    parser.add_argument(
        "--print-matched",
        action="store_true",
        help="Print matched image paths and their coverage.",
    )
    return parser.parse_args()


def iter_images(root: Path, extensions: set[str], exclude_dirs: set[str]) -> Iterable[Path]:
    for path in root.rglob("*"):
        if any(part.lower() in exclude_dirs for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in extensions:
            yield path


def green_coverage_percent(
    image_bgr: np.ndarray,
    lower_hsv: tuple[int, int, int],
    upper_hsv: tuple[int, int, int],
) -> float:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower_hsv, dtype=np.uint8), np.array(upper_hsv, dtype=np.uint8))
    green_pixels = int(np.count_nonzero(mask))
    total_pixels = image_bgr.shape[0] * image_bgr.shape[1]
    if total_pixels == 0:
        return 0.0
    return (green_pixels / total_pixels) * 100.0


def main() -> None:
    args = parse_args()

    dataset = args.dataset
    if not dataset.exists() or not dataset.is_dir():
        raise SystemExit(f"Invalid dataset path: {dataset}")

    extensions = {ext.strip().lower() for ext in args.extensions.split(",") if ext.strip()}
    extensions = {ext if ext.startswith(".") else f".{ext}" for ext in extensions}
    exclude_dirs = {name.strip().lower() for name in args.exclude_dirs.split(",") if name.strip()}

    lower_hsv = tuple(args.lower_hsv)
    upper_hsv = tuple(args.upper_hsv)

    total = 0
    matched = 0

    for img_path in iter_images(dataset, extensions, exclude_dirs):
        total += 1
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            continue

        coverage = green_coverage_percent(image, lower_hsv, upper_hsv)
        if coverage >= args.threshold:
            matched += 1
            if args.print_matched:
                print(f"[MATCH] {img_path} -> green={coverage:.2f}%")

    ratio = 0.0 if total == 0 else (matched / total) * 100.0
    print(f"Scanned images: {total}")
    if exclude_dirs:
        print(f"Excluded directories: {', '.join(sorted(exclude_dirs))}")
    print(f"Threshold: green >= {args.threshold:.2f}%")
    print(f"Matched images: {matched}")
    print(f"Matched ratio: {ratio:.2f}%")


if __name__ == "__main__":
    main()
