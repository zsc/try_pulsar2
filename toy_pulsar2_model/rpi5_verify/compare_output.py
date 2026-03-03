#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path


def _read_f32(path: Path) -> list[float]:
    data = path.read_bytes()
    if len(data) % 4 != 0:
        raise ValueError(f"{path}: size {len(data)} is not a multiple of 4 bytes")
    count = len(data) // 4
    return list(struct.unpack("<" + "f" * count, data))


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = 0.0
    left_norm_sq = 0.0
    right_norm_sq = 0.0
    for left_value, right_value in zip(left, right, strict=False):
        dot += left_value * right_value
        left_norm_sq += left_value * left_value
        right_norm_sq += right_value * right_value
    return dot / (math.sqrt(left_norm_sq) * math.sqrt(right_norm_sq) + 1e-12)


def _argmax(values: list[float]) -> tuple[int, float]:
    best_index = 0
    best_value = values[0]
    for index, value in enumerate(values):
        if value > best_value:
            best_index = index
            best_value = value
    return best_index, best_value


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two float32 .bin outputs")
    parser.add_argument("--golden", required=True, type=Path, help="golden output.bin")
    parser.add_argument("--test", required=True, type=Path, help="test output.bin")
    args = parser.parse_args()

    golden = _read_f32(args.golden)
    test = _read_f32(args.test)
    if len(golden) != len(test):
        raise SystemExit(f"length mismatch: golden={len(golden)} test={len(test)}")

    abs_diffs = [abs(a - b) for a, b in zip(golden, test, strict=True)]
    max_abs_diff = max(abs_diffs) if abs_diffs else 0.0
    mean_abs_diff = (sum(abs_diffs) / len(abs_diffs)) if abs_diffs else 0.0
    cosine = _cosine_similarity(golden, test) if abs_diffs else 1.0

    golden_top1 = _argmax(golden) if golden else (0, 0.0)
    test_top1 = _argmax(test) if test else (0, 0.0)

    print(f"golden: {args.golden}")
    print(f"test:   {args.test}")
    print(f"count: {len(golden)} float32")
    print(f"max_abs_diff:  {max_abs_diff:.8g}")
    print(f"mean_abs_diff: {mean_abs_diff:.8g}")
    print(f"cosine_sim:    {cosine:.10f}")
    print(f"top1_golden:   idx={golden_top1[0]} val={golden_top1[1]:.8g}")
    print(f"top1_test:     idx={test_top1[0]} val={test_top1[1]:.8g}")


if __name__ == "__main__":
    main()

