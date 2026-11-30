"""CLI: python -m forest_inventory cloud.npy --out stems.csv"""

from __future__ import annotations

import argparse
import time
from dataclasses import fields
from pathlib import Path

from .io import load_points
from .pipeline import InventoryConfig, run_inventory, save_stems


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Detect stems and estimate DBH from a point cloud.")
    p.add_argument("cloud", type=Path)
    p.add_argument("--out", type=Path, required=True)
    for f in fields(InventoryConfig):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = p.parse_args(argv)

    cfg = InventoryConfig(**{f.name: getattr(args, f.name) for f in fields(InventoryConfig)})
    pts = load_points(args.cloud)
    t0 = time.perf_counter()
    stems = run_inventory(pts, cfg)
    dt = time.perf_counter() - t0
    save_stems(stems, args.out)
    print(f"{len(pts)} points -> {len(stems)} stems in {dt:.2f} s -> {args.out}")


if __name__ == "__main__":
    main()
