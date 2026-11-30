"""CLI: python -m forestgen --seed 1 --density 500 --out experiments/results/seed1 [--scan]"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np

from .generator import ForestConfig, generate_forest
from .synthetic_scan import ScanConfig, simulate_scan


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Generate a procedural forest plot with ground truth.")
    for f in fields(ForestConfig):
        flag = "--" + f.name.replace("_", "-")
        p.add_argument(flag, type=type(f.default), default=f.default)
    p.add_argument("--density", dest="density_per_ha", type=float, help="alias for --density-per-ha")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--scan", action="store_true", help="also write cloud.npy from the geometric scan proxy")
    p.add_argument("--range-noise", type=float, default=ScanConfig.range_noise)
    args = p.parse_args(argv)

    cfg = ForestConfig(**{f.name: getattr(args, f.name) for f in fields(ForestConfig)})
    forest = generate_forest(cfg)
    forest.save(args.out)
    print(f"{len(forest.trees)} trees, {len(forest.logs)} logs, {len(forest.shrubs)} shrubs -> {args.out}")
    if args.scan:
        cloud = simulate_scan(forest, ScanConfig(seed=cfg.seed, range_noise=args.range_noise))
        np.save(args.out / "cloud.npy", cloud)
        print(f"cloud.npy: {len(cloud)} points")


if __name__ == "__main__":
    main()
