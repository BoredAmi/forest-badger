"""Score an estimated stem list against ground truth.

    python eval/eval_inventory.py --gt trees.csv --est stems.csv --out metrics.json

Ground truth needs columns x_bh, y_bh, dbh (forestgen output); use --gt-x/--gt-y for other
datasets. The estimate needs x, y, dbh (forest_inventory output).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forest_inventory.evaluation import inventory_metrics, load_xy_dbh, metrics_markdown


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--est", type=Path, required=True)
    p.add_argument("--gt-x", default="x_bh")
    p.add_argument("--gt-y", default="y_bh")
    p.add_argument("--gate", type=float, default=0.5)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)

    gxy, gd = load_xy_dbh(args.gt, args.gt_x, args.gt_y)
    exy, ed = load_xy_dbh(args.est, "x", "y")
    m = inventory_metrics(gxy, gd, exy, ed, gate_m=args.gate)
    print(metrics_markdown(m))
    if args.out:
        args.out.write_text(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
