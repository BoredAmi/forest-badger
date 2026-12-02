"""Write a forestgen plot to USD next to its ground truth (trees.csv, scene.json, scene.usd).

    python hb_sim/scripts/export_forest_usd.py --seed 1 --density 500
    python hb_sim/scripts/export_forest_usd.py --forest experiments/results/m0/forest_s1_d200

The USD holds geometry, colors and colliders only (no robot, lights or sensors); open it in Isaac Sim
or reference it from another stage. Run inside the Isaac env.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--forest", type=Path, help="existing forestgen dir; generated from --seed/--density if omitted")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--density", type=float, default=500.0)
parser.add_argument("--size", type=float, default=50.0)
parser.add_argument("--saplings-per-ha", type=float, default=0.0, help="leafy regrowth clutter when generating (M4 follow-up)")
parser.add_argument("--branches-per-tree", type=float, default=0.0, help="low dead branches per stem when generating")
parser.add_argument("--out", type=Path, default=REPO / "experiments" / "results" / "forests")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdGeom  # noqa: E402

from forestgen import Forest, ForestConfig, generate_forest  # noqa: E402
from hb_sim.forest_scene import build_forest  # noqa: E402


def main() -> None:
    if args.forest:
        out, forest = args.forest, Forest.load(args.forest)
    else:
        forest = generate_forest(ForestConfig(seed=args.seed, density_per_ha=args.density, size_x=args.size, size_y=args.size,
                                 saplings_per_ha=args.saplings_per_ha, branches_per_tree=args.branches_per_tree))
        out = args.out / f"forest_s{args.seed}_d{int(args.density)}"
        forest.save(out)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    t0 = time.perf_counter()
    stats = build_forest(stage, forest, root="/forest")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/forest"))
    path = out / "scene.usd"
    stage.Export(str(path))
    stats.update(seconds=round(time.perf_counter() - t0, 2), bytes=path.stat().st_size,
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()[:16])  # fmt: skip
    print(f"[export] {path} {json.dumps(stats)}")


if __name__ == "__main__":
    main()
    app.close(wait_for_replicator=False, skip_cleanup=True)
