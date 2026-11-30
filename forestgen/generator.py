"""Seeded generation of a forest plot and its ground truth.

Conventions (shared by every downstream tool):
- World frame: x/y in metres in the plot plane, z up. Plot spans [0, size_x] x [0, size_y].
- DBH is measured 1.3 m above the stem base (z_base = terrain height at the base).
- For an elliptical stem, DBH = a + b (sum of semi-axes = mean diameter).
- (x_bh, y_bh) is the stem centre at breast height; this is what inventory is scored on.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from .terrain import Terrain

BREAST_HEIGHT = 1.3  # m
TAPER_PER_M = 0.012  # relative radius loss per metre above breast height
BUTTRESS_GAIN = 0.4  # relative radius gain at the root collar
BUTTRESS_DECAY = 0.3  # m


@dataclass
class ForestConfig:
    seed: int = 0
    size_x: float = 50.0
    size_y: float = 50.0
    density_per_ha: float = 500.0
    min_spacing: float = 1.5
    dbh_mean: float = 0.28
    dbh_std: float = 0.10
    dbh_min: float = 0.07
    dbh_max: float = 0.80
    slope_deg: float = 5.0
    slope_azimuth_deg: float = 0.0
    terrain_roughness: float = 0.3
    max_lean_deg: float = 6.0
    max_ellipticity: float = 0.15
    logs_per_ha: float = 40.0
    shrubs_per_ha: float = 300.0


@dataclass
class Tree:
    tree_id: int
    x: float
    y: float
    z_base: float
    dbh: float
    height: float
    lean_deg: float
    lean_azimuth_deg: float
    ellipticity: float
    ellipse_angle_deg: float
    x_bh: float = 0.0
    y_bh: float = 0.0


@dataclass
class Log:
    x: float
    y: float
    length: float
    diameter: float
    yaw_deg: float


@dataclass
class Shrub:
    x: float
    y: float
    radius: float
    height: float


@dataclass
class Forest:
    config: ForestConfig
    terrain: Terrain
    trees: list[Tree] = field(default_factory=list)
    logs: list[Log] = field(default_factory=list)
    shrubs: list[Shrub] = field(default_factory=list)

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "trees.csv", "w", newline="") as f:
            names = [fl.name for fl in fields(Tree)]
            w = csv.DictWriter(f, fieldnames=names)
            w.writeheader()
            for t in self.trees:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(t).items()})
        scene = {
            "config": asdict(self.config),
            "terrain": asdict(self.terrain),
            "logs": [asdict(lg) for lg in self.logs],
            "shrubs": [asdict(s) for s in self.shrubs],
        }
        (out / "scene.json").write_text(json.dumps(scene, indent=2))

    @classmethod
    def load(cls, out_dir: str | Path) -> "Forest":
        out = Path(out_dir)
        scene = json.loads((out / "scene.json").read_text())
        trees = []
        with open(out / "trees.csv") as f:
            for row in csv.DictReader(f):
                trees.append(Tree(**{k: (int(v) if k == "tree_id" else float(v)) for k, v in row.items()}))
        return cls(
            config=ForestConfig(**scene["config"]),
            terrain=Terrain(**scene["terrain"]),
            trees=trees,
            logs=[Log(**d) for d in scene["logs"]],
            shrubs=[Shrub(**d) for d in scene["shrubs"]],
        )


def _lean_offset(tree: Tree, h) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(h, dtype=float)
    d = h * np.tan(np.deg2rad(tree.lean_deg))
    az = np.deg2rad(tree.lean_azimuth_deg)
    return d * np.cos(az), d * np.sin(az)


def stem_center(tree: Tree, h) -> tuple[np.ndarray, np.ndarray]:
    """Stem axis xy at height h above the base."""
    dx, dy = _lean_offset(tree, h)
    return tree.x + dx, tree.y + dy


def _profile(h) -> np.ndarray:
    """Radius scale vs height; exactly 1 at breast height."""
    h = np.asarray(h, dtype=float)
    taper = 1.0 - TAPER_PER_M * (h - BREAST_HEIGHT)
    buttress = (1.0 + BUTTRESS_GAIN * np.exp(-h / BUTTRESS_DECAY)) / (
        1.0 + BUTTRESS_GAIN * np.exp(-BREAST_HEIGHT / BUTTRESS_DECAY)
    )
    return np.clip(taper, 0.05, None) * buttress


def stem_semi_axes(tree: Tree, h) -> tuple[np.ndarray, np.ndarray]:
    """Semi-axes (a, b) of the horizontal stem cross-section at height h; a + b = DBH at 1.3 m."""
    r = 0.5 * tree.dbh * _profile(h)
    e = tree.ellipticity
    return r * (1.0 + e / 2.0), r * (1.0 - e / 2.0)


def _sample_dbh(rng: np.random.Generator, cfg: ForestConfig) -> float:
    s2 = np.log(1.0 + (cfg.dbh_std / cfg.dbh_mean) ** 2)
    mu = np.log(cfg.dbh_mean) - s2 / 2.0
    for _ in range(1000):
        d = rng.lognormal(mu, np.sqrt(s2))
        if cfg.dbh_min <= d <= cfg.dbh_max:
            return float(d)
    return float(np.clip(d, cfg.dbh_min, cfg.dbh_max))


def _height_from_dbh(rng: np.random.Generator, dbh: float) -> float:
    """Näslund height–diameter curve with +-10 % noise."""
    d_cm = dbh * 100.0
    h = BREAST_HEIGHT + d_cm**2 / (1.5 + 0.22 * d_cm) ** 2
    return float(h * rng.uniform(0.9, 1.1))


def generate_forest(cfg: ForestConfig) -> Forest:
    rng = np.random.default_rng(cfg.seed)
    terrain = Terrain.random(rng, cfg.slope_deg, cfg.slope_azimuth_deg, cfg.terrain_roughness)
    area_ha = cfg.size_x * cfg.size_y / 1e4

    n_target = int(round(cfg.density_per_ha * area_ha))
    xy: list[tuple[float, float]] = []
    attempts = 0
    while len(xy) < n_target and attempts < 200 * max(n_target, 1):
        attempts += 1
        p = rng.uniform([0.0, 0.0], [cfg.size_x, cfg.size_y])
        if xy and np.min(np.hypot(*(np.asarray(xy) - p).T)) < cfg.min_spacing:
            continue
        xy.append((float(p[0]), float(p[1])))

    trees = []
    for i, (x, y) in enumerate(xy):
        dbh = _sample_dbh(rng, cfg)
        t = Tree(
            tree_id=i,
            x=x,
            y=y,
            z_base=float(terrain.height(x, y)),
            dbh=dbh,
            height=_height_from_dbh(rng, dbh),
            lean_deg=float(rng.uniform(0.0, cfg.max_lean_deg)),
            lean_azimuth_deg=float(rng.uniform(0.0, 360.0)),
            ellipticity=float(rng.uniform(0.0, cfg.max_ellipticity)),
            ellipse_angle_deg=float(rng.uniform(0.0, 180.0)),
        )
        bx, by = stem_center(t, BREAST_HEIGHT)
        t.x_bh, t.y_bh = float(bx), float(by)
        trees.append(t)

    logs = [
        Log(
            x=float(rng.uniform(0, cfg.size_x)),
            y=float(rng.uniform(0, cfg.size_y)),
            length=float(rng.uniform(2.0, 8.0)),
            diameter=float(rng.uniform(0.1, 0.4)),
            yaw_deg=float(rng.uniform(0.0, 180.0)),
        )
        for _ in range(int(round(cfg.logs_per_ha * area_ha)))
    ]
    shrubs = [
        Shrub(
            x=float(rng.uniform(0, cfg.size_x)),
            y=float(rng.uniform(0, cfg.size_y)),
            radius=float(rng.uniform(0.3, 1.0)),
            height=float(rng.uniform(0.5, 1.8)),
        )
        for _ in range(int(round(cfg.shrubs_per_ha * area_ha)))
    ]
    return Forest(config=cfg, terrain=terrain, trees=trees, logs=logs, shrubs=shrubs)
