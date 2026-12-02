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
    # M1 additions. Each draws from its own RNG stream (seed, k), so stems/logs/shrubs for a seed
    # are identical with or without them.
    microrelief_amp: float = 0.04  # m, short-wavelength (1-3 m) ground bumps; stream k=3
    max_roots_per_tree: int = 6  # surface roots (obstacles for the robot); stream k=1; 0 disables
    bark_noise_std: float = 0.003  # m, radial bark roughness on stem meshes; stream k=2 (per tree)
    # Breast-height clutter (M4 follow-up: on real scans this, not DBH, broke the inventory). Off by default.
    # Saplings: thin stems below the 5 cm inventory threshold, in clumps, a share of them around trees
    # (regrowth under the canopy); stream k=5. Not in trees.csv: they are clutter, not inventory targets.
    saplings_per_ha: float = 0.0
    sapling_clump_size: float = 12.0  # mean saplings per clump
    sapling_near_tree_frac: float = 0.5  # share of clumps centred 0.3-1.5 m from a tree
    # Low dead branches on stems, 0.8-3 m above the base; mean count per tree (Poisson); stream k=6.
    branches_per_tree: float = 0.0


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
class Root:
    """Surface root: starts at the stem surface at ground level and runs radially outwards,
    tapering to a tip, roughly 40 % exposed above the terrain."""

    tree_id: int
    azimuth_deg: float
    length: float
    diameter: float  # at the stem


@dataclass
class Sapling:
    x: float
    y: float
    z_base: float
    diameter: float  # at 1.3 m
    height: float
    lean_deg: float
    lean_azimuth_deg: float
    crown_base: float = 0.0  # m above the base where the leafy crown starts
    crown_radius: float = 0.0  # m; the crown is an ellipsoid from crown_base to the tip


@dataclass
class Branch:
    """Dead branch: from the stem surface at height h (above the stem base), straight, tapering to a tip."""

    tree_id: int
    h: float
    azimuth_deg: float
    elevation_deg: float  # above horizontal
    length: float
    diameter: float  # at the stem


@dataclass
class Forest:
    config: ForestConfig
    terrain: Terrain
    trees: list[Tree] = field(default_factory=list)
    logs: list[Log] = field(default_factory=list)
    shrubs: list[Shrub] = field(default_factory=list)
    roots: list[Root] = field(default_factory=list)
    saplings: list[Sapling] = field(default_factory=list)
    branches: list[Branch] = field(default_factory=list)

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
            "roots": [asdict(r) for r in self.roots],
            "saplings": [asdict(sp) for sp in self.saplings],
            "branches": [asdict(b) for b in self.branches],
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
            roots=[Root(**d) for d in scene.get("roots", [])],
            saplings=[Sapling(**d) for d in scene.get("saplings", [])],
            branches=[Branch(**d) for d in scene.get("branches", [])],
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
    if cfg.microrelief_amp > 0:
        micro = Terrain.random(
            np.random.default_rng([cfg.seed, 3]), 0.0, 0.0, cfg.microrelief_amp, n_waves=6, wavelength_range=(1.0, 3.0)
        )
        terrain.amps += micro.amps
        terrain.freqs += micro.freqs
        terrain.phases += micro.phases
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

    roots = []
    if cfg.max_roots_per_tree > 0:
        rr = np.random.default_rng([cfg.seed, 1])
        for t in trees:
            n = int(np.clip(round(3 + 8 * t.dbh), 3, cfg.max_roots_per_tree))
            az0 = rr.uniform(0.0, 360.0)
            for j in range(n):
                roots.append(
                    Root(
                        tree_id=t.tree_id,
                        azimuth_deg=float((az0 + j * 360.0 / n + rr.uniform(-15.0, 15.0)) % 360.0),
                        length=float(rr.uniform(0.6, 1.4) * (1.0 + 2.0 * t.dbh)),
                        diameter=float(rr.uniform(0.25, 0.4) * t.dbh),
                    )
                )
    saplings = _saplings(cfg, terrain, trees, area_ha) if cfg.saplings_per_ha > 0 else []
    branches = _branches(cfg, trees) if cfg.branches_per_tree > 0 else []
    return Forest(config=cfg, terrain=terrain, trees=trees, logs=logs, shrubs=shrubs, roots=roots, saplings=saplings, branches=branches)


def _saplings(cfg: ForestConfig, terrain: Terrain, trees: list[Tree], area_ha: float) -> list[Sapling]:
    rng = np.random.default_rng([cfg.seed, 5])
    n_clumps = int(round(cfg.saplings_per_ha * area_ha / cfg.sapling_clump_size))
    txy = np.array([[t.x, t.y] for t in trees]).reshape(-1, 2)
    tr = np.array([t.dbh / 2 for t in trees])
    out = []
    for _ in range(n_clumps):
        if len(trees) and rng.uniform() < cfg.sapling_near_tree_frac:
            t = trees[int(rng.integers(len(trees)))]
            a, d = rng.uniform(0, 2 * np.pi), t.dbh / 2 + rng.uniform(0.3, 1.5)
            c = np.array([t.x + d * np.cos(a), t.y + d * np.sin(a)])
        else:
            c = rng.uniform([0, 0], [cfg.size_x, cfg.size_y])
        spread = rng.uniform(0.3, 1.2)
        for _ in range(max(1, rng.poisson(cfg.sapling_clump_size))):
            p = c + rng.normal(0, spread, 2)
            diam = float(rng.uniform(0.01, 0.04))
            if len(txy) and np.min(np.hypot(*(txy - p).T) - tr) < diam / 2 + 0.03:
                continue  # not inside or touching a stem
            h = float(rng.uniform(1.5, 5.0))
            out.append(Sapling(x=float(p[0]), y=float(p[1]), z_base=float(terrain.height(p[0], p[1])), diameter=diam,
                               height=h, lean_deg=float(rng.uniform(0, 12)), lean_azimuth_deg=float(rng.uniform(0, 360)),
                               crown_base=float(rng.uniform(0.2, 0.5) * h), crown_radius=float(rng.uniform(0.2, 0.6))))  # fmt: skip
    return out


def _branches(cfg: ForestConfig, trees: list[Tree]) -> list[Branch]:
    rng = np.random.default_rng([cfg.seed, 6])
    out = []
    for t in trees:
        for _ in range(rng.poisson(cfg.branches_per_tree)):
            out.append(Branch(tree_id=t.tree_id, h=float(rng.uniform(0.8, min(3.0, 0.5 * t.height))),
                              azimuth_deg=float(rng.uniform(0, 360)), elevation_deg=float(rng.uniform(-10, 45)),
                              length=float(rng.uniform(0.3, 1.5)), diameter=float(rng.uniform(0.01, 0.04))))  # fmt: skip
    return out


def sapling_axis(sp: Sapling) -> tuple[np.ndarray, np.ndarray]:
    """Base and tip of a sapling (straight, leaning)."""
    lean, az = np.deg2rad(sp.lean_deg), np.deg2rad(sp.lean_azimuth_deg)
    base = np.array([sp.x, sp.y, sp.z_base])
    return base, base + sp.height * np.array([np.sin(lean) * np.cos(az), np.sin(lean) * np.sin(az), np.cos(lean)])


def sapling_crown_points(sp: Sapling, u: np.ndarray) -> np.ndarray:
    """Map points u in the unit ball (K,3) into the sapling's crown ellipsoid (around its leaning axis)."""
    base, tip = sapling_axis(sp)
    lo = base + (tip - base) * sp.crown_base / sp.height
    centre, half = (lo + tip) / 2, np.linalg.norm(tip - lo) / 2
    return centre + np.column_stack([sp.crown_radius * u[:, 0], sp.crown_radius * u[:, 1], half * u[:, 2]])


def branch_axis(b: Branch, tree: Tree) -> tuple[np.ndarray, np.ndarray]:
    """Start (at the stem surface) and tip of a branch."""
    cx, cy = stem_center(tree, b.h)
    a, bb = stem_semi_axes(tree, b.h)
    az, el = np.deg2rad(b.azimuth_deg), np.deg2rad(b.elevation_deg)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    start = np.array([float(cx), float(cy), tree.z_base + b.h]) + 0.9 * float(min(a, bb)) * np.array([np.cos(az), np.sin(az), 0.0])
    return start, start + b.length * d
