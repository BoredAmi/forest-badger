"""Build a forestgen plot into the current Isaac Sim stage (needs a running app for `pxr`).

Geometry comes from forestgen.meshes (pure numpy, unit-tested against trees.csv); this module only
converts it to USD and adds physics:
- terrain: triangle mesh, exact static collider;
- stems, roots, logs: meshes with convex-hull static colliders (obstacles for the robot);
- shrubs and sapling crowns: one PointInstancer of small spheres, visual only, so the LiDAR sees porous
  undergrowth but the robot can push through it;
- sapling stems and low dead branches (thin tubes): visual only, as clutter for the LiDAR.
"""

from __future__ import annotations

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, Vt

from forestgen import Forest
from forestgen.meshes import forest_meshes

COLORS = {
    "terrain": (0.30, 0.27, 0.20),
    "stems": (0.36, 0.25, 0.17),
    "roots": (0.33, 0.24, 0.16),
    "logs": (0.42, 0.33, 0.24),
    "shrubs": (0.20, 0.35, 0.15),
    "saplings": (0.38, 0.30, 0.22),
    "branches": (0.30, 0.24, 0.18),
}


def _mesh_prim(stage, path: str, verts: np.ndarray, faces: np.ndarray, color, collider: str | None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, dtype=np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), dtype=np.int32)))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    if collider:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(collider)
    return m


def build_forest(stage, forest: Forest, root: str = "/World/forest") -> dict:
    """Author the plot under `root`. Returns object counts."""
    geo = forest_meshes(forest)
    UsdGeom.Xform.Define(stage, root)
    _mesh_prim(stage, f"{root}/terrain", *geo["terrain"], COLORS["terrain"], UsdPhysics.Tokens.none)
    for group, prefix in (("stems", "tree"), ("roots", "root"), ("logs", "log")):
        UsdGeom.Xform.Define(stage, f"{root}/{group}")
        for i, (v, f) in enumerate(geo[group]):
            _mesh_prim(stage, f"{root}/{group}/{prefix}_{i:04d}", v, f, COLORS[group], UsdPhysics.Tokens.convexHull)

    for group, prefix in (("saplings", "sapling"), ("branches", "branch")):
        if geo[group]:
            UsdGeom.Xform.Define(stage, f"{root}/{group}")
            for i, (v, f) in enumerate(geo[group]):
                _mesh_prim(stage, f"{root}/{group}/{prefix}_{i:05d}", v, f, COLORS[group], None)

    centres, radii = geo["shrub_spheres"]
    if len(centres):
        inst = UsdGeom.PointInstancer.Define(stage, f"{root}/shrubs")
        proto = UsdGeom.Sphere.Define(stage, f"{root}/shrubs/leaf")
        proto.CreateRadiusAttr(1.0)
        proto.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*COLORS["shrubs"])]))
        inst.CreatePrototypesRel().SetTargets([proto.GetPath()])
        inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(len(centres), dtype=np.int32)))
        inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(centres.astype(np.float32)))
        inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.repeat(radii[:, None], 3, axis=1).astype(np.float32)))

    return {
        "stems": len(geo["stems"]),
        "roots": len(geo["roots"]),
        "logs": len(geo["logs"]),
        "shrub_leaves": int(len(centres)),
        "saplings": len(geo["saplings"]),
        "branches": len(geo["branches"]),
        "terrain_triangles": int(len(geo["terrain"][1])),
        "triangles_total": int(sum(len(f) for g in ("stems", "roots", "logs", "saplings", "branches") for _, f in geo[g]) + len(geo["terrain"][1])),
    }


def free_spawn_xy(forest: Forest, stem_clearance: float = 1.0, root_clearance: float = 0.5) -> tuple[float, float]:
    """Point nearest the plot centre that is clear of stem surfaces and surface roots."""
    c = forest.config
    cx, cy = c.size_x / 2.0, c.size_y / 2.0
    if not forest.trees:
        return cx, cy
    trees = {t.tree_id: t for t in forest.trees}
    txy = np.array([[t.x, t.y] for t in forest.trees])
    tr = np.array([0.5 * t.dbh * (1 + t.ellipticity / 2) for t in forest.trees])
    seg_a, seg_b = [], []
    for r in forest.roots:
        t, az = trees[r.tree_id], np.deg2rad(r.azimuth_deg)
        d = np.array([np.cos(az), np.sin(az)])
        seg_a.append([t.x, t.y])
        seg_b.append(np.array([t.x, t.y]) + d * (0.5 * t.dbh + r.length))
    seg_a, seg_b = np.array(seg_a).reshape(-1, 2), np.array(seg_b).reshape(-1, 2)

    g = np.stack(np.meshgrid(np.arange(-10, 10.01, 0.25), np.arange(-10, 10.01, 0.25)), -1).reshape(-1, 2) + (cx, cy)
    g = g[np.argsort(np.linalg.norm(g - (cx, cy), axis=1))]
    for p in g:
        if np.min(np.linalg.norm(txy - p, axis=1) - tr) < stem_clearance:
            continue
        if len(seg_a):
            ab = seg_b - seg_a
            s = np.clip(np.einsum("ij,ij->i", p - seg_a, ab) / np.einsum("ij,ij->i", ab, ab), 0, 1)
            if np.min(np.linalg.norm(seg_a + s[:, None] * ab - p, axis=1)) < root_clearance:
                continue
        return float(p[0]), float(p[1])
    raise RuntimeError("no free spawn point near the plot centre")
