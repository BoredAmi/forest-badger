"""Build a forestgen plot into the current Isaac Sim stage (needs a running app for `pxr`).

First version (M0), kept deliberately cheap to render:
- terrain: triangle mesh sampled from the analytic Terrain on a regular grid, with a static collider;
- stems: UsdGeom.Cylinder per tree, scaled to the elliptical breast-height cross-section (a, b),
  tilted by the tree's lean and rotated by its ellipse angle. A horizontal cut of a leaning
  cylinder is longer than its normal section by 1/cos(lean), at most 0.6 % for the 6 deg default
  lean, so the 1.3 m cross-section matches trees.csv to well under a millimetre. Taper and buttress
  are not modelled yet (M1);
- logs and shrubs: visual clutter only (no colliders), so the LiDAR sees them but they don't move the robot.
"""

from __future__ import annotations

import math

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, Vt

from forestgen import Forest

TRUNK_COLOR = Gf.Vec3f(0.36, 0.25, 0.17)
GROUND_COLOR = Gf.Vec3f(0.30, 0.27, 0.20)
SHRUB_COLOR = Gf.Vec3f(0.20, 0.35, 0.15)
BURY = 0.3  # m of stem below the base, so sloped ground never shows a gap


def _set_color(prim, color: Gf.Vec3f) -> None:
    UsdGeom.Gprim(prim).CreateDisplayColorAttr(Vt.Vec3fArray([color]))


def _place(xf: UsdGeom.Xformable, pos, quat: Gf.Quatd, scale) -> None:
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat)
    xf.AddScaleOp().Set(Gf.Vec3d(*map(float, scale)))


def _terrain(stage, forest: Forest, path: str, margin: float, grid: float) -> None:
    c = forest.config
    xs = np.arange(-margin, c.size_x + margin + 1e-9, grid)
    ys = np.arange(-margin, c.size_y + margin + 1e-9, grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = forest.terrain.height(X, Y)
    nx, ny = X.shape
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.stack([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)], 1).reshape(-1, 3)

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.ravel().astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    _set_color(mesh.GetPrim(), GROUND_COLOR)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)


def build_forest(stage, forest: Forest, root: str = "/World/forest", margin: float = 5.0, grid: float = 0.5) -> None:
    UsdGeom.Xform.Define(stage, root)
    _terrain(stage, forest, f"{root}/terrain", margin, grid)

    UsdGeom.Xform.Define(stage, f"{root}/stems")
    z_axis = Gf.Vec3d(0, 0, 1)
    for t in forest.trees:
        lean, az = math.radians(t.lean_deg), math.radians(t.lean_azimuth_deg)
        axis = Gf.Vec3d(math.sin(lean) * math.cos(az), math.sin(lean) * math.sin(az), math.cos(lean))
        length = t.height / math.cos(lean) + BURY
        base = Gf.Vec3d(t.x, t.y, t.z_base) - axis * BURY
        centre = base + axis * (length / 2.0)
        q_lean = Gf.Rotation(z_axis, axis).GetQuat()
        q_ell = Gf.Rotation(z_axis, t.ellipse_angle_deg).GetQuat()
        a = 0.5 * t.dbh * (1.0 + t.ellipticity / 2.0)
        b = 0.5 * t.dbh * (1.0 - t.ellipticity / 2.0)
        cyl = UsdGeom.Cylinder.Define(stage, f"{root}/stems/tree_{t.tree_id:04d}")
        cyl.CreateRadiusAttr(1.0)
        cyl.CreateHeightAttr(1.0)
        _place(cyl, centre, q_lean * q_ell, (a, b, length))
        _set_color(cyl.GetPrim(), TRUNK_COLOR)

    UsdGeom.Xform.Define(stage, f"{root}/logs")
    for i, lg in enumerate(forest.logs):
        yaw = math.radians(lg.yaw_deg)
        r = lg.diameter / 2.0
        z = float(forest.terrain.height(lg.x, lg.y)) + r
        q = Gf.Rotation(z_axis, Gf.Vec3d(math.cos(yaw), math.sin(yaw), 0.0)).GetQuat()
        cyl = UsdGeom.Cylinder.Define(stage, f"{root}/logs/log_{i:04d}")
        cyl.CreateRadiusAttr(1.0)
        cyl.CreateHeightAttr(1.0)
        _place(cyl, (lg.x, lg.y, z), q, (r, r, lg.length))
        _set_color(cyl.GetPrim(), TRUNK_COLOR)

    UsdGeom.Xform.Define(stage, f"{root}/shrubs")
    for i, s in enumerate(forest.shrubs):
        z = float(forest.terrain.height(s.x, s.y)) + s.height / 2.0
        sph = UsdGeom.Sphere.Define(stage, f"{root}/shrubs/shrub_{i:04d}")
        sph.CreateRadiusAttr(1.0)
        _place(sph, (s.x, s.y, z), Gf.Quatd(1, 0, 0, 0), (s.radius, s.radius, s.height / 2.0))
        _set_color(sph.GetPrim(), SHRUB_COLOR)


def free_spawn_xy(forest: Forest, clearance: float = 1.0) -> tuple[float, float]:
    """Point nearest the plot centre that is at least `clearance` m from every stem surface."""
    c = forest.config
    cx, cy = c.size_x / 2.0, c.size_y / 2.0
    if not forest.trees:
        return cx, cy
    txy = np.array([[t.x, t.y] for t in forest.trees])
    tr = np.array([0.5 * t.dbh * (1 + t.ellipticity / 2) for t in forest.trees])
    g = np.stack(np.meshgrid(np.arange(-10, 10.01, 0.25), np.arange(-10, 10.01, 0.25)), -1).reshape(-1, 2) + (cx, cy)
    g = g[np.argsort(np.linalg.norm(g - (cx, cy), axis=1))]
    for p in g:
        if np.min(np.linalg.norm(txy - p, axis=1) - tr) >= clearance:
            return float(p[0]), float(p[1])
    raise RuntimeError("no free spawn point near the plot centre")
