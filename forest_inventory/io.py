"""Point cloud loading. Core formats need only numpy; LAS/LAZ and PCD/PLY use optional extras."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_points(path: str | Path) -> np.ndarray:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        pts = np.load(path)
    elif ext in {".xyz", ".txt", ".csv", ".asc"}:
        with open(path) as f:
            first = f.readline()
        delim = "," if "," in first else None
        skip = 0 if _is_numeric(first, delim) else 1
        pts = np.loadtxt(path, delimiter=delim, skiprows=skip, usecols=(0, 1, 2))
    elif ext in {".las", ".laz"}:
        try:
            import laspy
        except ImportError as e:
            raise ImportError("LAS/LAZ needs: pip install 'hb-forest-inventory[las]'") from e
        las = laspy.read(path)
        pts = np.column_stack([las.x, las.y, las.z])
    elif ext in {".pcd", ".ply"}:
        try:
            import open3d as o3d
        except ImportError as e:
            raise ImportError("PCD/PLY needs: pip install 'hb-forest-inventory[o3d]'") from e
        pts = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    else:
        raise ValueError(f"unsupported point cloud format: {ext}")
    return np.asarray(pts, dtype=float)[:, :3]


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Keep the first point in each voxel (original coordinates, no snapping to voxel centres)."""
    if voxel <= 0 or not len(points):
        return points
    k = np.floor((points - points.min(axis=0)) / voxel).astype(np.int64)
    span = k.max(axis=0) + 1
    _, idx = np.unique((k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2], return_index=True)
    return points[np.sort(idx)]


def _is_numeric(line: str, delim) -> bool:
    try:
        [float(v) for v in line.strip().split(delim)[:3]]
        return True
    except ValueError:
        return False
