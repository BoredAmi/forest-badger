"""Digital terrain model from the lowest point per grid cell.

A deliberately simple baseline. For steep or cluttered real plots, swap in CSF
(cloth-simulation-filter) and keep this interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt


@dataclass
class Dtm:
    x0: float
    y0: float
    cell: float
    z: np.ndarray  # (nx, ny)

    def __post_init__(self):
        xs = self.x0 + self.cell * (np.arange(self.z.shape[0]) + 0.5)
        ys = self.y0 + self.cell * (np.arange(self.z.shape[1]) + 0.5)
        self._interp = RegularGridInterpolator((xs, ys), self.z, bounds_error=False, fill_value=None)

    def height(self, x, y) -> np.ndarray:
        return self._interp(np.column_stack([np.ravel(x), np.ravel(y)])).reshape(np.shape(x))


def build_dtm(points: np.ndarray, cell: float = 1.0) -> Dtm:
    """Grid-minimum DTM. Empty cells take the value of the nearest filled cell."""
    x0, y0 = points[:, 0].min(), points[:, 1].min()
    ix = ((points[:, 0] - x0) / cell).astype(int)
    iy = ((points[:, 1] - y0) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    z = np.full((nx, ny), np.inf)
    np.minimum.at(z, (ix, iy), points[:, 2])
    empty = ~np.isfinite(z)
    if empty.any():
        _, (jx, jy) = distance_transform_edt(empty, return_indices=True)
        z = z[jx, jy]
    return Dtm(float(x0), float(y0), float(cell), z)
