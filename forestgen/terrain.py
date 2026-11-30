"""Smooth analytic terrain: a tilted plane plus a few low-frequency sinusoids.

Analytic on purpose: the same height function is used to place stems, to build the
simulator ground mesh and to evaluate DTM error, so there is exactly one ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Terrain:
    slope_deg: float = 0.0
    slope_azimuth_deg: float = 0.0
    amps: list[float] = field(default_factory=list)  # [m]
    freqs: list[list[float]] = field(default_factory=list)  # [[kx, ky]] in rad/m
    phases: list[float] = field(default_factory=list)  # [rad]

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        slope_deg: float,
        slope_azimuth_deg: float,
        roughness: float,
        n_waves: int = 4,
        wavelength_range: tuple[float, float] = (8.0, 30.0),
    ) -> "Terrain":
        wavelengths = rng.uniform(*wavelength_range, n_waves)
        directions = rng.uniform(0.0, 2.0 * np.pi, n_waves)
        k = 2.0 * np.pi / wavelengths
        freqs = np.stack([k * np.cos(directions), k * np.sin(directions)], axis=1)
        amps = roughness * rng.uniform(0.5, 1.0, n_waves) / n_waves
        phases = rng.uniform(0.0, 2.0 * np.pi, n_waves)
        return cls(
            slope_deg=float(slope_deg),
            slope_azimuth_deg=float(slope_azimuth_deg),
            amps=amps.tolist(),
            freqs=freqs.tolist(),
            phases=phases.tolist(),
        )

    def height(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        az = np.deg2rad(self.slope_azimuth_deg)
        z = np.tan(np.deg2rad(self.slope_deg)) * (x * np.cos(az) + y * np.sin(az))
        for a, (kx, ky), p in zip(self.amps, self.freqs, self.phases):
            z = z + a * np.sin(kx * x + ky * y + p)
        return z
