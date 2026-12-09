"""Roll/pitch (tilt) offset of an odometry trajectory against ground truth after start-pose alignment.

    python eval/tilt_offset.py RUN/gt_body.tum RUN/fast_lio.tum [more estimate .tum files]

Aligns each estimate to ground truth with the pose at its first stamp (as mapping/build_map.py does), then
reports the angle between the estimated and true body z axes in the world frame: its median after --skip s and
at a few times, and the height error RMS. A constant tilt makes a self-consistent but tilted map.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.spatial.transform import Rotation as R


def load(path):
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1:4], R.from_quat(a[:, 4:8])


def tilt_series(gt_path, est_path):
    tg, pg, rg = load(gt_path)
    te, pe, re_ = load(est_path)
    i0 = np.searchsorted(tg, te[0])
    align = rg[i0] * re_[0].inv()
    idx = np.clip(np.searchsorted(tg, te), 0, len(tg) - 1)
    rw = align * re_
    pw = align.apply(pe - pe[0]) + pg[i0]
    z_e, z_g = rw.apply([0, 0, 1.0]), rg[idx].apply([0, 0, 1.0])
    tilt = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", z_e, z_g), -1, 1)))
    return te - tg[0], tilt, pw[:, 2] - pg[idx, 2]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gt")
    p.add_argument("est", nargs="+")
    p.add_argument("--skip", type=float, default=20.0)
    a = p.parse_args(argv)
    for e in a.est:
        t, tilt, dz = tilt_series(a.gt, e)
        at = " ".join(f"{s:g}s {tilt[min(np.searchsorted(t, s), len(t) - 1)]:.2f}" for s in (1, 2, 5, 10, 20, 60))
        print(f"{e}: start {t[0]:.2f} s | tilt median after {a.skip:g} s {np.median(tilt[t > a.skip]):.2f} deg | {at} | "
              f"height error RMS {np.sqrt(np.mean(dz**2)):.2f} m")  # fmt: skip


if __name__ == "__main__":
    main()
