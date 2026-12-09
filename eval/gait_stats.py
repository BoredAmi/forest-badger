"""Gait statistics from a policy run's joint/foot log (hb_sim/scripts/sensors_ros.py --log-gait FILE.npz).

    python eval/gait_stats.py old.npz new.npz [--skip 4]

Per foot: height above the terrain (median, p95) and the share of policy steps in contact (foot < 4 cm above
the generator's terrain), the number of touchdowns per second; per joint: mean deviation from the standing pose.
A healthy trot has every foot in contact roughly half the time and stepping about 1.5-3 times a second.
"""

from __future__ import annotations

import argparse

import numpy as np

CONTACT_M = 0.04


def stats(path: str, skip: float) -> dict:
    z = np.load(path)
    d, jn, fn = z["data"], list(z["joint_names"]), list(z["foot_names"])
    nj, nf = len(jn), len(fn)
    t = d[:, 0]
    w = t > skip
    q, q0 = d[w, 1 : 1 + nj], d[w, 1 + nj : 1 + 2 * nj]
    fz = d[w, 1 + 2 * nj : 1 + 2 * nj + nf]
    dur = t[w][-1] - t[w][0]
    contact = fz < CONTACT_M
    touchdowns = np.sum(np.diff(contact.astype(int), axis=0) == 1, axis=0) / dur
    return {"feet": fn, "joints": jn, "median_h": np.median(fz, axis=0), "p95_h": np.percentile(fz, 95, axis=0),
            "contact": contact.mean(axis=0), "steps_per_s": touchdowns, "dev": (q - q0).mean(axis=0), "seconds": dur}  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+")
    p.add_argument("--skip", type=float, default=4.0, help="ignore the first seconds (spawn, settling)")
    a = p.parse_args(argv)
    for path in a.logs:
        s = stats(path, a.skip)
        print(f"### {path} ({s['seconds']:.0f} s)\n\n| foot | height median | height p95 | in contact | touchdowns / s |\n| --- | --- | --- | --- | --- |")
        for i, f in enumerate(s["feet"]):
            print(f"| {f} | {100 * s['median_h'][i]:.1f} cm | {100 * s['p95_h'][i]:.1f} cm | {100 * s['contact'][i]:.0f} % | {s['steps_per_s'][i]:.2f} |")
        print("\nmean joint deviation from the standing pose (rad): "
              + ", ".join(f"{j} {v:+.2f}" for j, v in zip(s["joints"], s["dev"])) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
