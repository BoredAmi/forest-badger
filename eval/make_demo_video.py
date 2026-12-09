"""Demo animation of one run: the map building up along the robot's path, then the inventory on top.

    python eval/make_demo_video.py --run experiments/results/m2/s1_d800_policy_clutter --map fast_lio \
        --stems inventory_fast_lio_real.stems.csv --out docs/media/demo_map.mp4

Maps carry no per-point time, so a point appears when the ground-truth path first comes within --reveal m of it
(roughly the XT32's useful range in a stand). Top-down rasters at --cell m, coloured by height above the
map's own DTM (as the inventory sees it). The last part shows the 1.2-1.4 m slice with ground-truth stems and
the detections: matched (green), false positive (red) and missed (grey ring), zooming into the --zoom m window
with the most detections. Writes an mp4 via ffmpeg and, with --gif, a small
GIF for the README.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from forest_inventory import build_dtm, inventory_metrics, match_stems  # noqa: E402
from forest_inventory.io import load_points  # noqa: E402
from forestgen import Forest  # noqa: E402

BG = "#111418"
MAP_NAMES = {"fast_lio": "FAST-LIO2 poses", "gt": "ground-truth poses", "kiss_icp": "KISS-ICP poses"}


def rasterize(pts, dtm, cell, x0, y0, nx, ny):
    """Per cell: max height above the DTM (0.1-6 m points) and the slice occupancy."""
    hag = pts[:, 2] - dtm.height(pts[:, 0], pts[:, 1])
    ix = ((pts[:, 0] - x0) / cell).astype(int)
    iy = ((pts[:, 1] - y0) / cell).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (hag > 0.1) & (hag < 6.0)
    flat = ix[ok] * ny + iy[ok]
    hmax = np.full(nx * ny, np.nan)
    np.fmax.at(hmax, flat, hag[ok])
    sl = ok & (hag >= 1.2) & (hag <= 1.4)
    slice_occ = np.zeros(nx * ny, bool)
    slice_occ[ix[sl] * ny + iy[sl]] = True
    return hmax.reshape(nx, ny), slice_occ.reshape(nx, ny)


def first_seen(cells_xy, traj_t, traj_xy, reveal):
    """Time at which the path first comes within reveal m of each cell centre (inf if never)."""
    tree = cKDTree(cells_xy)
    t_seen = np.full(len(cells_xy), np.inf)
    for t, p in zip(traj_t, traj_xy):
        idx = np.asarray(tree.query_ball_point(p, reveal), dtype=int)
        if idx.size:
            t_seen[idx] = np.minimum(t_seen[idx], t)
    return t_seen


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--map", default="fast_lio")
    p.add_argument("--stems", default="inventory_fast_lio_real.stems.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cell", type=float, default=0.1)
    p.add_argument("--reveal", type=float, default=12.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--build-seconds", type=float, default=24.0, help="video seconds for the map build-up")
    p.add_argument("--hold-seconds", type=float, default=10.0, help="video seconds for the inventory view")
    p.add_argument("--zoom", type=float, default=20.0, help="side of the zoomed inventory window [m]")
    p.add_argument("--gif", type=Path)
    a = p.parse_args(argv)

    forest = Forest.load(next(a.run.glob("forest_s*")))
    c = forest.config
    pts = load_points(a.run / f"map_{a.map}.npy")
    gt = np.loadtxt(a.run / "gt_body.tum")
    traj_t, traj_xy = gt[:, 0] - gt[0, 0], gt[:, 1:3]

    m = 2.0
    x0, y0 = -m, -m
    nx, ny = int((c.size_x + 2 * m) / a.cell), int((c.size_y + 2 * m) / a.cell)
    dtm = build_dtm(pts[:: max(len(pts) // 5_000_000, 1)].astype(float), 1.0)
    hmax, slice_occ = rasterize(pts, dtm, a.cell, x0, y0, nx, ny)
    gx, gy = np.meshgrid(x0 + a.cell * (np.arange(nx) + 0.5), y0 + a.cell * (np.arange(ny) + 0.5), indexing="ij")
    t_seen = first_seen(np.c_[gx.ravel(), gy.ravel()], traj_t[::5], traj_xy[::5], a.reveal).reshape(nx, ny)

    gxy = np.array([[t.x_bh, t.y_bh] for t in forest.trees])
    gd = np.array([t.dbh for t in forest.trees])
    rows = list(csv.DictReader(open(a.run / a.stems)))
    exy = np.array([[float(r["x"]), float(r["y"])] for r in rows]).reshape(-1, 2)
    ed = np.array([float(r["dbh"]) for r in rows])
    inp = (exy[:, 0] >= 0) & (exy[:, 0] <= c.size_x) & (exy[:, 1] >= 0) & (exy[:, 1] <= c.size_y)
    exy, ed = exy[inp], ed[inp]
    pairs = match_stems(gxy, gd, exy)
    met = inventory_metrics(gxy, gd, exy, ed)
    hit_g, hit_e = {g for g, _ in pairs}, {e for _, e in pairs}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1280, 720
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.02, 0.04, 0.56, 0.92])
    side = fig.add_axes([0.62, 0.04, 0.36, 0.92])
    side.axis("off")
    ext = (y0, y0 + ny * a.cell, x0, x0 + nx * a.cell)  # imshow of (nx, ny) with x down; transposed below
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(a.fps),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(a.out)], stdin=subprocess.PIPE)  # fmt: skip

    full = (x0, x0 + nx * a.cell, y0, y0 + ny * a.cell)

    def frame(img_rgba, title, lines, t_robot=None, overlay=None, lim=full):
        ax.clear()
        ax.set_facecolor(BG)
        ax.imshow(np.transpose(img_rgba, (1, 0, 2)), origin="lower", extent=(ext[2], ext[3], ext[0], ext[1]), interpolation="nearest")
        if t_robot is not None:
            k = np.searchsorted(traj_t, t_robot)
            ax.plot(traj_xy[:k, 0], traj_xy[:k, 1], color="#5ec8ff", lw=1.0, alpha=0.8)
            ax.plot(*traj_xy[max(k - 1, 0)], "o", color="#ffd25e", ms=7, mec="black")
        if overlay:
            overlay(ax)
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_aspect("equal")
        ax.axis("off")
        side.clear()
        side.axis("off")
        side.text(0, 0.97, title, color="white", fontsize=17, weight="bold", va="top", transform=side.transAxes)
        for i, (txt, col) in enumerate(lines):
            side.text(0, 0.86 - 0.065 * i, txt, color=col, fontsize=12.5, va="top", transform=side.transAxes, family="monospace")
        fig.canvas.draw()
        ffmpeg.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())

    cmap = plt.get_cmap("viridis")
    hnorm = np.clip(np.nan_to_num(hmax, nan=0.0) / 6.0, 0, 1)
    col = cmap(hnorm)
    bg = np.array(matplotlib.colors.to_rgba(BG))
    have = np.isfinite(hmax)
    t_end = traj_t[-1]
    n_build = int(a.build_seconds * a.fps)
    intro = [("HB50 walking policy, Hesai XT32 + IMU", "#cccccc"), ("Isaac Sim 5.1, plot 50 x 50 m", "#cccccc"),
             (f"{len(forest.trees)} stems, {len(forest.saplings)} saplings,", "#cccccc"),
             (f"{len(forest.branches)} dead branches", "#cccccc"), ("", "white"),
             (f"map: {MAP_NAMES.get(a.map, a.map)}", "#5ec8ff")]  # fmt: skip
    for i in range(n_build):
        t = t_end * (i + 1) / n_build
        img = np.where((have & (t_seen <= t))[..., None], col, bg)
        frame(img, "Mapping a forest plot", intro + [(f"t = {t:5.0f} s / {t_end:.0f} s", "white"),
                                                     (f"path {np.searchsorted(traj_t, t) / len(traj_t) * 100:3.0f} %", "white")], t_robot=t)  # fmt: skip

    # inventory view: breast-height slice (dim map underneath), ground truth and detections
    dim = np.where(have[..., None], col * 0.35 + bg * 0.65, bg)
    dim[..., 3] = 1.0
    sl_img = np.where(slice_occ[..., None], np.array([0.78, 0.78, 0.78, 1.0]), dim)

    # zoom window: the --zoom square (inside the plot) holding the most detections
    best, zc = -1, (c.size_x / 2, c.size_y / 2)
    h = a.zoom / 2
    for cx in np.arange(h, c.size_x - h + 1e-9, 1.0):
        for cy in np.arange(h, c.size_y - h + 1e-9, 1.0):
            n = np.sum((np.abs(exy[:, 0] - cx) < h) & (np.abs(exy[:, 1] - cy) < h)) + np.sum((np.abs(gxy[:, 0] - cx) < h) & (np.abs(gxy[:, 1] - cy) < h))
            if n > best:
                best, zc = n, (cx, cy)
    zoom_lim = (zc[0] - h, zc[0] + h, zc[1] - h, zc[1] + h)

    def overlay(axx):
        for g in range(len(gxy)):
            if g not in hit_g:
                axx.add_patch(Circle(gxy[g], max(gd[g] / 2, 0.15), fill=False, ec="#b0b0b0", lw=2.0, ls="--"))
        for e in range(len(exy)):
            axx.add_patch(Circle(exy[e], max(ed[e] / 2, 0.15), fill=False, ec="#43d17a" if e in hit_e else "#ff5050", lw=2.4))

    summary = [("1.2-1.4 m slice (grey), detections:", "#cccccc"), ("  matched", "#43d17a"), ("  false positive", "#ff5050"),
               ("  missed ground truth", "#9a9a9a"), ("", "white"),
               (f"recall     {met['recall']:.2f}", "white"), (f"precision  {met['precision']:.2f}", "white"),
               (f"DBH RMSE   {100 * met['dbh_rmse_m']:.1f} cm", "white"), (f"DBH bias   {100 * met['dbh_bias_m']:+.1f} cm", "white")]  # fmt: skip
    n_hold = int(a.hold_seconds * a.fps)
    n_zoom = int(0.25 * n_hold)
    for i in range(n_hold):
        w = 0.0 if i < n_zoom else min(1.0, (i - n_zoom) / n_zoom)
        w = 0.5 - 0.5 * np.cos(np.pi * w)  # ease in/out
        lim = tuple((1 - w) * f + w * z for f, z in zip(full, zoom_lim))
        frame(sl_img, "Stems at breast height", summary, overlay=overlay, lim=lim)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    plt.close(fig)
    print(f"{a.out}: {n_build + int(a.hold_seconds * a.fps)} frames; recall {met['recall']:.3f} precision {met['precision']:.3f}")
    if a.gif:
        pal = a.gif.with_suffix(".palette.png")
        vf = "fps=10,scale=640:-1:flags=lanczos"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(a.out), "-vf", f"{vf},palettegen=max_colors=96", str(pal)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(a.out), "-i", str(pal), "-lavfi", f"{vf}[x];[x][1:v]paletteuse", str(a.gif)],
                       check=True)  # fmt: skip
        pal.unlink()
        print(f"{a.gif}: {a.gif.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
