"""Accumulate a point-cloud map from a recorded bag and a trajectory. Run in the project venv.

    python mapping/build_map.py --bag RUN/bag --traj RUN/gt_lidar.tum --out RUN/map_gt.npy
    python mapping/build_map.py --bag RUN/bag --traj RUN/fast_lio.tum --sensor-offset 0 0 0.15 \
        --align-to RUN/gt_body.tum --out RUN/map_fast_lio.npy
    python mapping/build_map.py --bag RUN/bag --jobs RUN/map_jobs.json     # several maps, one pass

Every point is placed with the trajectory pose interpolated at its own firing time (stamp + 'time' field),
so motion is compensated identically for every trajectory source; maps built from ground truth,
FAST-LIO2 and KISS-ICP poses differ only in the poses. The map is voxel-downsampled (first point per voxel)
and saved as float32 (N, 3) in the world frame.

--align-to: an estimate lives in its own odometry frame (identity at start). The map is moved into the
world frame with the ground-truth pose at the estimate's first timestamp, i.e. the plot's start pose is
assumed known (as when a robot starts from a surveyed marker). Nothing after the start is corrected.
--sensor-offset: translation from the trajectory's frame to the LiDAR (FAST-LIO2 reports the IMU/body pose).
--time-offset: added to trajectory stamps (KISS-ICP pose-time convention, from eval_odometry.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

TYPESTORE = get_typestore(Stores.ROS2_HUMBLE)  # Humble sqlite3 bags carry no message definitions
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

_DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def cloud_to_numpy(msg) -> tuple[np.ndarray, np.ndarray]:
    names = [f.name for f in msg.fields]
    dtype = np.dtype({
        "names": names,
        "formats": ["<" + _DT[f.datatype] for f in msg.fields],
        "offsets": [f.offset for f in msg.fields],
        "itemsize": msg.point_step,
    })  # fmt: skip
    arr = np.frombuffer(np.asarray(msg.data, dtype=np.uint8).tobytes(), dtype=dtype, count=msg.width * msg.height)
    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    t = arr["time"].astype(np.float64) if "time" in names else np.zeros(len(arr))
    return xyz, t


def load_tum(path: Path, time_offset: float = 0.0):
    T = np.loadtxt(path).reshape(-1, 8)
    T = T[np.argsort(T[:, 0])]
    T = T[np.concatenate([[True], np.diff(T[:, 0]) > 0])]
    return T[:, 0] + time_offset, T[:, 1:4], Rot.from_quat(T[:, 4:8])


class VoxelMap:
    def __init__(self, voxel: float):
        self.voxel = voxel
        self.keys = np.empty(0, dtype=np.int64)
        self.points = np.empty((0, 3), dtype=np.float32)
        self._buf: list[np.ndarray] = []
        self._n = 0

    @staticmethod
    def _key(ijk: np.ndarray) -> np.ndarray:
        ijk = ijk + (1 << 20)
        return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]

    def add(self, pts: np.ndarray) -> None:
        self._buf.append(pts.astype(np.float32))
        self._n += len(pts)
        if self._n > 3_000_000:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        new = np.concatenate(self._buf)
        self._buf, self._n = [], 0
        k = self._key(np.floor(new / self.voxel).astype(np.int64))
        allk = np.concatenate([self.keys, k])
        allp = np.concatenate([self.points, new])
        allk, first = np.unique(allk, return_index=True)  # keeps the earliest point per voxel
        self.keys, self.points = allk, allp[first]


class MapJob:
    """One map: a trajectory (+ time/sensor offsets, optional start-pose alignment) and an output path."""

    def __init__(self, out, traj, time_offset=0.0, sensor_offset=(0.0, 0.0, 0.0), align_to=None, voxel=0.03):
        self.out, self.traj, self.time_offset, self.align_to = Path(out), Path(traj), float(time_offset), align_to
        t, pos, rot = load_tum(self.traj, self.time_offset)
        off = np.asarray(sensor_offset, float)
        pos = pos + rot.apply(off)  # trajectory frame -> LiDAR origin (rotation is identity for HB50/XT32)
        if align_to:
            tg, pg, rg = load_tum(Path(align_to))
            pg = pg + rg.apply(off)
            i = int(np.argmin(np.abs(tg - t[0])))
            R_al = rg[i] * rot[0].inv()
            t_al = pg[i] - R_al.apply(pos[0])
            pos, rot = R_al.apply(pos) + t_al, R_al * rot
        self.t, self.pos, self.slerp = t, pos, Slerp(t, rot)
        self.vm = VoxelMap(voxel)
        self.n_used = 0

    def add(self, tp: np.ndarray, xyz: np.ndarray) -> None:
        inside = (tp >= self.t[0]) & (tp <= self.t[-1])
        if not inside.any():
            return
        tp, xyz = tp[inside], xyz[inside]
        P = np.column_stack([np.interp(tp, self.t, self.pos[:, k]) for k in range(3)])
        self.vm.add(P + self.slerp(tp).apply(xyz))
        self.n_used += 1

    def finish(self, n_scans: int) -> None:
        self.vm.flush()
        np.save(self.out, self.vm.points)
        info = {"scans": n_scans, "scans_used": self.n_used, "points": int(len(self.vm.points)), "voxel_m": self.vm.voxel,
                "traj": str(self.traj), "time_offset_s": self.time_offset, "aligned_to": str(self.align_to) if self.align_to else None}  # fmt: skip
        self.out.with_suffix(".json").write_text(json.dumps(info, indent=2))
        print(f"[build_map] {self.out.name}: {self.n_used}/{n_scans} scans -> {len(self.vm.points)} points "
              f"({self.vm.voxel * 100:.0f} cm voxels)")  # fmt: skip


def build_maps(bag: Path, jobs: list[MapJob], topic: str = "/points", min_range: float = 0.5, max_range: float = 30.0) -> None:
    """Read the bag once and feed every job."""
    n_scans = 0
    with AnyReader([bag], default_typestore=TYPESTORE) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            n_scans += 1
            xyz, dt = cloud_to_numpy(msg)
            r = np.linalg.norm(xyz, axis=1)
            keep = (r > min_range) & (r < max_range)
            tp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 + dt[keep]
            for job in jobs:
                job.add(tp, xyz[keep])
    for job in jobs:
        job.finish(n_scans)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bag", type=Path, required=True)
    p.add_argument("--topic", default="/points")
    p.add_argument("--jobs", type=Path, help="JSON list of {out, traj, time_offset, sensor_offset, align_to}; "
                   "builds all maps in one pass over the bag (overrides the single-map options)")  # fmt: skip
    p.add_argument("--traj", type=Path)
    p.add_argument("--time-offset", type=float, default=0.0)
    p.add_argument("--sensor-offset", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    p.add_argument("--align-to", type=Path)
    p.add_argument("--voxel", type=float, default=0.03)
    p.add_argument("--min-range", type=float, default=0.5)
    p.add_argument("--max-range", type=float, default=30.0)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.jobs:
        jobs = [MapJob(voxel=a.voxel, **j) for j in json.loads(a.jobs.read_text())]
    else:
        if not (a.traj and a.out):
            p.error("--traj and --out are required without --jobs")
        jobs = [MapJob(a.out, a.traj, a.time_offset, a.sensor_offset, a.align_to, a.voxel)]
    build_maps(a.bag, jobs, a.topic, a.min_range, a.max_range)


if __name__ == "__main__":
    main()
