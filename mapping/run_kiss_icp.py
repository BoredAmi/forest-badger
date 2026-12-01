"""Run KISS-ICP on a rosbag2 /points topic and write a TUM trajectory stamped with the message header times.

    python mapping/run_kiss_icp.py --bag RUN/bag --config mapping/config/kiss_icp_xt32.yaml --out RUN/kiss_icp.tum

Uses KISS-ICP's Python API directly instead of `kiss_icp_pipeline --dataloader rosbag`: that loader opens
Humble sqlite3 bags without a type store (which fails, as they carry no message definitions) and stamps
frames with the bag *receive* time (wall clock) rather than the header. Per-point times are passed exactly
as KISS-ICP's own PointCloud2 reader does (the raw 'time' field), so registration behaviour is unchanged.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from kiss_icp.config import load_config
from kiss_icp.kiss_icp import KissICP
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_map import TYPESTORE, cloud_to_numpy  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bag", type=Path, required=True)
    p.add_argument("--topic", default="/points")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--normalize-time", action="store_true", help="scale per-point times to [0, 1] within each scan")
    a = p.parse_args(argv)

    odom = KissICP(load_config(a.config))
    rows = []
    t0 = time.perf_counter()
    with AnyReader([a.bag], default_typestore=TYPESTORE) as reader:
        conns = [c for c in reader.connections if c.topic == a.topic]
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            xyz, t = cloud_to_numpy(msg)
            ok = np.all(np.isfinite(xyz), axis=1)
            if a.normalize_time and t.size and t.max() > t.min():
                t = (t - t.min()) / (t.max() - t.min())
            odom.register_frame(xyz[ok], t[ok])
            T = odom.last_pose
            q = Rot.from_matrix(T[:3, :3]).as_quat()
            rows.append([msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, *T[:3, 3], *q])
    np.savetxt(a.out, np.array(rows), fmt="%.6f")
    dt = time.perf_counter() - t0
    print(f"[run_kiss_icp] {len(rows)} frames in {dt:.1f} s ({len(rows) / dt:.1f} Hz) -> {a.out}")


if __name__ == "__main__":
    main()
