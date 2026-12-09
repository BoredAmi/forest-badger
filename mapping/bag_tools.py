"""Small rosbag2 helpers (pure Python via `rosbags`, no ROS install needed). Run in the project venv.

    python mapping/bag_tools.py odom-to-tum  <bag_dir> /Odometry out.tum
    python mapping/bag_tools.py stamps       <bag_dir> /points  out.txt      # header stamps, one per message
    python mapping/bag_tools.py play-offset  <bag_dir> /imu     STAMP        # ros2 bag play --start-offset for STAMP
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

TYPESTORE = get_typestore(Stores.ROS2_HUMBLE)  # Humble sqlite3 bags carry no message definitions


def _stamp(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def odom_to_tum(bag: Path, topic: str, out: Path) -> int:
    rows = []
    with AnyReader([bag], default_typestore=TYPESTORE) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            p, q = m.pose.pose.position, m.pose.pose.orientation
            rows.append([_stamp(m.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    np.savetxt(out, np.array(rows).reshape(-1, 8), fmt="%.6f")
    return len(rows)


def header_stamps(bag: Path, topic: str) -> np.ndarray:
    """Header stamps in bag order (the order KISS-ICP's rosbag loader reads frames)."""
    out = []
    with AnyReader([bag], default_typestore=TYPESTORE) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, _, raw in reader.messages(connections=conns):
            out.append(_stamp(reader.deserialize(raw, conn.msgtype).header))
    return np.array(out)


def play_offset(bag: Path, topic: str, stamp: float) -> float:
    """Seconds from the bag start (recording time) to the first message on topic with header stamp >= stamp.
    `ros2 bag play --start-offset` counts recording time, which runs at the sim's real-time factor and starts
    with the sim's startup, so a header stamp cannot be used directly."""
    with AnyReader([bag], default_typestore=TYPESTORE) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, t_ns, raw in reader.messages(connections=conns):
            if _stamp(reader.deserialize(raw, conn.msgtype).header) >= stamp:
                return max((t_ns - reader.start_time) * 1e-9 - 0.01, 0.0)
    raise ValueError(f"no {topic} message at or after {stamp}")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "odom-to-tum":
        print(odom_to_tum(Path(a[0]), a[1], Path(a[2])), "poses")
    elif cmd == "stamps":
        s = header_stamps(Path(a[0]), a[1])
        np.savetxt(a[2], s, fmt="%.6f")
        print(len(s), "stamps")
    elif cmd == "play-offset":
        print(f"{play_offset(Path(a[0]), a[1], float(a[2])):.3f}")
    else:
        raise SystemExit(__doc__)
