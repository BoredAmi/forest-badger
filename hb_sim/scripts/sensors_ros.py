"""M0: HB50 standing in a procedural forest with a Hesai XT32 RTX LiDAR and a body IMU, published to ROS 2.

    source hb_sim/ros_env.sh                                       # once per Isaac terminal
    python hb_sim/scripts/sensors_ros.py --seconds 30              # headless, 50x50 m plot, 200 stems/ha
    python hb_sim/scripts/sensors_ros.py --density 500 --gui       # denser plot, with viewer
    python hb_sim/scripts/sensors_ros.py --no-ros --seconds 20     # speed benchmark only

Topics (sim time on /clock; set use_sim_time:=true on ROS nodes):
    /points              sensor_msgs/PointCloud2  10 Hz, frame "lidar"; fields x y z intensity time ring
                         (time = seconds since scan start, float32; ring = channel id, uint16 — Velodyne layout,
                         accepted by FAST-LIO2 [lidar_type velodyne, timestamp_unit 0] and KISS-ICP deskew)
    /imu                 sensor_msgs/Imu          physics rate (100 Hz default), frame "body" (noise-free; noise model in M2)
    /ground_truth/odom   nav_msgs/Odometry        physics rate, world -> body
    /tf                  world -> body (ground truth)
    /tf_static           body -> lidar
    /clock

The forest (trees.csv + scene.json) is written next to the results, so every run has ground truth.
The LiDAR is rendered on every physics step: the RTX sensor's clock advances only on rendered frames.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--forest", type=Path, help="forestgen output dir (trees.csv + scene.json); generated if omitted")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--density", type=float, default=200.0, help="stems/ha when generating (200/ha on 50x50 m = 50 stems)")
parser.add_argument("--size", type=float, default=50.0)
parser.add_argument("--seconds", type=float, default=None,
                    help="sim seconds to run (0 = until the window is closed); default 30, or the full path with --carrier")  # fmt: skip
parser.add_argument("--physics-dt", type=float, default=0.01,
                    help="physics step = LiDAR render step; 0.01 s runs at ~0.86x real time on an RTX 3060, 0.005 s at ~0.44x")  # fmt: skip
parser.add_argument("--lidar-height", type=float, default=0.15, help="LiDAR origin above the body frame [m]")
parser.add_argument("--no-ros", action="store_true", help="don't publish; benchmark only")
parser.add_argument("--gui", action="store_true")
parser.add_argument("--dump-scan", action="store_true", help="save the first post-warmup scan to <out>/scan_<tag>.npz")
parser.add_argument("--dump-every", type=float, default=0.0, help="also save one scan every N sim seconds (debugging)")
parser.add_argument("--out", type=Path, default=REPO / "experiments" / "results" / "m0")
# M2: kinematic carrier (body follows a planned path; IMU derived from the trajectory)
parser.add_argument("--carrier", action="store_true", help="drive the body along a coverage path (M2); --seconds is ignored")
parser.add_argument("--pattern", choices=["lawnmower", "loop"], default="lawnmower")
parser.add_argument("--lane-spacing", type=float, default=10.0)
parser.add_argument("--speed", type=float, default=0.6, help="carrier cruise speed [m/s]")
parser.add_argument("--imu-rate", type=float, default=400.0)
parser.add_argument("--gait-scale", type=float, default=1.0, help="scales all gait oscillation amplitudes (0 = smooth glide)")
parser.add_argument("--no-imu-noise", action="store_true")
parser.add_argument("--stamp-offset", type=float, default=1000.0,
                    help="added to sim time in every ROS stamp and ground-truth file; FAST-LIO2 aborts on the "
                         "negative scan-start stamp a clock starting at 0 produces")  # fmt: skip
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = not args.gui
args.enable_cameras = True  # RTX sensors need the renderer
app = AppLauncher(args).app

# --- everything below needs the running app ---------------------------------------------------
import numpy as np  # noqa: E402
import torch  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

enable_extension("isaacsim.sensors.rtx")  # registers IsaacSensorCreateRtxLidar (not loaded by default)
if not args.no_ros:
    # Must happen before the SimulationContext exists: enabling the bridge later moved the PhysX
    # tensor views to the CPU and crashed the (GPU) IMU update.
    enable_extension("isaacsim.ros2.bridge")
app.update()

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sensors import Imu, ImuCfg  # noqa: E402

from forestgen import Forest, ForestConfig, generate_forest  # noqa: E402
from hb_sim.forest_scene import build_forest, free_spawn_xy  # noqa: E402
from hb_sim.carrier import GaitConfig, ImuNoise, PathConfig, build_trajectory, plan_path  # noqa: E402
from hb_sim.hb50_cfg import HB50_CFG, STAND_HEIGHT  # noqa: E402


# ------------------------------------------------------------------------------------------------
class RosPublisher:
    """Thin rclpy publisher set; uses the Isaac Sim bridge's bundled Humble rclpy."""

    def __init__(self, lidar_in_body: tuple[np.ndarray, np.ndarray], stamp_offset: float = 0.0):
        import rclpy  # provided by the isaacsim.ros2.bridge extension enabled at startup
        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu as ImuMsg
        from sensor_msgs.msg import PointCloud2, PointField
        from tf2_msgs.msg import TFMessage

        self.M = dict(TransformStamped=TransformStamped, Odometry=Odometry, Clock=Clock, Imu=ImuMsg,
                      PointCloud2=PointCloud2, PointField=PointField, TFMessage=TFMessage)  # fmt: skip
        rclpy.init()
        self.rclpy = rclpy
        self.offset = stamp_offset
        self.node = rclpy.create_node("hb50_sim")
        self.pub_clock = self.node.create_publisher(Clock, "/clock", 10)
        self.pub_imu = self.node.create_publisher(ImuMsg, "/imu", 200)
        self.pub_pts = self.node.create_publisher(PointCloud2, "/points", 5)
        self.pub_odom = self.node.create_publisher(Odometry, "/ground_truth/odom", 50)
        self.pub_tf = self.node.create_publisher(TFMessage, "/tf", 100)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_tf_static = self.node.create_publisher(TFMessage, "/tf_static", latched)

        t, q = lidar_in_body
        self.pub_tf_static.publish(TFMessage(transforms=[self._tf(0.0, "body", "lidar", t, q)]))  # stamp = offset

        # PointCloud2 layout: x y z intensity time (float32) ring (uint16) + 2 B padding = 24 B/point
        self.pt_dtype = np.dtype({"names": ["x", "y", "z", "intensity", "time", "ring"],
                                  "formats": ["<f4", "<f4", "<f4", "<f4", "<f4", "<u2"],
                                  "offsets": [0, 4, 8, 12, 16, 20], "itemsize": 24})  # fmt: skip
        F = PointField
        self.fields = [F(name="x", offset=0, datatype=F.FLOAT32, count=1), F(name="y", offset=4, datatype=F.FLOAT32, count=1),
                       F(name="z", offset=8, datatype=F.FLOAT32, count=1), F(name="intensity", offset=12, datatype=F.FLOAT32, count=1),
                       F(name="time", offset=16, datatype=F.FLOAT32, count=1), F(name="ring", offset=20, datatype=F.UINT16, count=1)]  # fmt: skip

    def _stamp(self, msg_header, t: float) -> None:
        t = t + self.offset
        msg_header.stamp.sec = int(math.floor(t))
        msg_header.stamp.nanosec = int(round((t - math.floor(t)) * 1e9)) % 1_000_000_000

    def _tf(self, t, parent, child, pos, quat_wxyz):
        m = self.M["TransformStamped"]()
        self._stamp(m.header, t)
        m.header.frame_id, m.child_frame_id = parent, child
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, pos)
        w, x, y, z = map(float, quat_wxyz)
        m.transform.rotation.w, m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z = w, x, y, z
        return m

    def clock(self, t: float) -> None:
        t = t + self.offset
        msg = self.M["Clock"]()
        msg.clock.sec = int(math.floor(t))
        msg.clock.nanosec = int(round((t - math.floor(t)) * 1e9)) % 1_000_000_000
        self.pub_clock.publish(msg)

    def imu(self, t: float, quat_wxyz, ang_vel, lin_acc) -> None:
        m = self.M["Imu"]()
        self._stamp(m.header, t)
        m.header.frame_id = "body"
        if quat_wxyz is None:  # raw gyro/accel only (REP-145: orientation not provided)
            m.orientation_covariance[0] = -1.0
        else:
            m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = map(float, quat_wxyz)
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, ang_vel)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, lin_acc)
        self.pub_imu.publish(m)

    def pose(self, t: float, pos, quat_wxyz, lin_vel_w, ang_vel_b) -> None:
        self.pub_tf.publish(self.M["TFMessage"](transforms=[self._tf(t, "world", "body", pos, quat_wxyz)]))
        m = self.M["Odometry"]()
        self._stamp(m.header, t)
        m.header.frame_id, m.child_frame_id = "world", "body"
        m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = map(float, pos)
        w, x, y, z = map(float, quat_wxyz)
        m.pose.pose.orientation.w, m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z = w, x, y, z
        m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = map(float, lin_vel_w)
        m.twist.twist.angular.x, m.twist.twist.angular.y, m.twist.twist.angular.z = map(float, ang_vel_b)
        self.pub_odom.publish(m)

    def points(self, t_start: float, xyz, intensity, time_rel, ring) -> None:
        arr = np.zeros(len(xyz), dtype=self.pt_dtype)
        arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        arr["intensity"], arr["time"], arr["ring"] = intensity, time_rel, ring
        m = self.M["PointCloud2"]()
        self._stamp(m.header, t_start)
        m.header.frame_id = "lidar"
        m.height, m.width = 1, len(arr)
        m.fields = self.fields
        m.is_bigendian, m.is_dense = False, True
        m.point_step, m.row_step = 24, 24 * len(arr)
        # array('B') skips the generated setter's per-byte validation (~0.5 M Python checks per scan)
        m.data = array.array("B", arr.tobytes())
        self.pub_pts.publish(m)

    def close(self) -> None:
        self.node.destroy_node()
        self.rclpy.shutdown()


# ------------------------------------------------------------------------------------------------
def point_times(xyz: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Per-point time since scan start [s].

    Isaac Sim 5.1's IsaacCreateRTXLidarScanBuffer returns its uint64 timestamp buffer sized as if it held
    4-byte values, so only the first half of the points get timestamps. When that happens, fit the rotor
    (azimuth vs time) on the timestamped half and assign every point its firing time from its azimuth.
    Validated on a 10 Hz XT32 scan: 3.60 deg/ms sweep, reconstruction error < 30 us (p99 24 us).
    """
    n = len(ts)
    t = (ts - ts.min()).astype(np.float64) * 1e-9
    if n == len(xyz):
        return t.astype(np.float32)
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    o = np.argsort(t[:n])
    w, a0 = np.polyfit(t[o], np.unwrap(az[:n][o]), 1)  # rad/s, rad
    period = 2.0 * np.pi / abs(w)
    return (((az - a0) / w) % period).astype(np.float32)


def relative_pose(stage, child_path: str, parent_path: str) -> tuple[np.ndarray, np.ndarray]:
    """child pose in parent frame from authored USD transforms -> (xyz, quat wxyz)."""
    tc = UsdGeom.Xformable(stage.GetPrimAtPath(child_path)).ComputeLocalToWorldTransform(0)
    tp = UsdGeom.Xformable(stage.GetPrimAtPath(parent_path)).ComputeLocalToWorldTransform(0)
    rel = Gf.Transform(tc * tp.GetInverse())
    q = rel.GetRotation().GetQuat()
    return np.array(rel.GetTranslation()), np.array([q.GetReal(), *q.GetImaginary()])


def main() -> None:
    # forest ----------------------------------------------------------------------------------
    if args.forest:
        forest = Forest.load(args.forest)
        tag = args.forest.name
    else:
        forest = generate_forest(ForestConfig(seed=args.seed, density_per_ha=args.density, size_x=args.size, size_y=args.size))
        tag = f"forest_s{args.seed}_d{int(args.density)}"
        forest.save(args.out / tag)
    traj = None
    if args.carrier:
        t_plan = time.perf_counter()
        path_xy = plan_path(forest, PathConfig(pattern=args.pattern, lane_spacing=args.lane_spacing))
        g = GaitConfig()
        gait = GaitConfig(step_hz=g.step_hz, bounce_m=g.bounce_m * args.gait_scale, roll_deg=g.roll_deg * args.gait_scale,
                          pitch_deg=g.pitch_deg * args.gait_scale, yaw_deg=g.yaw_deg * args.gait_scale)  # fmt: skip
        traj = build_trajectory(forest, path_xy, speed=args.speed, gait=gait, rate=args.imu_rate)
        noise = ImuNoise(seed=args.seed)
        gyro, acc = traj.angvel_b, traj.specific_force_b()
        if not args.no_imu_noise:
            gyro, acc = noise.apply(gyro, acc, traj.rate)
        print(f"[sensors_ros] carrier: {args.pattern} path {traj.length_m:.1f} m, {traj.t[-1]:.1f} s at {args.speed} m/s "
              f"(planned in {time.perf_counter() - t_plan:.1f} s); FAST-LIO IMU cov {noise.fast_lio_cov(traj.rate)}")  # fmt: skip
        sx, sy = float(traj.pos[0, 0]), float(traj.pos[0, 1])
    else:
        sx, sy = free_spawn_xy(forest)
    sz = float(forest.terrain.height(sx, sy))

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.physics_dt, device=args.device))
    stage = omni.usd.get_context().get_stage()
    t_build = time.perf_counter()
    scene_stats = build_forest(stage, forest)
    scene_stats["build_s"] = round(time.perf_counter() - t_build, 2)
    sim_utils.DistantLightCfg(intensity=2500.0, angle=0.5).func("/World/sun", sim_utils.DistantLightCfg(intensity=2500.0))
    sim.set_camera_view([sx - 3.0, sy - 3.0, sz + 2.5], [sx, sy, sz + 0.4])

    # robot + sensors ---------------------------------------------------------------------------
    cfg = HB50_CFG.replace(prim_path="/World/hb50")
    if traj is not None:
        # kinematic carrier: no gravity, no contacts; pose and velocity are written every step
        cfg.spawn = cfg.spawn.replace(
            rigid_props=cfg.spawn.rigid_props.replace(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        )
        cfg.init_state = cfg.init_state.replace(pos=tuple(map(float, traj.pos[0])), rot=tuple(map(float, traj.quat_wxyz[0])))
    else:
        cfg.init_state = cfg.init_state.replace(pos=(sx, sy, sz + STAND_HEIGHT + 0.03))
    robot = Articulation(cfg)
    imu = Imu(ImuCfg(prim_path="/World/hb50/body", gravity_bias=(0.0, 0.0, 9.81)))

    # In carrier mode the LiDAR hangs off a plain Xform posed exactly on the trajectory each step. Riding on
    # the articulation instead showed a ~0.45 deg pitch error (joint-drive reactions on the free-floating
    # base), which would make the rendered LiDAR pose disagree with the trajectory-derived IMU.
    body_path = "/World/hb50/body"
    if traj is not None:
        body_path = "/World/carrier"
        carrier_xf = UsdGeom.Xformable(stage.DefinePrim(body_path, "Xform"))
        op_t = carrier_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        op_q = carrier_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)

        def set_carrier(i: int) -> None:
            op_t.Set(Gf.Vec3d(*map(float, traj.pos[i])))
            w, x, y, z = map(float, traj.quat_wxyz[i])
            op_q.Set(Gf.Quatd(w, x, y, z))

        set_carrier(0)

    _, lidar_prim = omni.kit.commands.execute(
        "IsaacSensorCreateRtxLidar", path="lidar", parent=body_path, config="XT32_SD10",
        translation=Gf.Vec3d(0.0, 0.0, args.lidar_height), orientation=Gf.Quatd(1, 0, 0, 0),
        **{"omni:sensor:Core:auxOutputType": "FULL", "omni:sensor:Core:outputFrameOfReference": "SENSOR"},
    )  # fmt: skip
    lidar_path = str(lidar_prim.GetPath())
    rp = rep.create.render_product(lidar_path, [1, 1], name="lidar_rp", render_vars=["GenericModelOutput", "RtxSensorMetadata"])
    scan_ann = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
    scan_ann.initialize(outputIntensity=True, outputTimestamp=True, outputEmitterId=True)
    scan_ann.attach([rp.path])
    lidar_in_body = relative_pose(stage, lidar_path, body_path)
    print(f"[sensors_ros] forest {tag}: {scene_stats}; spawn ({sx:.2f}, {sy:.2f}, {sz:.2f}); lidar {lidar_path}")
    print(f"[sensors_ros] lidar in body: t={np.round(lidar_in_body[0], 4)} q(wxyz)={np.round(lidar_in_body[1], 4)}")

    ros = None if args.no_ros else RosPublisher(lidar_in_body, args.stamp_offset)

    sim.reset()
    dt = sim.get_physics_dt()
    target = robot.data.default_joint_pos.clone()
    if traj is not None:
        n_steps = int((traj.t[-1] if not args.seconds else min(args.seconds, traj.t[-1])) / dt)
        dev = robot.device
        gt_t, gt_pos, gt_quat, track_err = [], [], [], []
    else:
        seconds = 30.0 if args.seconds is None else args.seconds
        n_steps = int(seconds / dt) if seconds > 0 else None
    warmup = int(1.0 / dt)

    last_scan_key, scans, scan_pts, scan_spans, scan_times = None, 0, [], [], []
    k, t_wall0 = 0, None
    while app.is_running() and (n_steps is None or k < n_steps):
        if traj is not None:
            set_carrier(traj.index((k + 1) * dt))  # rendered at the end of this step
            i = traj.index(k * dt)
            robot.write_root_link_pose_to_sim(torch.tensor([[*traj.pos[i], *traj.quat_wxyz[i]]], dtype=torch.float32, device=dev))
            robot.write_root_link_velocity_to_sim(torch.tensor([[*traj.vel_w[i], *traj.angvel_w[i]]], dtype=torch.float32, device=dev))
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=True)
        robot.update(dt)
        if traj is None:
            imu.update(dt, force_recompute=True)
        k += 1
        t = k * dt
        if k == warmup:
            t_wall0, k0 = time.perf_counter(), k
        if traj is not None:
            j = traj.index(t)
            gt_t.append(t)
            gt_pos.append(traj.pos[j])
            gt_quat.append(traj.quat_wxyz[j])
            # how far the visual robot strays from the sensor carrier (not used for any metric)
            track_err.append(float(np.linalg.norm(robot.data.root_pos_w[0].cpu().numpy() - traj.pos[j])))

        if ros:
            ros.clock(t)
            if traj is None:
                d = imu.data
                ros.imu(t, d.quat_w[0].tolist(), d.ang_vel_b[0].tolist(), d.lin_acc_b[0].tolist())
            else:
                for j in range(traj.index(t - dt) + 1, traj.index(t) + 1):
                    ros.imu(float(traj.t[j]), None, gyro[j], acc[j])
            if traj is None:
                rd = robot.data
                ros.pose(t, rd.root_pos_w[0].tolist(), rd.root_quat_w[0].tolist(), rd.root_lin_vel_w[0].tolist(), rd.root_ang_vel_b[0].tolist())
            else:
                j = traj.index(t)
                ros.pose(t, traj.pos[j], traj.quat_wxyz[j], traj.vel_w[j], traj.angvel_b[j])

        data = scan_ann.get_data()
        if not data or "data" not in data or data["data"].size == 0:
            continue
        ts = data["timestamp"]
        key = (int(ts.min()), int(ts.max()))
        if key == last_scan_key:
            continue
        last_scan_key = key
        t_rel = point_times(data["data"], ts)
        span = float(t_rel.max())
        if k > warmup:
            dump_now = (args.dump_scan and scans == 0) or (
                args.dump_every > 0 and int((t - span) / args.dump_every) != int((t - span - 0.1) / args.dump_every))
            if dump_now:
                args.out.mkdir(parents=True, exist_ok=True)
                np.savez(args.out / (f"scan_{tag}.npz" if args.dump_every <= 0 else f"scan_{tag}_{t:08.3f}.npz"), xyz=data["data"], intensity=data["intensity"],
                         time=t_rel, ring=data["emitterId"], sim_t=t,
                         body_pos_w=(traj.pos[traj.index(t)] if traj is not None else robot.data.root_pos_w[0].cpu().numpy()),
                         body_quat_w=(traj.quat_wxyz[traj.index(t)] if traj is not None else robot.data.root_quat_w[0].cpu().numpy()),
                         lidar_in_body_t=lidar_in_body[0], lidar_in_body_q=lidar_in_body[1])  # fmt: skip
            scans += 1
            scan_pts.append(len(data["data"]))
            scan_spans.append(span)
            scan_times.append(t)
        if ros:
            # the scan just completed; its last point is ~now in sim time
            ros.points(t - span, data["data"], data["intensity"], t_rel, data["emitterId"].astype(np.uint16))

    sim_s = (k - k0) * dt if t_wall0 else 0.0
    wall = time.perf_counter() - t_wall0 if t_wall0 else float("nan")
    res = {
        "forest": tag,
        "stems": len(forest.trees),
        "scene": scene_stats,
        "physics_dt": dt,
        "sim_seconds_measured": sim_s,
        "realtime_factor": sim_s / wall if wall else None,
        "lidar_scans": scans,
        "lidar_rate_hz": scans / sim_s if sim_s else None,
        "lidar_points_per_scan_mean": float(np.mean(scan_pts)) if scan_pts else 0,
        "lidar_points_per_scan_min_max": [int(np.min(scan_pts)), int(np.max(scan_pts))] if scan_pts else None,
        "lidar_scan_span_ms_mean": 1e3 * float(np.mean(scan_spans)) if scan_spans else 0,
        "ros": not args.no_ros,
        "body_height_end_m": float(robot.data.root_pos_w[0, 2]) - sz,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if traj is not None:
        # ground truth = carrier pose at every physics step, i.e. what the LiDAR was rendered from (TUM: t x y z qx qy qz qw)
        P, Q = np.array(gt_pos), np.array(gt_quat)[:, [1, 2, 3, 0]]
        gt_t = np.array(gt_t) + args.stamp_offset  # same time base as the ROS stamps
        np.savetxt(args.out / "gt_body.tum", np.column_stack([gt_t, P, Q]), fmt="%.6f")
        from scipy.spatial.transform import Rotation as Rot

        P_l = P + Rot.from_quat(Q).apply(lidar_in_body[0])
        np.savetxt(args.out / "gt_lidar.tum", np.column_stack([gt_t, P_l, Q]), fmt="%.6f")
        res.update(
            carrier_path_m=traj.length_m,
            carrier_duration_s=float(traj.t[-1]),
            visual_robot_offset_max_m=float(np.max(track_err)),
            imu_rate_hz=traj.rate,
            imu_noise=None if args.no_imu_noise else {k_: v for k_, v in vars(noise).items() if k_ != "rng"},
            fast_lio_imu_cov=noise.fast_lio_cov(traj.rate),
            lidar_in_body_t=lidar_in_body[0].tolist(),
            stamp_offset_s=args.stamp_offset,
            gait_scale=args.gait_scale,
        )
    name = f"sensors_{tag}{'_noros' if args.no_ros else ''}.json"
    (args.out / name).write_text(json.dumps(res, indent=2))
    print("[sensors_ros] RESULT " + json.dumps(res))
    if ros:
        ros.close()


if __name__ == "__main__":
    main()
    app.close(wait_for_replicator=False, skip_cleanup=True)
