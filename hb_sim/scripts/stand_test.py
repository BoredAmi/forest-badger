"""M0 check: does HB50 stand in its default pose under PD control?

    python hb_sim/scripts/stand_test.py --pose stand            # headless by default
    python hb_sim/scripts/stand_test.py --pose mab --gui         # MAB's placeholder pose, with viewer

Drops the robot from 2 cm above its stand height, holds the pose for --seconds, and reports body
height, roll/pitch, peak joint torque vs the 24 Nm limit, and the final body speed. Writes JSON to
experiments/results/m0/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--pose", choices=["stand", "mab"], default="stand")
parser.add_argument("--seconds", type=float, default=5.0)
parser.add_argument("--gui", action="store_true", help="open the viewer (default: headless)")
parser.add_argument("--out", type=Path, default=REPO / "experiments" / "results" / "m0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = not args.gui
app = AppLauncher(args).app

# --- everything below needs the running app ---------------------------------------------------
import math  # noqa: E402

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.utils.math import euler_xyz_from_quat  # noqa: E402

from hb_sim.hb50_cfg import HB50_CFG, MAB_PLACEHOLDER_JOINT_POS, STAND_HEIGHT, STAND_JOINT_POS  # noqa: E402

TORQUE_LIMIT = 24.0
SETTLE_S = 1.0


def wrap(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2 * math.pi) - math.pi


def main() -> None:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args.device))
    sim.set_camera_view([1.2, 1.2, 0.8], [0.0, 0.0, 0.25])
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))

    pose = STAND_JOINT_POS if args.pose == "stand" else MAB_PLACEHOLDER_JOINT_POS
    cfg = HB50_CFG.replace(prim_path="/World/hb50")
    cfg.init_state = cfg.init_state.replace(joint_pos=pose)
    robot = Articulation(cfg)

    sim.reset()
    print(f"[stand_test] joints: {robot.joint_names}")
    print(f"[stand_test] bodies: {robot.body_names}")
    print(f"[stand_test] mass: {float(robot.root_physx_view.get_masses().sum()):.2f} kg")

    dt = sim.get_physics_dt()
    steps = int(args.seconds / dt)
    target = robot.data.default_joint_pos.clone()
    z, roll, pitch, tau = [], [], [], []
    t0 = time.perf_counter()
    for k in range(steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=not args.headless)
        robot.update(dt)
        if k * dt >= SETTLE_S:
            r, p, _ = euler_xyz_from_quat(robot.data.root_quat_w)
            z.append(float(robot.data.root_pos_w[0, 2]))
            roll.append(float(wrap(r)[0]))
            pitch.append(float(wrap(p)[0]))
            tau.append(float(robot.data.applied_torque.abs().max()))
    wall = time.perf_counter() - t0

    final_speed = float(robot.data.root_lin_vel_w[0].norm())
    res = {
        "pose": args.pose,
        "sim_seconds": args.seconds,
        "body_height_mean_m": sum(z) / len(z),
        "body_height_target_m": STAND_HEIGHT,
        "roll_max_deg": math.degrees(max(map(abs, roll))),
        "pitch_mean_deg": math.degrees(sum(pitch) / len(pitch)),
        "pitch_max_deg": math.degrees(max(map(abs, pitch))),
        "peak_joint_torque_Nm": max(tau),
        "torque_limit_Nm": TORQUE_LIMIT,
        "final_body_speed_mps": final_speed,
        "realtime_factor": args.seconds / wall,
    }
    res["stands"] = (
        res["body_height_mean_m"] > 0.25
        and res["roll_max_deg"] < 5
        and res["pitch_max_deg"] < 5
        and final_speed < 0.02
    )
    res["torque_headroom_ok"] = res["peak_joint_torque_Nm"] < 0.8 * TORQUE_LIMIT

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"stand_{args.pose}.json").write_text(json.dumps(res, indent=2))
    print("[stand_test] RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
    # Results are on disk; a graceful Kit shutdown can hang for minutes on async shader compilation.
    app.close(wait_for_replicator=False, skip_cleanup=True)
