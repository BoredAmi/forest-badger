"""Sim-to-sim check: run an Isaac Lab (PhysX) HB50 policy in MuJoCo on MAB's own MJCF model.

    python hb_locomotion/sim2sim_mujoco.py --checkpoint logs/rsl_rl/hb50_flat/<run>/model_299.pt

Runs in the project venv (mujoco, CPU torch). Replicates the Isaac Lab velocity task's policy loop:
  observation (48): base lin vel (body), base ang vel (body), projected gravity, command (vx, vy, wz),
                    joint pos - default, joint vel, last action    (Isaac joint order, no scaling, no noise)
  action (12):      joint target = default + 0.25 * action, at 50 Hz
  low level:        PD torque kp=80, kd=3, clipped to +-24 Nm (the Isaac actuator), MuJoCo step 2 ms
MAB's MJCF also models joint friction (0.48 Nm) and damping (0.1) that the Isaac config does not; each
command is run with the MJCF as shipped and with those two removed, to separate friction from engine effects.
Rough-terrain policies with a height scan (Isaac Lab: sensor height - hit height - 0.5, clipped to +-1) are
supported on MuJoCo's flat ground plane: every ray reads body height - 0.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hb_locomotion.actor import load_actor  # noqa: E402
from hb_sim.hb50_pose import STAND_JOINT_POS  # noqa: E402

ISAAC_JOINTS = ["fl_j0", "fr_j0", "rl_j0", "rr_j0", "fl_j1", "fr_j1", "rl_j1", "rr_j1", "fl_j2", "fr_j2", "rl_j2", "rr_j2"]
KP, KD, TAU_MAX, ACTION_SCALE = 80.0, 3.0, 24.0, 0.25
POLICY_DT, SIM_DT = 0.02, 0.002


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip
    return R.T @ v


def run(actor, xml: Path, command, seconds: float, joint_friction: bool) -> dict:
    model = mujoco.MjModel.from_xml_path(str(xml))
    model.opt.timestep = SIM_DT
    if not joint_friction:
        model.dof_frictionloss[:] = 0.0
        model.dof_damping[6:] = 0.0
    data = mujoco.MjData(model)
    qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in ISAAC_JOINTS])
    vadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in ISAAC_JOINTS])
    aidx = np.array([model.actuator(n).id for n in ISAAC_JOINTS])
    default = np.array([STAND_JOINT_POS[n] for n in ISAAC_JOINTS])
    data.qpos[:3] = [0.0, 0.0, 0.36]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default
    mujoco.mj_forward(model, data)

    feet = [i for i in range(model.ngeom) if "foot" in model.geom(i).name]  # MAB's MJCF: feet are sphere geoms
    foot_names = [model.geom(i).name for i in feet]
    foot_log = []
    last_action = np.zeros(12)
    n_scan = actor[0].in_features - 48  # height-scan rays (0 for flat-ground policies)
    cmd = np.asarray(command, float)
    n_policy, sub = int(seconds / POLICY_DT), int(round(POLICY_DT / SIM_DT))
    vel_log, fell = [], False
    for k in range(n_policy):
        q = data.qpos[3:7]
        lin_b = quat_rotate_inverse(q, data.qvel[0:3])  # free-joint linear velocity is in the world frame
        ang_b = data.qvel[3:6]  # free-joint angular velocity is in the body frame
        grav_b = quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))
        obs = np.concatenate([lin_b, ang_b, grav_b, cmd, data.qpos[qadr] - default, data.qvel[vadr], last_action,
                              np.full(n_scan, np.clip(data.qpos[2] - 0.5, -1.0, 1.0))])  # fmt: skip
        with torch.no_grad():
            action = actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        target = default + ACTION_SCALE * action
        for _ in range(sub):
            tau = KP * (target - data.qpos[qadr]) - KD * data.qvel[vadr]
            data.ctrl[aidx] = np.clip(tau, -TAU_MAX, TAU_MAX)
            mujoco.mj_step(model, data)
        last_action = action
        if data.qpos[2] < 0.15 or grav_b[2] > -0.5:  # body on the ground or tilted past ~60 deg
            fell = True
            break
        if k * POLICY_DT >= 2.0:  # skip the first 2 s (start-up transient)
            vel_log.append([lin_b[0], lin_b[1], ang_b[2]])
            foot_log.append(data.geom_xpos[feet, 2].copy())
    v = np.array(vel_log) if vel_log else np.full((1, 3), np.nan)
    # gait: a foot is in contact when its body origin is within 4 cm of the ground plane (foot radius ~2 cm)
    fz = np.array(foot_log) if foot_log else np.zeros((1, len(feet)))
    contact = fz < 0.04
    dur = max(len(fz) * POLICY_DT, POLICY_DT)
    gait = {n: {"contact": round(float(contact[:, i].mean()), 2),
                "touchdowns_per_s": round(float(np.sum(np.diff(contact[:, i].astype(int)) == 1) / dur), 2)}
            for i, n in enumerate(foot_names)}  # fmt: skip
    return {
        "command": list(cmd), "joint_friction": joint_friction, "fell": fell, "seconds": seconds,
        "mean_vx_vy_wz": v.mean(0).round(3).tolist(),
        "tracking_rmse_xy": float(np.sqrt(np.mean(np.sum((v[:, :2] - cmd[:2]) ** 2, axis=1)))),
        "tracking_rmse_wz": float(np.sqrt(np.mean((v[:, 2] - cmd[2]) ** 2))),
        "distance_m": float(np.hypot(*data.qpos[:2])),
        "gait": gait,
    }  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--xml", type=Path, default=Path.home() / "isaac/robot_models/mujoco/hb50/scene.xml")
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    actor = load_actor(a.checkpoint)
    # the last three are what hb_sim/follower.py sends: cruise with steering, and the tight lane-end turns
    commands = [(0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.3, 0.3, 0.0), (-0.5, 0.0, 0.0),
                (0.5, 0.0, 0.3), (0.3, 0.0, 0.8), (0.3, 0.0, -0.8)]
    results = []
    for fr in (True, False):
        for c in commands:
            r = run(actor, a.xml, c, a.seconds, fr)
            results.append(r)
            print(f"friction={'MJCF' if fr else 'off '} cmd vx,vy,wz={c}: {'FELL' if r['fell'] else 'ok  '} "
                  f"mean {r['mean_vx_vy_wz']} | RMSE xy {r['tracking_rmse_xy']:.3f} m/s, wz {r['tracking_rmse_wz']:.3f} rad/s | "
                  "contact/touchdowns " + " ".join(f"{n.split('_')[0]} {g['contact']:.2f}/{g['touchdowns_per_s']:.1f}" for n, g in r["gait"].items()))  # fmt: skip
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"checkpoint": str(a.checkpoint), "results": results}, indent=2))


if __name__ == "__main__":
    main()
