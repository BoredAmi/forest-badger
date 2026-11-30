"""Isaac Lab 2.3 articulation config for the MAB HB50 quadruped.

Ported from robot_models/usd/hb50/isaaclab/hb50_cfg.py (written against the Isaac Lab 3.0 API):
- isaaclab_physx schema classes  -> sim_utils.RigidBodyPropertiesCfg / ArticulationRootPropertiesCfg
- joint_effort_limit / joint_velocity_limit -> effort_limit_sim / velocity_limit_sim
- the placeholder stand pose (marked TODO upstream) is replaced by STAND_JOINT_POS below.

STAND_JOINT_POS was solved with forward kinematics from the URDF: hip joints at zero and every foot
directly below its thigh pivot (x = +-0.2005 m, y = +-0.151 m) with the foot centre 0.32 m below the
body origin, so the commanded stance is 0.34 m and the support polygon is centred under the body.
Left/right legs have mirrored joint signs. MAB_PLACEHOLDER_JOINT_POS is kept for comparison.

Measured with hb_sim/scripts/stand_test.py (flat ground, PD kp=80 kd=3, 5 s, total mass 17.27 kg —
URDF 17.11 kg plus ~40 g per foot that PhysX derives from the massless foot spheres):
    stand pose: body 0.321 m, pitch -1.2 deg, peak torque 12.1 Nm (50 % of limit)
    MAB pose:   body 0.287 m, pitch +1.0 deg, peak torque  9.0 Nm
Both stand. The ~2 cm sag below the commanded 0.34 m is PD compliance under load (about 12 Nm / 80 Nm/rad),
which a locomotion policy compensates for.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

HB50_USD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "hb50", "hb50.usd")

STAND_HEIGHT = 0.34  # m, body origin above flat ground

STAND_JOINT_POS = {
    "fr_j0": 0.0, "fr_j1": 0.8142, "fr_j2": -1.4015,
    "fl_j0": 0.0, "fl_j1": -0.8142, "fl_j2": 1.4015,
    "rl_j0": 0.0, "rl_j1": -0.8142, "rl_j2": 1.4015,
    "rr_j0": 0.0, "rr_j1": 0.8142, "rr_j2": -1.4015,
}  # fmt: skip

MAB_PLACEHOLDER_JOINT_POS = {
    "fr_j0": 0.0, "fr_j1": 0.5, "fr_j2": -1.2,
    "fl_j0": 0.0, "fl_j1": -0.5, "fl_j2": 1.2,
    "rl_j0": 0.0, "rl_j1": -0.5, "rl_j2": 1.2,
    "rr_j0": 0.0, "rr_j1": 0.5, "rr_j2": -1.2,
}  # fmt: skip

HB50_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=HB50_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, STAND_HEIGHT + 0.02),
        joint_pos=STAND_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # values from MAB's config / URDF limits (24 Nm, 20 rad/s)
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_j[0-2]"],
            effort_limit_sim=24.0,
            velocity_limit_sim=20.0,
            stiffness=80.0,
            damping=3.0,
            armature=0.0094,
        ),
    },
)
"""HB50 with implicit PD position control, spawned in the stand pose."""
