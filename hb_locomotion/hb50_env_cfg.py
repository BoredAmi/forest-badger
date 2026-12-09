"""HB50 velocity-tracking environments, built on Isaac Lab's LocomotionVelocityRoughEnvCfg.

Forest variant: Isaac Lab's rough terrain mix without stairs, with more irregular ground (stand-ins for roots,
litter and small logs) and slopes up to ~22 deg. Reward and randomisation settings follow the Unitree Go2 config
(similar mass class and leg length: HB50 0.22 + 0.22 m, Go2 0.213 + 0.213 m).
"""

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab.terrains as terrain_gen
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot import mdp as spot_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from hb_locomotion.commands import with_turn_in_place
from hb_locomotion.rewards import feet_air_time_incl_yaw
from hb_sim.hb50_cfg import HB50_CFG

FOREST_TERRAINS = {
    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        proportion=0.3, grid_width=0.45, grid_height_range=(0.025, 0.12), platform_width=2.0
    ),
    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
        proportion=0.3, noise_range=(0.01, 0.08), noise_step=0.01, border_width=0.25
    ),
    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=0.2, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
    ),
    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        proportion=0.2, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
    ),
}


@configclass
class HB50ForestEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = HB50_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/body"
        self.scene.terrain.terrain_generator.sub_terrains = dict(FOREST_TERRAINS)

        self.actions.joint_pos.scale = 0.25

        self.events.push_robot = None
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)
        self.events.add_base_mass.params["asset_cfg"].body_names = "body"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "body"
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.base_com = None

        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.feet_air_time.weight = 0.01
        self.rewards.undesired_contacts = None
        self.rewards.dof_torques_l2.weight = -0.0002
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.dof_acc_l2.weight = -2.5e-7

        self.terminations.base_contact.params["sensor_cfg"].body_names = "body"


@configclass
class HB50ForestEnvCfg_PLAY(HB50ForestEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class HB50FlatEnvCfg(HB50ForestEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.feet_air_time.weight = 0.25
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.curriculum.terrain_levels = None


@configclass
class HB50FlatTurnEnvCfg(HB50FlatEnvCfg):
    """Flat task with 15 % pure turn commands and the stepping reward active for them (turn in place)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time.func = feet_air_time_incl_yaw
        self.commands.base_velocity = with_turn_in_place(self.commands.base_velocity)


@configclass
class HB50ForestTurnEnvCfg(HB50ForestEnvCfg):
    """Forest task with 15 % pure turn commands and the stepping reward active for them (turn in place).

    The stepping reward is raised from Go2's rough-terrain 0.01 to 0.1: at 0.01 the forest policy met commands
    <= 0.4 m/s by standing still and fell when starting to step at 0.5 m/s (MuJoCo sim2sim).
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time.func = feet_air_time_incl_yaw
        self.rewards.feet_air_time.weight = 0.1
        self.commands.base_velocity = with_turn_in_place(self.commands.base_velocity)


@configclass
class HB50FlatEnvCfg_PLAY(HB50FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class HB50ForestGaitEnvCfg(HB50ForestTurnEnvCfg):
    """Forest + turn task with gait shaping.

    The forest + turn policy (stock Go2/Isaac Lab rewards) learned a three-legged shuffle: in a 120 s walk the
    rear-left foot never touched the ground (0.24 m up, hip splayed +0.36 rad), the front-left foot never lifted,
    and only the front-right leg stepped. Nothing in the reward asked for all four feet to step. Added, from Isaac
    Lab's Spot task: a trot reward (diagonal pairs in sync, the two pairs out of phase), a penalty on unequal
    air/contact times across the feet, and a penalty on joint deviation from the standing pose (5x when standing).
    Spot's foot-clearance term is left out: it targets an absolute foot height, which is wrong on slopes.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.gait = RewardTermCfg(
            func=spot_mdp.GaitReward,
            weight=2.0,
            params={
                "std": 0.1,
                "max_err": 0.2,
                "velocity_threshold": 0.3,
                "synced_feet_pair_names": (("fl_foot", "rr_foot"), ("fr_foot", "rl_foot")),
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("contact_forces"),
            },
        )
        self.rewards.air_time_variance = RewardTermCfg(
            func=spot_mdp.air_time_variance_penalty,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        self.rewards.joint_pos = RewardTermCfg(
            func=spot_mdp.joint_position_penalty,
            weight=-0.4,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stand_still_scale": 5.0, "velocity_threshold": 0.3},
        )


@configclass
class HB50ForestGaitEnvCfg_PLAY(HB50ForestGaitEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
