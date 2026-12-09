"""Gym registration of the HB50 velocity-tracking tasks (no simulator imports here)."""

import gymnasium as gym

_ENV = "hb_locomotion.hb50_env_cfg"
_AGENT = "hb_locomotion.agents"
TASKS = {
    "HB-Velocity-Flat-HB50-v0": (f"{_ENV}:HB50FlatEnvCfg", f"{_AGENT}:HB50FlatPPORunnerCfg"),
    "HB-Velocity-Flat-HB50-Play-v0": (f"{_ENV}:HB50FlatEnvCfg_PLAY", f"{_AGENT}:HB50FlatPPORunnerCfg"),
    "HB-Velocity-Forest-HB50-v0": (f"{_ENV}:HB50ForestEnvCfg", f"{_AGENT}:HB50ForestPPORunnerCfg"),
    "HB-Velocity-Forest-HB50-Play-v0": (f"{_ENV}:HB50ForestEnvCfg_PLAY", f"{_AGENT}:HB50ForestPPORunnerCfg"),
    # stepping reward also active for pure turn commands (turn-in-place fix)
    "HB-Velocity-FlatTurn-HB50-v0": (f"{_ENV}:HB50FlatTurnEnvCfg", f"{_AGENT}:HB50FlatTurnPPORunnerCfg"),
    "HB-Velocity-ForestTurn-HB50-v0": (f"{_ENV}:HB50ForestTurnEnvCfg", f"{_AGENT}:HB50ForestTurnPPORunnerCfg"),
    # gait shaping: trot reward, air-time balance, joint deviation (the forest-turn policy walked on three legs)
    "HB-Velocity-ForestGait-HB50-v0": (f"{_ENV}:HB50ForestGaitEnvCfg", f"{_AGENT}:HB50ForestGaitPPORunnerCfg"),
    "HB-Velocity-ForestGait-HB50-Play-v0": (f"{_ENV}:HB50ForestGaitEnvCfg_PLAY", f"{_AGENT}:HB50ForestGaitPPORunnerCfg"),
}


def register() -> None:
    for task, (env_cfg, agent_cfg) in TASKS.items():
        if task in gym.registry:
            continue
        gym.register(
            id=task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": env_cfg, "rsl_rl_cfg_entry_point": agent_cfg},
        )
