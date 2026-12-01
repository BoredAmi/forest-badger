"""Velocity command generator with explicit turn-in-place episodes.

Isaac Lab's UniformVelocityCommand samples v_x, v_y uniformly in [-1, 1] m/s, so only about 0.8 % of commands
have |v_xy| < 0.1 m/s, and with heading control on for every env the yaw-rate command decays as the heading is
reached. Pure turning is then almost never trained: the first HB50 policies stood still on turn-in-place
commands, even with the stepping reward ungated for yaw (hb_locomotion/rewards.py).

Here a fraction `rel_turn_envs` of resampled commands is a pure turn: zero linear velocity and a yaw rate drawn
uniformly with magnitude in `turn_rate_range`, held constant (heading control off for those envs).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    cfg: TurnInPlaceVelocityCommandCfg

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        turn = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_turn_envs
        ids = env_ids[turn]
        if len(ids) == 0:
            return
        lo, hi = self.cfg.turn_rate_range
        rate = torch.empty(len(ids), device=self.device).uniform_(lo, hi)
        sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
        self.vel_command_b[ids, :2] = 0.0
        self.vel_command_b[ids, 2] = rate * sign
        self.is_heading_env[ids] = False
        self.is_standing_env[ids] = False


@configclass
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = TurnInPlaceVelocityCommand

    rel_turn_envs: float = 0.15
    """Fraction of resampled commands that are pure turns (zero linear velocity)."""

    turn_rate_range: tuple[float, float] = (0.3, 1.0)
    """Magnitude range of the pure-turn yaw rate (rad/s); the sign is random."""


def with_turn_in_place(base: UniformVelocityCommandCfg, **kwargs) -> TurnInPlaceVelocityCommandCfg:
    """Copy of an existing UniformVelocityCommandCfg (ranges, visualisers, ...) as a turn-in-place command."""
    cfg = TurnInPlaceVelocityCommandCfg(asset_name=base.asset_name, resampling_time_range=base.resampling_time_range)
    for k, v in vars(base).items():
        if k != "class_type":
            setattr(cfg, k, v)
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg
