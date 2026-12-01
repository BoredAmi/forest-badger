"""Reward terms changed from Isaac Lab's locomotion defaults."""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor


def feet_air_time_incl_yaw(env, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """Isaac Lab's feet_air_time, but also active for pure turn commands.

    The stock term is zeroed when |v_xy command| <= 0.1 m/s, so a pure yaw command never rewards stepping. The
    first HB50 flat policy then learned to stand still instead of turning in place (yaw error 0.45 rad/s in
    Isaac; no turning at all in the MuJoCo sim2sim check). Here the gate is |v_xy| > 0.1 OR |w_z| > 0.1.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    cmd = env.command_manager.get_command(command_name)
    reward *= (torch.norm(cmd[:, :2], dim=1) > 0.1) | (torch.abs(cmd[:, 2]) > 0.1)
    return reward
