"""Load the actor MLP of an rsl_rl checkpoint as a plain torch module (no rsl_rl / Isaac Lab needed).

The Isaac Lab velocity tasks here use no observation normalisation (actor_obs_normalization: false), so the
actor is the whole policy: observation -> action (joint target = default + 0.25 * action).
"""

from __future__ import annotations

from pathlib import Path

import torch


def load_actor(path: Path | str) -> torch.nn.Sequential:
    sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    layers, i = [], 0
    while f"actor.{i}.weight" in sd:
        w, b = sd[f"actor.{i}.weight"], sd[f"actor.{i}.bias"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data, lin.bias.data = w, b
        layers.append(lin)
        if f"actor.{i + 2}.weight" in sd:
            layers.append(torch.nn.ELU())
        i += 2
    return torch.nn.Sequential(*layers).eval()
