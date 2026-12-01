"""M5: HB50 locomotion policies in Isaac Lab 2.3 (rsl_rl PPO).

Tasks are registered by `register()` with string entry points, so registering does not need a running
simulator; `train.py` / `play.py` register and then hand over to Isaac Lab's stock rsl_rl scripts.
"""

from .register import register

__all__ = ["register"]
