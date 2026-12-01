"""Register the HB50 tasks, then run Isaac Lab's stock rsl_rl train script with the same arguments.

    python hb_locomotion/train.py --task HB-Velocity-Flat-HB50-v0 --headless --num_envs 2048

Run inside the Isaac env from the repo root (logs go to ./logs/rsl_rl/<experiment>/).
"""

import os
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hb_locomotion.register import register  # noqa: E402

register()
script = Path(os.environ.get("ISAACLAB_PATH", Path.home() / "isaac" / "IsaacLab")) / "scripts/reinforcement_learning/rsl_rl/train.py"
sys.path.insert(0, str(script.parent))  # the stock script imports cli_args from its own directory
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name="__main__")
