"""HB50 stand pose and height (no Isaac imports, so MuJoCo / plain-Python tools can use it).

See hb50_cfg.py for how the pose was solved and measured.
"""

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
