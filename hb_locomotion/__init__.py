"""M5: HB50 locomotion policies in Isaac Lab 2.3 (rsl_rl PPO).

Tasks are registered by `hb_locomotion.register.register()` with string entry points, so registering does not
need a running simulator; `train.py` / `play.py` register and then hand over to Isaac Lab's stock rsl_rl
scripts. Importing the package itself pulls in nothing heavy, so `hb_locomotion.actor` also works outside the
Isaac env (MuJoCo sim2sim in the project venv).
"""
