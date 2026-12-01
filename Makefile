# project venv (KISS-ICP, evo, rosbags) if present, else system python
PYBIN := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PY := env -u PYTHONPATH PYTHONPATH=. $(PYBIN)
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1

.PHONY: test synthetic synthetic-noise world hb50-usd stand-test sensors sensors-bench forest-usd rviz \
        venv fast-lio m2-run m2-batch m2-policy m2-summary pose-sensitivity

# --- ROS terminal (system Humble sourced, NOT the Isaac env) ---
rviz:
	rviz2 -d hb_sim/rviz/m0.rviz --ros-args -p use_sim_time:=true

# --- Isaac targets: run inside the Isaac env (`isaac` shell function) ---
hb50-usd:
	bash hb_sim/build_hb50_usd.sh

stand-test:
	PYTHONUNBUFFERED=1 python hb_sim/scripts/stand_test.py --pose stand
	PYTHONUNBUFFERED=1 python hb_sim/scripts/stand_test.py --pose mab

# HB50 + XT32 + IMU in a forest, publishing to ROS 2 (DURATION=0 runs until the window closes)
DURATION ?= 0
sensors:
	. hb_sim/ros_env.sh && PYTHONUNBUFFERED=1 python hb_sim/scripts/sensors_ros.py --gui --seconds $(DURATION) --density $(DENSITY)

forest-usd:
	PYTHONUNBUFFERED=1 python hb_sim/scripts/export_forest_usd.py --seed $(SEED) --density $(DENSITY)

sensors-bench:
	PYTHONUNBUFFERED=1 python hb_sim/scripts/sensors_ros.py --no-ros --seconds 20 --density $(DENSITY)

# --- M2 / M3 (run from a normal terminal; the scripts switch environments themselves) ---
venv:
	env -u PYTHONPATH /usr/bin/python3 -m venv .venv && env -u PYTHONPATH .venv/bin/pip install -e '.[dev]' kiss-icp evo rosbags

fast-lio:
	bash mapping/setup_fast_lio.sh

# one carrier run + FAST-LIO2 + KISS-ICP + maps: make m2-run SEED=1 DENSITY=300
m2-run:
	bash mapping/run_m2.sh $(SEED) $(DENSITY)

m2-batch:
	bash mapping/run_m2_batch.sh

# the same pipeline, but the HB50 walks the path with an RL policy (M5):
#   make m2-policy SEED=1 DENSITY=300 POLICY=logs/rsl_rl/hb50_forest_turn/<run>/model_1499.pt
m2-policy:
	RUN_DIR=$(CURDIR)/experiments/results/m2/s$(SEED)_d$(DENSITY)_policy bash mapping/run_m2.sh $(SEED) $(DENSITY) --policy $(abspath $(POLICY))

m2-summary:
	$(PY) eval/summarize_m2.py

# needs a run kept with KEEP_BAG=1: make pose-sensitivity RUN=experiments/results/m2/pilot
pose-sensitivity:
	$(PY) eval/pose_sensitivity.py --run $(RUN) --out experiments/results/m3/pose_sensitivity_$(notdir $(RUN)).json

# --- plain Python targets ---

test:
	$(PY) -m pytest -q

# geometric scan proxy, world frame (upper bound, no odometry drift)
synthetic:
	$(PY) eval/run_synthetic.py --seeds 1 2 3 --densities 300 600 --out experiments/results/synthetic

synthetic-noise:
	$(PY) eval/run_synthetic.py --seeds 1 2 3 --densities 600 --noise 0.03 --out experiments/results/synthetic_noise3cm

# single world: make world SEED=1 DENSITY=500
SEED ?= 1
DENSITY ?= 500
world:
	$(PY) -m forestgen --seed $(SEED) --density $(DENSITY) --out experiments/results/world_s$(SEED)_d$(DENSITY) --scan
