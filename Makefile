PY := PYTHONPATH=. python3
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1

.PHONY: test synthetic synthetic-noise world hb50-usd stand-test sensors sensors-bench forest-usd rviz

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
