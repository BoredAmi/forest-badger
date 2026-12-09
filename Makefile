# project venv (KISS-ICP, evo, rosbags) if present, else system python
PYBIN := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PY := env -u PYTHONPATH PYTHONPATH=. $(PYBIN)
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1

.PHONY: test synthetic synthetic-noise world hb50-usd stand-test sensors sensors-bench forest-usd rviz \
        venv fast-lio m2-run m2-batch m2-policy m2-summary pose-sensitivity m4-laut m4-clutter demo-video m2-policy-init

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

m2-policy-init:  # all six policy plots with FAST-LIO2 started after the robot settles (sim t = 1 s), ~8 h
	bash mapping/run_policy_init_batch.sh | tee -a experiments/results/m2/policy_init_batch.log
	$(PY) eval/compare_fastlio_init.py | tee experiments/results/m2/fastlio_init_compare.md

m2-summary:
	$(PY) eval/summarize_m2.py

# needs a run kept with KEEP_BAG=1: make pose-sensitivity RUN=experiments/results/m2/pilot
pose-sensitivity:
	$(PY) eval/pose_sensitivity.py --run $(RUN) --out experiments/results/m3/pose_sensitivity_$(notdir $(RUN)).json

# real scans (M4): LAUT unzipped in ~/datasets/laut (see datasets/README.md); resumes, skips plots already scored
LAUT := experiments/results/m4
m4-laut:
	mkdir -p $(LAUT)
	$(PY) eval/eval_laut.py --scanner PLS --out $(LAUT)/laut_pls.json | tee $(LAUT)/laut_pls.log
	$(PY) eval/eval_laut.py --scanner TLS --out $(LAUT)/laut_tls.json | tee $(LAUT)/laut_tls.log
	$(PY) eval/eval_laut.py --scanner PLS --config sim --out $(LAUT)/laut_pls_simcfg.json | tee $(LAUT)/laut_pls_simcfg.log
	$(PY) eval/eval_laut.py --scanner PLS --config simtuned --out $(LAUT)/laut_pls_simtuned.json | tee $(LAUT)/laut_pls_simtuned.log
	$(PY) eval/eval_laut.py --scanner TLS --config simtuned --out $(LAUT)/laut_tls_simtuned.json | tee $(LAUT)/laut_tls_simtuned.log
	$(PY) eval/eval_laut.py --scanner PLS --config simfloor --out $(LAUT)/laut_pls_simfloor.json | tee $(LAUT)/laut_pls_simfloor.log
	$(PY) eval/eval_laut.py --scanner TLS --config simfloor --out $(LAUT)/laut_tls_simfloor.json | tee $(LAUT)/laut_tls_simfloor.log
	$(PY) eval/make_figures.py m4 $(LAUT) docs/figures/

m4-clutter:
	mkdir -p $(LAUT)
	$(PY) eval/clutter_study.py --out $(LAUT)/clutter_study.json | tee $(LAUT)/clutter_study.log
	$(PY) eval/clutter_study.py --laut-dbh --out $(LAUT)/clutter_study_lautdbh.json | tee $(LAUT)/clutter_study_lautdbh.log
	$(PY) eval/clutter_study.py --gate-grid --out $(LAUT)/clutter_gate_grid.json | tee $(LAUT)/clutter_gate_grid.log
	$(PY) eval/clutter_study.py --gate-grid --floor-k 1.5 --out $(LAUT)/clutter_gate_grid_floor.json | tee $(LAUT)/clutter_gate_grid_floor.log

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

demo-video:
	$(PY) eval/make_demo_video.py --run experiments/results/m2/s1_d800_policy_gait_shrub_clutter \
		--stems inventory_fast_lio_real_floor.stems.csv --out docs/media/demo_map.mp4
