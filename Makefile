PY := PYTHONPATH=. python3
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1

.PHONY: test synthetic synthetic-noise world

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
