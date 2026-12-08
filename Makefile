CONFIG ?= configs/default.yaml
VIEW ?= global
FOLD ?= 0
SET ?=
export PYTHONPATH := src

.PHONY: test templates train train-all stack submit

test:
	python -m pytest -q tests

templates:
	python scripts/build_templates.py --config $(CONFIG)

train:
	python -m freuid.train --config $(CONFIG) --view $(VIEW) --fold $(FOLD) $(if $(SET),--set $(SET))

train-all:
	CONFIG=$(CONFIG) bash scripts/run_all.sh

stack:
	python -m freuid.stack --runs runs

submit:
	python -m freuid.infer --config $(CONFIG) --runs runs --out submission.csv $(if $(SET),--set $(SET))
