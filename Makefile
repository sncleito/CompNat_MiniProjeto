SHELL := /bin/bash
.SHELLFLAGS := -eo pipefail -c
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1

JOBS ?= $(shell nproc)
SEEDS ?= 30
SET ?= pilot
METHODS ?= nominal,strict,averaged,milp,random,ga,decoder
INSTANCES ?= all
PARAMS_FILE := results/irace/best_params.json
PARAMS = $(if $(wildcard $(PARAMS_FILE)),--params-file $(PARAMS_FILE))
DISJOINT_METHODS := nominal,strict,averaged,milp,random,ga,decoder
OVERLAP_METHODS := nominal,averaged,safe,random,nested,coevo,decoder
UPGRADE_MATCH := _n400_.*_i0$$
UPGRADE_METHODS ?= averaged,milp,decoder,random_weights,starts_ls,subgradient,gurobi,gurobi_avg,gurobi_dec
UPGRADE_SEEDS ?= 5
UPGRADE_DIVISOR ?= 1.6
UPGRADE_NAME ?= upgrade_d$(UPGRADE_DIVISOR)

.PHONY: test environment instances tuning-list pilot scale main overlap run report summary figures engagement flowchart figure1 landscape realtime coverage sprint tuning-overlap-list check-coevo tune-coevo retest-coevo retest-highs retest-highs-upgrade validation upgrade upgrade-report clean

test:
	python3 -m pytest

environment:
	mkdir -p results/environment
	python3 --version > results/environment/python.txt
	uv pip freeze --python "$$(command -v python3)" > results/environment/python-packages.txt
	Rscript -e 'cat(R.version.string, "\n")' > results/environment/r.txt
	Rscript -e 'cat(as.character(packageVersion("irace")), "\n")' > results/environment/irace.txt
	nproc > results/environment/cpus.txt
	echo "$$RAP_COMMIT" > results/environment/commit.txt

instances:
	python3 -m scripts.generate --set tuning
	python3 -m scripts.generate --set main
	python3 -m scripts.generate --set overlap

tuning-list:
	grep ",tuning," data/instances/manifest.csv | cut -d, -f1 | sed 's/$$/.npz/' > data/instances/tuning_instances.txt

tuning-overlap-list:
	test -n "$$(grep ',tuning_overlap,' data/instances/manifest.csv)" || python3 -m scripts.generate --set tuning_overlap
	grep ",tuning_overlap," data/instances/manifest.csv | cut -d, -f1 | sed 's/$$/.npz/' > data/instances/tuning_overlap_instances.txt

check-coevo: tuning-overlap-list
	RAP_TARGET_METHOD=coevo irace --scenario irace/scenario.txt --parameter-file $(CURDIR)/irace/parameters_coevo.txt \
		--train-instances-file $(CURDIR)/data/instances/tuning_overlap_instances.txt --check

tune-coevo: tuning-overlap-list
	mkdir -p results/irace/coevo
	RAP_TARGET_METHOD=coevo irace --scenario irace/scenario.txt --parameter-file $(CURDIR)/irace/parameters_coevo.txt \
		--train-instances-file $(CURDIR)/data/instances/tuning_overlap_instances.txt \
		--exec-dir $(CURDIR)/results/irace/coevo --parallel $(JOBS) | tee results/irace/coevo/irace.out
	python3 -m scripts.irace_best --method coevo --log results/irace/coevo/irace.out --into $(PARAMS_FILE)

retest-coevo:
	python3 -m scripts.drop_method --set overlap --method coevo
	$(MAKE) run SET=overlap METHODS=coevo INSTANCES=overlap

retest-highs:
	python3 -m scripts.drop_method --set main --method milp
	python3 -m scripts.drop_method --set overlap --method safe
	$(MAKE) run SET=main METHODS=milp INSTANCES=disjoint
	$(MAKE) run SET=overlap METHODS=safe INSTANCES=overlap

retest-highs-upgrade:
	python3 -m scripts.drop_method --set $(UPGRADE_NAME) --method milp
	$(MAKE) upgrade UPGRADE_METHODS=milp,milp_rsome

upgrade:
	python3 -m scripts.batch --set main --match '$(UPGRADE_MATCH)' --methods $(UPGRADE_METHODS) --seeds $(UPGRADE_SEEDS) \
		--budget-divisor $(UPGRADE_DIVISOR) --pin --jobs $(JOBS) $(PARAMS) --out results/raw/$(UPGRADE_NAME).jsonl \
		--history-dir results/history/$(UPGRADE_NAME) --history-seeds $(UPGRADE_SEEDS)
	$(MAKE) upgrade-report

upgrade-report:
	python3 -m scripts.upgrade_report --name $(UPGRADE_NAME)

validation:
	python3 -m scripts.tuning_validation --jobs $(JOBS) $(VALIDATION)

check-%: tuning-list
	RAP_TARGET_METHOD=$* irace --scenario irace/scenario.txt --parameter-file $(CURDIR)/irace/parameters_$*.txt --check

tune-%: tuning-list
	mkdir -p results/irace/$*
	RAP_TARGET_METHOD=$* irace --scenario irace/scenario.txt --parameter-file $(CURDIR)/irace/parameters_$*.txt \
		--exec-dir $(CURDIR)/results/irace/$* --parallel $(JOBS) | tee results/irace/$*/irace.out
	python3 -m scripts.irace_best --method $* --log results/irace/$*/irace.out --into $(PARAMS_FILE)

pilot:
	python3 -m scripts.generate --set pilot
	$(MAKE) run SET=pilot METHODS=$(DISJOINT_METHODS) SEEDS=3

scale:
	python3 -m scripts.generate --set scale
	$(MAKE) run SET=scale METHODS=nominal,averaged,milp,ga,decoder INSTANCES=disjoint SEEDS=3
	$(MAKE) run SET=scale METHODS=nominal,safe,nested,coevo INSTANCES=overlap SEEDS=3

main:
	$(MAKE) run SET=main METHODS=$(DISJOINT_METHODS)

overlap:
	$(MAKE) run SET=overlap METHODS=$(OVERLAP_METHODS)

run:
	python3 -m scripts.batch --set $(SET) --methods $(METHODS) --instances $(INSTANCES) --seeds $(SEEDS) \
		--jobs $(JOBS) $(PARAMS) --history-dir results/history/$(SET)
	$(MAKE) report SET=$(SET)

report:
	python3 -m scripts.analyze --set $(SET)
	python3 -m scripts.figures --set $(SET)

figures:
	python3 -m scripts.figures --set main --set overlap

engagement:
	python3 -m scripts.engagement $(ENGAGEMENT)

flowchart:
	python3 -m scripts.flowchart

figure1:
	python3 -m scripts.figure1

landscape:
	python3 -m scripts.landscape $(LANDSCAPE)

realtime:
	python3 -m scripts.realtime_pilot $(REALTIME)

coverage:
	python3 -m scripts.coverage_pilot $(COVERAGE)

sprint:
	python3 -m scripts.sprint_pilot $(SPRINT)

summary:
	python3 -m scripts.paper_summary | tee results/tables/paper_summary.txt

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
