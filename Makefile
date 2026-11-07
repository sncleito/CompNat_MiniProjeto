export PYTHONDONTWRITEBYTECODE=1
JOBS ?= 4
SEEDS ?= 30

test:
	python3 -m pytest

instances:
	python3 -m scripts.generate --set tuning
	python3 -m scripts.generate --set main
	python3 -m scripts.generate --set overlap

tuning-list:
	grep ",tuning," data/instances/manifest.csv | cut -d, -f1 | sed 's/$$/.npz/' > irace/tuning_instances.txt

tune-ga:
	echo ga > scripts/target_method.txt
	cd irace && Rscript -e 'library(irace); irace(readScenario("scenario_ga.txt"))'

tune-decoder:
	echo decoder > scripts/target_method.txt
	cd irace && Rscript -e 'library(irace); irace(readScenario("scenario_decoder.txt"))'

pilot:
	python3 -m scripts.generate --set pilot
	python3 -m scripts.batch --set pilot --methods nominal,strict,averaged,milp,random,ga,decoder --seeds 3 --jobs $(JOBS)
	python3 -m scripts.analyze --set pilot
	python3 -m scripts.plots --set pilot

main:
	python3 -m scripts.batch --set main --methods nominal,strict,averaged,milp,random,ga,decoder --seeds $(SEEDS) --jobs $(JOBS)
	python3 -m scripts.analyze --set main
	python3 -m scripts.plots --set main

overlap:
	python3 -m scripts.batch --set overlap --methods nominal,averaged,safe,random,nested,coevo,decoder --seeds $(SEEDS) --jobs $(JOBS)
	python3 -m scripts.analyze --set overlap
	python3 -m scripts.plots --set overlap

clean:
	find . -name __pycache__ -type d -exec rm -rf {} +
