# Robust assignment with uncertain forbidden pairs

Code for the paper *Computação Natural para Alocação Robusta com Pares Proibidos Incertos*.

Agents are assigned to tasks. Pairs fail in groups (events), at most Γ of the K events happen together, and the assignment is fixed beforehand. A failed pair pays a penalty, and the goal is to minimize the worst-case cost. The repository compares three natural computing methods with the exact robust model (a MILP) under the same time budget.

| Method | Code name | File |
|---|---|---|
| Memetic genetic algorithm over permutations | `ga` | `rap/ga.py`, `rap/operators.py` |
| Evolution strategy over event weights, with a Hungarian decoder | `decoder` | `rap/decoder.py` |
| Competitive coevolution of assignments and adversaries | `coevo` | `rap/coevo.py` |
| GA with exact worst-case fitness (reference for coevolution) | `nested` | `rap/coevo.py` |
| Robust MILP (HiGHS), and safe approximation for overlapping events | `milp`, `safe` | `rap/robust_milp.py` |
| Same MILP in Gurobi | `gurobi`, `gurobi_avg`, `gurobi_dec` | `rap/gurobi_milp.py` |
| Decoder ablations (random weights, starts with local search, subgradient) | `random_weights`, `starts_ls`, `subgradient` | `rap/ablation.py` |
| Baselines (nominal, strict, averaged, random search) | `nominal`, `strict`, `averaged`, `random` | `rap/baselines.py` |

The natural computing methods are implemented from scratch with NumPy and Numba. SciPy provides the Hungarian method (`linear_sum_assignment`) and HiGHS (`milp`). Every reported value is recomputed by one exact certifier (`rap/evaluate.py`).

## Layout

| Folder | Contents |
|---|---|
| `rap/` | Instances, generators, evaluation and methods |
| `scripts/` | Batch runs, analysis, figures and pilots |
| `irace/` | Tuning scenario and parameter spaces |
| `tests/` | Unit tests |
| `data/instances/` | Generated instances, created by `make instances` |
| `results/` | Raw records, tables and figures, created by the runs |

## Quick start

Everything runs inside one container. The host needs only Docker (or Podman) and bash.

    bash run.sh build              # build the image
    bash run.sh start test         # unit tests
    bash run.sh start instances    # tuning, main and overlap instance sets
    bash run.sh start main JOBS=6  # main grid
    bash run.sh status             # active runs and the last line of each log

`start` runs one make target in a detached container and returns immediately. The output goes to `logs/<run>.log` on the host, with the image id and code revision in the header and the exit code in the last line. `data/`, `results/` and `logs/` are mounted from the host. A second run of the same target is refused while the first is active, and an interrupted batch resumes where it stopped.

Other commands are `bash run.sh follow [run]`, `bash run.sh stop <run>` and `bash run.sh shell`. For Podman, use `ENGINE=podman bash run.sh ...`.

Each run has a wall-clock budget, so give each parallel job its own physical core, preferring performance cores on hybrid CPUs, for example `CPUSET=0,2,4,6,8,10 bash run.sh start main JOBS=6`. `lscpu -e=CPU,CORE,MAXMHZ` lists the logical CPUs per core.

## Reproducing the paper

Run the targets in this order. Tuning writes `results/irace/best_params.json`, which the later runs read.

| Paper item | Target | Output |
|---|---|---|
| Instance sets | `instances` | `data/instances` |
| Tuning (Table 2) | `tune-ga`, `tune-decoder`, `tune-coevo` | `results/irace` |
| Tuning gain on held-out instances | `validation` | `results/validation` |
| Main grid (Tables 3 and 6, Figures 3 and 5) | `main` | `results/tables`, `results/figs/main` |
| Overlapping events (Table 7) | `overlap` | `results/tables`, `results/figs/overlap` |
| Ablations and Gurobi with 400 s (Tables 4 and 5) | `upgrade UPGRADE_DIVISOR=1`, then `retest-highs-upgrade UPGRADE_DIVISOR=1` | `results/upgrade_d1` |
| Coverage test (Figure 6) | `coverage` | `results/coverage` |
| Perimeter defense test | `sprint` | `results/sprint` |
| Perimeter figure (Figure 7) | `engagement` | `results/engagement` |
| Figure 1 | `figure1` | `results/figs/robust_mrta_setting.pdf` |
| GA flowchart (Figure 2) | `flowchart` | `results/figs/flowchart.pdf` |
| Fitness landscapes (Figure 4) | `landscape` | `results/landscape` |
| Numbers quoted in the text | `summary` | `results/tables/paper_summary.txt` |

Figures have English labels by default. The paper uses Portuguese labels, obtained with `FIG_LANG=pt`, for example `bash run.sh start figures FIG_LANG=pt`.

The Gurobi runs need `gurobipy` and a license. The license does not work inside the container, so the `upgrade` experiment ran on the host, with Python 3.12.3, the packages of `requirements.lock` and Gurobi 13.0.3.

Wall-clock budgets make results depend on the machine. The paper used an Intel Core i5-13450HX with 6 parallel runs on a non-dedicated machine.

## All make targets

| Target | What it does |
|---|---|
| `test` | Unit tests |
| `environment` | Python, packages, R, irace, CPU count and revision in `results/environment` |
| `instances` | Generates the tuning, main and overlap sets |
| `pilot`, `scale` | Small pilot, and pilot at n = 200 and 400 |
| `check-ga`, `check-decoder`, `check-coevo` | `irace --check` on the scenario |
| `tune-ga`, `tune-decoder`, `tune-coevo` | irace tuning, best configuration merged into `results/irace/best_params.json` |
| `validation` | Default versus tuned configurations on held-out test instances |
| `main`, `overlap` | Batch runs, analysis and figures |
| `run SET=... METHODS=... INSTANCES=all\|disjoint\|overlap SEEDS=...` | Any batch |
| `report SET=...` | Tables in `results/tables` and figures in `results/figs/<set>` |
| `upgrade` | Decoder ablations and Gurobi variants on the 36 main instances with n = 400, budget of n/`UPGRADE_DIVISOR` seconds |
| `figures` | All figures for `main` and `overlap` |
| `figure1`, `flowchart`, `landscape`, `engagement` | Paper figures (`LANDSCAPE="--instances NAME ..."` for other instances) |
| `coverage`, `sprint`, `realtime` | Pre-registered pilots (`realtime` is not reported in the paper) |
| `summary` | Numbers used in the paper |
| `retest-coevo`, `retest-highs`, `retest-highs-upgrade` | Drop and rerun one method, with backups of the old records |
| `clean` | Removes `__pycache__` folders |

## What is pinned

| Component | Version | Where |
|---|---|---|
| R and CRAN packages, including irace 4.2.0 | R 4.4.3 with its frozen CRAN snapshot | `rocker/r-ver:4.4.3` in `Dockerfile` |
| Python | 3.12.3 | installed by uv 0.5.11 in `Dockerfile` |
| Python packages | exact versions | `requirements.lock` |
| Code | git revision | image label, recorded in every result as `commit` |

`bash run.sh start` warns when the image was built from a different revision than the working tree.

## Without containers

    pip install -r requirements.lock
    make test

Results reported in the paper come from container runs, except the Gurobi experiment described above.
