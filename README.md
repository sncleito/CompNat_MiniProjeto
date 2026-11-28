# robust-ap

Robust assignment with uncertain forbidden pairs: evolutionary algorithms, baselines and exact robust models (RSOME and HiGHS).

## Reproducing the experiments

Everything runs inside one container. The host needs only Docker (or Podman) and bash.

    bash run.sh build                      # build the image in the background
    bash run.sh start test                 # unit tests
    bash run.sh start scale                # scale pilot (n = 200, 400)
    bash run.sh start instances            # tuning, main and overlap instance sets
    bash run.sh start check-ga             # validate the irace setup
    bash run.sh start tune-ga              # irace, writes results/irace/best_params.json
    bash run.sh start tune-decoder
    bash run.sh start main JOBS=8          # main experiment, uses the tuned parameters
    bash run.sh start overlap JOBS=8       # overlapping-events extension
    bash run.sh start environment          # exact versions in results/environment

    bash run.sh status                     # active runs and the last line of recent logs
    bash run.sh follow [run]               # tail a log (latest by default)
    bash run.sh stop <run>
    bash run.sh shell                      # interactive shell in the image, for debugging

`start` runs one make target in a detached container and returns immediately. The run keeps going after the terminal closes. Its output goes to `logs/<run>.log` on the host: a header with the image id and code revision, the full output, and a last line with the exit code. `data/`, `results/` and `logs/` are mounted from the host, so nothing is lost when the container exits. A second run of the same target is refused while the first is active, and an interrupted batch resumes where it stopped.

Podman: `ENGINE=podman bash run.sh ...`.

Pinning to specific CPUs: `CPUSET=0,2,4,6,8,10 ./run.sh start main JOBS=6`. Each run has a wall-clock budget, so give each parallel job its own physical core, and on hybrid CPUs prefer performance cores. `lscpu -e=CPU,CORE,MAXMHZ` lists the logical CPUs per core and their maximum frequency.

## What is pinned

| Component | Version | Where |
|---|---|---|
| R and CRAN packages, including irace | R 4.4.3 with its frozen CRAN snapshot | `rocker/r-ver:4.4.3` in `Dockerfile` |
| Python | 3.12.3 | installed by uv 0.5.11 in `Dockerfile` |
| Python packages | exact versions | `requirements.lock` |
| Code | git revision | image label, recorded in every result as `commit` |

`bash run.sh start` warns when the image was built from a different revision than the working tree. For publication, also pin the base image by digest after the first build: take `docker image inspect rocker/r-ver:4.4.3 --format '{{index .RepoDigests 0}}'` and use it in the `FROM` line.

## Make targets (run inside the container)

| Target | What it does |
|---|---|
| `test` | Unit tests |
| `pilot`, `scale` | Small pilot, and pilot at n = 200 and 400 |
| `instances` | Generates the tuning, main and overlap sets |
| `check-ga`, `check-decoder`, `check-coevo` | `irace --check` on the scenario |
| `tune-ga`, `tune-decoder`, `tune-coevo` | irace tuning, best configuration merged into `results/irace/best_params.json` (coevolution uses the `tuning_overlap` set) |
| `retest-coevo` | Re-runs coevolution on the overlap grid with the tuned configuration, old records backed up |
| `upgrade` | Ablations of the decoder and Gurobi variants on the 36 main instances with n = 400, budget n/UPGRADE_DIVISOR (default 1.6, 250 s at n = 400), report in `results/upgrade_d1.6/summary.md` (needs `gurobipy` and a license, see `PLANO_BRACIS_ENIAC.md`) |
| `retest-highs` | Drops and reruns the HiGHS methods (`milp` on the main grid, `safe` on the overlap grid) after the one-thread fix, with backups of the old records |
| `retest-highs-upgrade` | Same for the upgrade experiment, and adds `milp_rsome` (the RSOME-built model) for comparison |
| `validation` | Default versus tuned configurations on held-out test instances, in `results/validation` |
| `main`, `overlap` | Batch runs, analysis and figures |
| `run SET=... METHODS=... INSTANCES=all|disjoint|overlap SEEDS=...` | Any batch |
| `figures` | All figures for `main` and `overlap` in `results/figs/<set>`, PDF and PNG (`FIG_LANG=pt` for Portuguese labels) |
| `engagement` | Perimeter-defense illustration: scenario figure, paired snapshots and videos in `results/engagement` (`ENGAGEMENT="--seed 0"` to skip the seed search) |
| `flowchart` | Flowchart of the GA and the decoder in the GA template of the course, in `results/figs/flowchart.pdf` (`FIG_LANG=pt` for Portuguese labels) |
| `figure1` | Figure 1 of the paper (regions that forbid groups of robot-task pairs), in `results/figs/robust_mrta_setting.pdf` (`FIG_LANG=pt` for Portuguese labels) |
| `landscape` | Fitness landscapes of two main-grid instances (decoder weight slice and 2-swap local optima), in `results/landscape` (`LANDSCAPE="--instances NAME ..."` for others, `FIG_LANG=pt` for Portuguese labels) |
| `summary` | Numbers used in the paper, in `results/tables/paper_summary.txt` |
| `realtime`, `coverage`, `sprint` | Pre-registered pilots, in `results/realtime`, `results/coverage` and `results/sprint` |
| `report SET=...` | Tables in `results/tables` (including `<set>_sanity.csv`), figures in `results/figs/<set>`, warnings printed in the log |
| `environment` | Python, packages, R, irace, CPU count and revision in `results/environment` |

Methods: nominal, strict, averaged, milp, safe, random, ga, nested, decoder, coevo.

## Development without containers

    pip install -r requirements.lock
    make test

Results reported in the paper come only from container runs.
