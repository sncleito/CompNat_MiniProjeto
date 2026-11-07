import json

from scripts.batch import load_params, plan, select
from scripts.irace_best import best_commandline, parse
from scripts.target_runner import parse as parse_runner

IRACE_OUTPUT = """
# Best configurations (first number is the configuration ID; listed from best to worst according to the sum of ranks):
   pop_size tournament
12       60          3
# Best configurations as commandlines (first number is the configuration ID; listed from best to worst according to the sum of ranks):
12  --pop_size 60 --tournament 3 --p_cross 0.85 --p_ls 1
40  --pop_size 30 --tournament 2 --p_cross 0.7 --p_ls 0.5
"""

ROWS = [
    {"name": "a", "path": "a.npz", "n": "50", "overlap": "0"},
    {"name": "b", "path": "b.npz", "n": "100", "overlap": "1"},
]


def test_irace_best_reads_the_first_final_configuration():
    assert parse(best_commandline(IRACE_OUTPUT)) == {"pop_size": 60, "tournament": 3, "p_cross": 0.85, "p_ls": 1}


def test_target_runner_accepts_joined_or_split_switches():
    assert parse_runner(" ".join(["--pop_size 60", "--p_ls", "0.5"]).split()) == {"pop_size": 60, "p_ls": 0.5}


def test_params_file_is_merged_with_inline_params(tmp_path):
    path = tmp_path / "best.json"
    path.write_text(json.dumps({"ga": {"pop_size": 60, "p_ls": 1}}))
    assert load_params('{"ga": {"p_ls": 0.5}}', path) == {"ga": {"pop_size": 60, "p_ls": 0.5}}


def test_plan_skips_disjoint_only_methods_and_limits_history():
    tasks = plan(ROWS, ["milp", "ga"], 4, 10.0, {}, {("a", "ga", 0)}, "hist", 2)
    described = [(t[0], t[1], t[2], t[5]) for t in tasks]
    assert ("b.npz", "milp", 0, "hist") not in described
    assert ("a.npz", "milp", 0, "hist") in described
    assert ("a.npz", "ga", 0, "hist") not in described
    assert ("a.npz", "ga", 1, "hist") in described
    assert ("a.npz", "ga", 3, None) in described


def test_select_filters_instances():
    assert [r["name"] for r in select(ROWS, "overlap")] == ["b"]
    assert [r["name"] for r in select(ROWS, "disjoint")] == ["a"]
    assert len(select(ROWS, "all")) == 2
