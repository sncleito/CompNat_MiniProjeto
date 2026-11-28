import json

from scripts.batch import done, load_params, plan, select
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


def test_resume_drops_a_truncated_last_line(tmp_path):
    path = tmp_path / "runs.jsonl"
    complete = json.dumps({"instance": "a", "method": "ga", "seed": 0})
    path.write_text(complete + "\n" + '{"instance": "a", "meth')
    assert done(path) == {("a", "ga", 0)}
    assert path.read_text() == complete + "\n"


def test_price_of_robustness_needs_the_nominal_reference():
    import pandas as pd
    from scripts.analyze import price_of_robustness
    base = {"instance": "a", "overlap": 0, "kind": "synthetic", "n": 20, "K": 5, "gamma": 2, "alpha": 3}
    table = pd.DataFrame([
        {**base, "method": "ga", "certified": 90.0, "nominal_cost": 60.0},
        {**base, "method": "nominal", "certified": 120.0, "nominal_cost": 50.0},
    ])
    assert price_of_robustness(table[table["method"] == "ga"]) is None
    row = price_of_robustness(table).set_index("method").loc["ga"]
    assert row["cost_increase"] == 0.2 and row["worst_reduction"] == 0.25


def test_sanity_flags_inconsistent_reports():
    import pandas as pd
    from scripts.analyze import sanity
    df = pd.DataFrame([
        {"method": "ga", "certified": 100.0, "reported": 100.0},
        {"method": "ga", "certified": 100.0, "reported": 90.0},
        {"method": "safe", "certified": 100.0, "reported": 120.0},
        {"method": "milp", "certified": None, "reported": None, "status": 1},
    ])
    _, problems = sanity(df)
    assert any(p.startswith("ga: 1 runs report a value below") for p in problems)
    assert not any(p.startswith("safe") for p in problems)
    assert any(p.startswith("milp: 1 runs without a solution") for p in problems)


def test_archive_keys_always_have_gamma_events():
    from rap.coevo import complete
    assert complete([3], 6, 3) == (0, 1, 3)
    assert complete([5, 2, 4], 6, 3) == (2, 4, 5)


def test_coevolution_with_fewer_event_sets_than_adversaries_terminates():
    import time
    from rap import coevo
    from rap.generators import make
    inst = make("synthetic", 20, 5, 1, 1, True, 0)
    start = time.perf_counter()
    run = coevo.run(inst, 1.0, 0, coevo.CoevoParams(adversaries=40))
    assert time.perf_counter() - start < 5
    assert sorted(run.sigma.tolist()) == list(range(inst.n))


def test_hung_run_becomes_a_failure(monkeypatch):
    import time
    import scripts.batch as batch
    monkeypatch.setattr(batch, "TIMEOUT_FACTOR", 0.0)
    monkeypatch.setattr(batch, "TIMEOUT_EXTRA", 0.5)
    monkeypatch.setattr(batch, "load", lambda path: None)
    monkeypatch.setattr(batch, "execute", lambda *args: time.sleep(5))
    start = time.perf_counter()
    record, error = batch.task(("x.npz", "coevo", 0, 1.0, {}, None, 1))
    assert record is None and "TimeoutError" in error
    assert time.perf_counter() - start < 2


def test_engagement_outcomes_match_certified_worst_case():
    import scripts.engagement as engagement
    scenario = engagement.make_scenario(12, 3, 0)
    inst = engagement.build_instance(scenario, 2, 0)
    plans = engagement.solve(scenario, inst, 0.3, {})
    assert set(plans) == set(engagement.METHODS)
    assert plans["milp"].worst <= min(plans[m].worst for m in engagement.BASELINES)


def test_sanity_accepts_time_limited_milp_above_certified():
    import pandas as pd
    from scripts.analyze import sanity
    df = pd.DataFrame([
        {"method": "milp", "certified": 100.0, "reported": 120.0, "status": 1},
        {"method": "milp", "certified": 100.0, "reported": 100.0, "status": 0},
    ])
    _, problems = sanity(df)
    assert problems == []
