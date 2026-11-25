"""The example study must stay runnable end to end, because it is the template a new study is copied from.

`plan` resolves the config through the same gate a real run does (unknown blocks, pipeline-owned keys,
the four fingerprinted files, the module contract, resolvable baselines) while touching nothing. The
evaluator and `report` are then run for real on a private copy with tiny bundles: everything a search
does except call an LLM. Nothing here runs inside `examples/`; the shipped files are only read.
"""
import ast
import importlib.util
import json
import os
import sys

import pytest

from conftest import EXAMPLE, EXAMPLE_FILES, copy_example, run_module

BASELINES = ["sketch_lsqr", "sparse_lsqr", "blendenpik_warm", "normal_chol", "scipy_gels"]


def _plan(exp, *sets):
    args = ["autodiscols", "plan", "--config", str(exp / "configs" / "config.yaml")]
    for s in sets:
        args += ["--set", s]
    return run_module(args, cwd=exp)


@pytest.fixture(scope="module")
def plan_output(tiny_example):
    p = _plan(tiny_example)
    assert p.returncode == 0, f"`plan` failed on the example study:\n{p.stdout}\n{p.stderr}"
    return p.stdout


def test_quickstart_files_exist():
    for name in EXAMPLE_FILES:
        assert (EXAMPLE / name).is_file(), f"example study is missing {name}"


def test_plan_reports_the_module_contract(plan_output):
    """A harness that stops exposing `common_state_init` fails here rather than as one dead worker per
    timing cell on an allocated node."""
    assert "anchor=anchor_lsqr.solve" in plan_output
    assert "harness=program_run.run_solve/common_state_init" in plan_output


def test_plan_is_the_tiny_study(plan_output):
    """The example is small and cheap; a budget that drifts upward turns it into a real experiment."""
    assert "pipeline id      : example_tiny" in plan_output
    assert "$1.00 total" in plan_output


def test_plan_checks_the_bundles_and_the_baselines(plan_output):
    assert "training and test instances verified disjoint" in plan_output
    assert f"report baselines : {', '.join(BASELINES)}" in plan_output
    assert "anchor = sketch_lsqr" in plan_output


def test_plan_on_a_fresh_copy_says_which_bundle_is_missing(tmp_path):
    """The shipped files resolve as-is; with no bundles built, `plan` names them and exits 1."""
    p = _plan(copy_example(tmp_path / "least_squares_tiny"))
    assert p.returncode == 1, p.stderr
    assert p.stdout.count("NOT BUILT") == 2


@pytest.mark.parametrize("key", ["pipeline.report.reliability_min", "pipeline.report.n_matrices",
                                 "pipeline.report.repeats", "pipeline.report.base_seed",
                                 "evolution.init_program_path", "job.eval_program_path"])
def test_plan_refuses_a_config_missing_a_required_key(tiny_example, key):
    """A key the report or discovery phase reads is checked by `plan`, not discovered after the timing ran."""
    p = _plan(tiny_example, f"{key}=null")
    assert p.returncode != 0
    assert key in (p.stdout + p.stderr)


def test_one_common_state_init_per_timed_pair(tiny_example, monkeypatch):
    """`run_solve` makes two timed calls, each immediately preceded by a run of the frozen anchor: the
    anchor's predecessor is the untimed init, the candidate's is the anchor's own timed call. A second
    init would leave every number identical and make every measurement slower, hence a test."""
    import numpy as np

    monkeypatch.syspath_prepend(str(tiny_example))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for name in ("program_run", "anchor_lsqr"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    H = importlib.import_module("program_run")
    calls, real_init = [], H.common_state_init
    monkeypatch.setattr(H, "common_state_init", lambda *a, **k: (calls.append(1), real_init(*a, **k))[1])
    rng = np.random.default_rng(0)
    A, b = rng.standard_normal((60, 6)), rng.standard_normal(60)
    res = H.run_solve(H._anchor_solve, A, b, 1e-6, 20, 1.0, 12345)
    assert len(calls) == 1, f"run_solve invoked common_state_init {len(calls)} times"
    assert {"t_solve", "t_anchor", "converged", "r_hat"} <= set(res)


def _solve_body(path):
    """`solve`'s body as an AST dump, without its docstring."""
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "solve")
    body = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) \
        else fn.body
    return [ast.dump(s) for s in body]


def test_seed_evolves_solve_and_keeps_run_solve_out_of_reach():
    """ShinkaEvolve calls `run_solve`, which must sit OUTSIDE the evolve block so a candidate can never
    rewrite how it is timed; `solve` is what evolves."""
    src = (EXAMPLE / "initial_program.py").read_text()
    assert src.count("# EVOLVE-BLOCK-START") == 1 and src.count("# EVOLVE-BLOCK-END") == 1
    block, tail = src.split("# EVOLVE-BLOCK-START", 1)[1].split("# EVOLVE-BLOCK-END", 1)
    assert "def solve(" in block and "def run_solve(" not in block
    assert "def run_solve(" in tail


def test_the_anchor_is_the_seed_frozen():
    """The seed scores against a frozen copy of itself, so the search starts at a score of ~0."""
    assert _solve_body(EXAMPLE / "anchor_lsqr.py") == _solve_body(EXAMPLE / "initial_program.py")


# ── the evaluator, as ShinkaEvolve runs it on every candidate ────────────────────────────────────
def test_the_evaluator_scores_the_seed_as_solved(tiny_example, tmp_path):
    pytest.importorskip("shinka.core")
    out = tmp_path / "eval"
    p = run_module(["evaluate", "--program_path", str(tiny_example / "initial_program.py"),
                    "--results_dir", str(out)], cwd=tiny_example,
                   BENCHMARK_PATH=tiny_example / "benchmarks" / "tiny_train", NUM_WORKERS=1,
                   EVAL_MATRICES=2, REPEATS=2)
    assert p.returncode == 0, f"{p.stdout}\n{p.stderr}"
    assert json.loads((out / "correct.json").read_text())["correct"] is True
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["public"]["frac_solved"] == 1.0
    assert metrics["combined_score"] >= -5.0
    assert metrics["private"]["eps"] == pytest.approx(1e-3)
    assert metrics["text_feedback"].startswith("SOLVED all 2 instances")


@pytest.fixture
def evaluator(tiny_example, monkeypatch):
    """The example's evaluate.py imported in-process against the training bundle (3 matrices, 2 repeats)."""
    pytest.importorskip("shinka.core")
    monkeypatch.setenv("BENCHMARK_PATH", str(tiny_example / "benchmarks" / "tiny_train"))
    monkeypatch.setenv("REPEATS", "2")
    monkeypatch.setenv("EVAL_MATRICES", "0")
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location("_example_evaluate", tiny_example / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _result(converged, t=1.0, t_anchor=1.0):
    return {"converged": converged, "r_hat": 1.0, "t_solve": t, "t_anchor": t_anchor}


def test_the_evaluator_buckets_runs_by_instance(evaluator):
    """Run g is instance g % K, repeat g // K: a failure on one instance's repeat unsolves that
    instance only, and the score lands on the ladder's first level."""
    assert evaluator.NUM_MATRICES == 3
    results = [_result(True, t=0.5) for _ in range(6)]
    results[4] = _result(False)                      # instance 1, repeat 1
    m = evaluator.aggregate_metrics(results)
    assert set(m) == {"combined_score", "public", "private", "text_feedback"}
    assert m["public"]["frac_solved"] == pytest.approx(2 / 3)
    assert -6.0 < m["combined_score"] < -5.0
    assert "UNSOLVED: 2/3" in m["text_feedback"]

    solved = evaluator.aggregate_metrics([_result(True, t=0.5) for _ in range(6)])
    assert solved["combined_score"] == pytest.approx(1.0)        # twice the anchor's speed
    assert solved["public"] == {"frac_solved": 1.0, "speedup_vs_anchor": pytest.approx(2.0)}
    assert solved["private"]["n_tail"] == 0


def test_the_evaluator_reports_a_runaway(evaluator):
    results = [_result(True, t=0.5) for _ in range(6)]
    results[3] = _result(True, t=20.0)               # instance 0, repeat 1: 20x its anchor
    m = evaluator.aggregate_metrics(results)
    assert m["private"]["n_tail"] == 1 and m["public"]["frac_solved"] == pytest.approx(2 / 3)
    assert "do not count as reaching" in m["text_feedback"]


def test_the_evaluator_validates_the_harness_result(evaluator):
    assert evaluator.validate_fn(_result(False))[0] is True     # a failed run is data, not an error
    assert evaluator.validate_fn({"converged": True})[0] is False
    assert evaluator.validate_fn({"converged": True, "t_solve": 1.0})[0] is False
    assert evaluator.validate_fn(_result(True, t=float("nan")))[0] is False
    assert evaluator.validate_fn(_result(True, t_anchor=-1.0))[0] is False


# ── report: the champion against the baselines on the test bundle ────────────────────────────────
def _report(exp, *extra):
    return run_module(["autodiscols", "report", "--config", str(exp / "configs" / "config.yaml"),
                       *extra], cwd=exp)


@pytest.fixture(scope="module")
def verdict(tiny_example):
    p = _report(tiny_example, "--champion", str(tiny_example / "initial_program.py"))
    assert p.returncode == 0, f"`report` failed on the example study:\n{p.stdout}\n{p.stderr}"
    found = list((tiny_example / "champions" / "example_tiny").glob("report_*.json"))
    assert len(found) == 1
    return json.loads(found[0].read_text())


def test_report_without_a_champion_names_what_is_missing(tiny_example):
    """No discovery has run in the copy, so there is nothing to harvest and nothing is timed."""
    p = _report(tiny_example)
    assert p.returncode != 0 and "run `discover` first or pass --champion" in p.stderr
    assert not (tiny_example / "champions" / "example_tiny" / "champion.py").exists()


def test_a_report_on_an_explicit_champion_is_named_after_it(verdict):
    """`--champion FILE` writes `report_<FILE stem>_<env>_<protocol>.*`, so it never overwrites the
    study's own `report_<env>_<protocol>.json`."""
    key = f"{verdict['environment']['key']}_{verdict['protocol_key']}"
    assert os.path.basename(verdict["artifacts"]["verdict"]) == f"report_initial_program_{key}.json"
    assert os.path.basename(verdict["artifacts"]["cells"]) == f"report_cells_initial_program_{key}.csv"
    assert os.path.basename(verdict["artifacts"]["figure"]) == f"report_initial_program_{key}.png"
    for path in verdict["artifacts"].values():
        assert os.path.isfile(path), path


def test_report_times_the_champion_and_every_configured_baseline(verdict):
    assert {"programs", "ranking", "failed", "errors", "protocol", "environment", "artifacts",
            "bundles"} <= set(verdict)
    assert set(verdict["programs"]) == {"champion", *BASELINES}
    assert sorted(verdict["ranking"] + verdict["failed"]) == sorted(verdict["programs"])
    assert verdict["protocol"]["n_matrices"] == 2 and verdict["protocol"]["repeats"] == 2
    assert verdict["bundles"]["train"]["seeds"] == [20260101, 20260103]
    assert verdict["bundles"]["test"]["seeds"] == [20260301, 20260302]
    for p in verdict["programs"].values():
        assert {"mean_ms", "se_ms", "frac_ok", "n_errors", "accuracy", "status"} <= set(p)


def test_the_ranking_is_by_mean_time_and_compares_to_the_champion(verdict):
    progs, ranking = verdict["programs"], verdict["ranking"]
    assert "champion" in ranking, "the initial program must pass the gate on the test bundle"
    assert [progs[n]["mean_ms"] for n in ranking] == sorted(progs[n]["mean_ms"] for n in ranking)
    for n in ranking:
        assert progs[n]["status"] == "ok" and progs[n]["frac_ok"] >= 0.999
        if n != "champion":
            assert set(progs[n]["vs_champion"]) == {"ratio", "ci", "se_pct"}
    assert "vs_champion" not in progs["champion"]


def test_report_times_the_champion_as_a_plain_program(verdict):
    """Only the anchor baseline runs through the harness, so only it has a co-timed `anchor@` copy, and
    its ratio to that copy is the self-check."""
    import csv
    methods = {row["method"] for row in csv.DictReader(open(verdict["artifacts"]["cells"]))}
    assert "anchor@champion" not in methods
    assert "anchor@sketch_lsqr" in methods
    assert set(verdict["programs"]["sketch_lsqr"]["self_check"]) == {"ratio", "ci", "se_pct"}
    assert "self_check" not in verdict["programs"]["champion"]


def test_report_grades_the_r_star_reference_at_exactly_one(verdict):
    """`scipy_gels` is the solve that defines r*, so on the host that built the bundle it reads 1.0."""
    assert verdict["programs"]["scipy_gels"]["accuracy"] == pytest.approx(1.0, abs=1e-12)
    assert verdict["programs"]["scipy_gels"]["status"] == "ok"


def test_the_figure_draws_programs_out_of_the_ranking(verdict, tmp_path):
    """A gate failure, a stopped program and a missing error bar or accuracy still render."""
    from autodiscols.report import figure
    v = json.loads(json.dumps(verdict))
    progs = v["programs"]
    progs["normal_chol"].update(status="failed_gate")
    progs["sparse_lsqr"].update(status="timeout", accuracy=None)
    progs["champion"]["se_ms"] = float("nan")
    v["ranking"] = [n for n in v["ranking"] if n not in ("normal_chol", "sparse_lsqr")]
    v["failed"] = sorted(set(v["failed"]) | {"normal_chol", "sparse_lsqr"})
    out = figure(v, tmp_path / "fig" / "report.png")
    assert out.is_file() and out.stat().st_size > 0


def _report_inputs(exp, monkeypatch, *sets):
    """Run `report` in-process up to the timing call, returning the environment the timing workers
    would inherit and the verdict's file name; nothing is timed or written."""
    from autodiscols import config
    from autodiscols import report as R
    monkeypatch.setattr(os, "environ", dict(os.environ))
    seen = {}

    def stop(*a, cells_csv=None, **k):
        seen.update(env=dict(os.environ), name=os.path.basename(str(cells_csv)))
        raise SystemExit("stop before timing")
    monkeypatch.setattr(R.T, "time_interleaved", stop)
    study = config.resolve(exp / "configs" / "config.yaml", exp, exp, sets=list(sets))
    with pytest.raises(SystemExit, match="stop before timing"):
        R.report(study, champion_path=exp / "initial_program.py")
    return seen


def test_report_exports_evaluation_to_the_timing_workers(tiny_example, monkeypatch):
    env = _report_inputs(tiny_example, monkeypatch, "evaluation.iter_budget=77")["env"]
    assert env["ITER_BUDGET"] == "77" and env["NUM_WORKERS"] == "2"


def test_different_report_settings_write_different_files(tiny_example, monkeypatch):
    a = _report_inputs(tiny_example, monkeypatch)["name"]
    assert _report_inputs(tiny_example, monkeypatch)["name"] == a
    assert _report_inputs(tiny_example, monkeypatch, "pipeline.report.repeats=3")["name"] != a
    assert _report_inputs(tiny_example, monkeypatch, "pipeline.report.baselines=[scipy_gels]")["name"] != a
