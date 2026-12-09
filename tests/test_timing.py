"""`autodiscols.timing`: the interleaved timing loop and its optional guard (`pipeline.report.timeout_s`).

A direct solve is one LAPACK call that never returns to Python, so only killing the worker process can
bound it. Four guard properties have to hold together, and each can break silently:

  1. It FIRES: a timed call over the deadline is killed.
  2. It BANS, and the ban is remembered across the matrices of the bundle, so the deadline is paid once.
  3. It is SURGICAL: the killed cell is re-run without the offender, so the other programs come back
     with complete measurements.
  4. With `timeout_s` unset, nothing is ever killed.

The programs are tiny files timed through the same `{"name", "path"}` spec `report` uses for the
champion, on a 40x6 bundle: what is under test is the orchestration, not the numerics.
"""
import csv
import json
import os
import subprocess
import sys

import pytest

from conftest import PUBLIC
import autodiscols.timing as T
from autodiscols.data_generator import build
from autodiscols.report import _summarize

SLOW_S = 30.0            # far past the deadline the tests arm, and never actually waited out
TIMEOUT_S = 1.0
N_INST, REPEATS = 2, 2

PROGRAMS = {
    "fast": "import numpy as np\n\n\ndef solve(A, b, eps, iter_budget):\n"
            "    return np.linalg.lstsq(A, b, rcond=None)[0]\n",
    "slow": f"import time\n\n\ndef solve(A, b, eps, iter_budget):\n    time.sleep({SLOW_S})\n",
    "dawdle": "import time\nimport numpy as np\n\n\ndef solve(A, b, eps, iter_budget):\n"
              "    time.sleep(0.6)\n    return np.linalg.lstsq(A, b, rcond=None)[0]\n",
    "hungry": "def solve(A, b, eps, iter_budget):\n"
              "    raise MemoryError('Unable to allocate 900. GiB for an array')\n",
}

# The two modules `pipeline.modules` owes. The harness counts its untimed initializations in a file
# named by INIT_LOG, so the in-process test can see them.
ANCHOR_SRC = ("import numpy as np\n\n\ndef solve(A, b, eps, iter_budget):\n"
              "    return np.linalg.lstsq(A, b, rcond=None)[0]\n")
HARNESS_SRC = '''
import os
from time import perf_counter

import numpy as np

from anchor_mod import solve as _anchor_solve


def common_state_init(A, b, eps, iter_budget, seed=None):
    log = os.environ.get("INIT_LOG")
    if log:
        with open(log, "a") as fh:
            fh.write("init\\n")


def run_solve(solve_fn, A, b, eps, iter_budget, r_star, seed):
    common_state_init(A, b, eps, iter_budget, seed=seed)
    t0 = perf_counter()
    _anchor_solve(A, b, eps, iter_budget)
    t_anchor = perf_counter() - t0
    t0 = perf_counter()
    x = solve_fn(A, b, eps, iter_budget)
    t_solve = perf_counter() - t0
    r_hat = float(np.linalg.norm(A @ x - b))
    return {"t_solve": t_solve, "t_anchor": t_anchor, "r_hat": r_hat,
            "converged": r_hat <= (1 + eps) * r_star}
'''
MODULES = {"anchor": "anchor_mod", "harness": "harness_mod"}


def _params(**kw):
    return {"eps": 1e-6, "iter_budget": 10, "repeats": REPEATS, "base_seed": 7, "modules": MODULES,
            "anchor_name": "the_anchor", **kw}


def _frac_ok(cells, errors, name):
    """The `frac_ok` the report computes from a timing run."""
    return _summarize(name, cells, errors, 0.999)["frac_ok"]


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    """A small certified bundle, and an experiment dir holding the modules above."""
    root = tmp_path_factory.mktemp("timing")
    exp = root / "experiment"
    exp.mkdir()
    (exp / "anchor_mod.py").write_text(ANCHOR_SRC)
    (exp / "harness_mod.py").write_text(HARNESS_SRC)
    for name, src in PROGRAMS.items():
        (exp / f"{name}.py").write_text(src)

    bundle = root / "bundle"
    build(str(bundle), 40, 6, N_INST, ["gaussian_iid"], seed=1234, eps=1e-3)

    # A spawned worker resolves `-m autodiscols.timing` from PYTHONPATH alone.
    with pytest.MonkeyPatch.context() as mp:
        old = os.environ.get("PYTHONPATH")
        mp.setenv("PYTHONPATH", os.pathsep.join([str(PUBLIC)] + ([old] if old else [])))
        yield {"exp": exp, "bundle": bundle}


def _specs(fixture, names):
    return [{"name": n, "path": str(fixture["exp"] / f"{n}.py")} for n in names]


def _run(fixture, names, timeout_s=TIMEOUT_S, cells_csv=None, specs=None):
    return T.time_interleaved(
        specs or _specs(fixture, names), fixture["bundle"], n_matrices=N_INST, params=_params(),
        experiment_dir=fixture["exp"], cells_csv=cells_csv, timeout_s=timeout_s, verbose=False)


@pytest.fixture(scope="module")
def with_slow(fixture):
    return _run(fixture, ["fast", "slow"])


def test_a_program_over_the_deadline_is_killed_and_banned_for_the_bundle(with_slow):
    """Properties 1 and 2. The offender is killed once and never run again, including on the matrix it
    was killed on, so it has no cells and one skip row per (matrix, repeat) it would have had."""
    cells, errors, banned, _process = with_slow
    assert [r["method"] for r in banned] == ["slow"]
    assert banned[0]["reason"] == "timeout"
    assert banned[0]["limit_s"] == pytest.approx(TIMEOUT_S)

    assert not [c for c in cells if c["method"] == "slow"]
    assert _frac_ok(cells, errors, "slow") == 0.0
    skipped = [e for e in errors if e["method"] == "slow" and "banned earlier" in e["error"]]
    assert {e["inst"] for e in skipped} == set(range(N_INST)), "the ban must survive to later matrices"
    assert len(skipped) == N_INST * REPEATS


def test_the_survivors_of_a_killed_cell_are_measured_in_full(with_slow):
    """Property 3. The killed cell is re-run without the offender, so `fast` is complete on every
    matrix, including the one the kill happened on."""
    cells, errors, _banned, _process = with_slow
    fast = [c for c in cells if c["method"] == "fast"]
    assert len(fast) == N_INST * REPEATS
    assert {c["inst"] for c in fast} == set(range(N_INST))
    assert _frac_ok(cells, errors, "fast") == 1.0


def test_running_out_of_memory_is_the_same_finding_as_running_out_of_time(fixture):
    """A MemoryError is caught in the worker, so it is attributed exactly and needs no kill, but it bans
    on the same terms, and the reason survives."""
    cells, errors, banned, _process = _run(fixture, ["fast", "hungry"])
    assert [r["method"] for r in banned] == ["hungry"]
    assert banned[0]["reason"] == "oom"
    assert "MemoryError" in banned[0]["detail"]
    assert not [c for c in cells if c["method"] == "hungry"]
    assert _frac_ok(cells, errors, "hungry") == 0.0
    assert _frac_ok(cells, errors, "fast") == 1.0
    # No kill happened, so the cell was not re-run: the other program keeps its measurements.
    assert len([c for c in cells if c["method"] == "fast"]) == N_INST * REPEATS
    assert {e["inst"] for e in errors if e["method"] == "hungry"} == set(range(N_INST))


def test_a_clean_guarded_run_reports_no_ban_and_writes_every_cell(fixture, tmp_path):
    out = tmp_path / "cells.csv"
    cells, errors, banned, _process = _run(fixture, ["fast"], cells_csv=out)
    assert banned == [] and errors == []
    assert all(c["reached"] for c in cells)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == len(cells) == N_INST * REPEATS
    assert list(rows[0]) == T.CELL_FIELDS
    assert all(float(r["r_hat"]) == pytest.approx(float(r["r_star"])) for r in rows)


def test_the_worker_reports_that_it_timed_on_one_blas_thread(fixture):
    """The record comes from inside a timing worker, not from the orchestrator."""
    process = _run(fixture, ["fast"])[3]
    if process["blas_pin_warning"]:
        pytest.skip(process["blas_pin_warning"])
    blas = [p for p in process["threadpools"] if p["user_api"] == "blas"]
    assert all(p["num_threads"] == 1 for p in blas)
    if sys.platform == "darwin":
        assert process["accelerate_pinned"] is True
    else:
        assert blas, "a Linux numpy should expose its BLAS to threadpoolctl"


def test_without_timeout_s_nothing_is_killed(fixture, monkeypatch):
    """Property 4. Even with no allowance at all for untimed work, an unarmed run never kills."""
    monkeypatch.setattr(T, "INIT_GRACE_S", 0.0)
    cells, errors, banned, _process = T.time_interleaved(
        _specs(fixture, ["dawdle"]), fixture["bundle"], n_matrices=1, params=_params(repeats=1),
        experiment_dir=fixture["exp"], timeout_s=None, verbose=False)
    assert banned == [] and errors == [] and len(cells) == 1 and cells[0]["reached"]


def test_the_anchor_is_timed_through_its_harness_with_a_co_timed_copy(fixture):
    """The spec named `anchor_name` runs through the harness, which adds its `anchor@` row; a built-in
    baseline is timed plain."""
    specs = [{"name": "the_anchor"}, {"name": "qr_gels"}]
    cells, errors, banned, _process = _run(fixture, None, specs=specs)
    assert errors == [] and banned == []
    methods = [c["method"] for c in cells]
    assert methods.count("the_anchor") == methods.count("anchor@the_anchor") == N_INST * REPEATS
    assert methods.count("qr_gels") == N_INST * REPEATS and "anchor@qr_gels" not in methods
    assert _frac_ok(cells, errors, "the_anchor") == _frac_ok(cells, errors, "qr_gels") == 1.0
    assert all(c["r_hat"] is None for c in cells if c["method"].startswith("anchor@"))


def test_every_timed_call_is_preceded_by_one_initialization(fixture, tmp_path, monkeypatch):
    """A plain program gets the worker's `common_state_init` before each timed call; an anchored one
    gets only the harness's own, one per pair."""
    log = tmp_path / "init.log"
    monkeypatch.setenv("INIT_LOG", str(log))
    monkeypatch.setattr(sys, "path", list(sys.path))
    specs = _specs(fixture, ["fast"]) + [{"name": "the_anchor"}]
    cells, errors, banned = T.time_cell(specs, fixture["bundle"], 0, _params(), fixture["exp"])
    assert errors == [] and banned == [] and len(cells) == 3 * REPEATS   # fast, the_anchor, anchor@
    assert log.read_text().count("init") == 2 * REPEATS


def test_a_broken_module_contract_fails_before_any_worker_starts(fixture, monkeypatch):
    def no_spawn(*a, **k):
        raise AssertionError("a worker was spawned for a study whose harness cannot be timed")

    monkeypatch.setattr(T.subprocess, "Popen", no_spawn)
    with pytest.raises(SystemExit, match="timing contract"):
        T.time_interleaved(_specs(fixture, ["fast"]), fixture["bundle"], n_matrices=1,
                           params=_params(modules={"anchor": "anchor_mod", "harness": "anchor_mod"}),
                           experiment_dir=fixture["exp"], verbose=False)


def test_a_cell_resolves_from_a_clean_cwd_with_only_pythonpath(fixture, tmp_path):
    """The exact spawn a cell performs, from an empty directory with nothing but the package's parent
    on PYTHONPATH: the worker finds the package, the study's modules and the bundle."""
    job = {"specs": _specs(fixture, ["fast"]), "bundle": str(fixture["bundle"]), "mi": 1,
           "params": _params(repeats=1), "experiment_dir": str(fixture["exp"])}
    clean = tmp_path / "clean"
    clean.mkdir()
    p = subprocess.run([sys.executable, "-m", T.__name__, json.dumps(job)], capture_output=True,
                       text=True, cwd=str(clean),
                       env={**os.environ, "PYTHONPATH": str(PUBLIC), "PYTHONDONTWRITEBYTECODE": "1"})
    assert p.returncode == 0, p.stderr
    result = json.loads(next(line for line in p.stdout.splitlines()
                             if line.startswith(T.RESULT))[len(T.RESULT):])
    assert result["errors"] == [] and [c["inst"] for c in result["cells"]] == [1]
