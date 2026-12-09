"""`autodiscols.baselines`: the four reference solvers reach the gate, and the callables `report` times.

Each baseline is graded against the bundle's own certified r*, through the same `BASELINES` entry the
report calls, so a regression in a solver or its stopping rule shows up as a missed gate here rather
than as a `failed_gate` row in a study's report.
"""
import warnings

import numpy as np
import pytest
from scipy.linalg import LinAlgWarning

from autodiscols.baselines import BASELINES, direct_lstsq, program
from autodiscols.data_generator import make_instance, r_star

M, N, EPS, ITB = 800, 40, 1.0e-3, 100


def _task(cond, name="smooth_decay", seed=3):
    A, b = make_instance(name, M, N, seed, cond=cond)
    return A, b, r_star(A, b, EPS)


def test_the_registry_is_the_four_reference_solvers():
    assert sorted(BASELINES) == ["blendenpik_warm", "normal_chol", "qr_gels", "sparse_lsqr"]


@pytest.mark.parametrize("name", sorted(BASELINES))
@pytest.mark.parametrize("cond", [1e4, 1e6])
def test_every_baseline_reaches_the_gate(name, cond):
    A, b, rs = _task(cond)
    res = BASELINES[name](A, b, EPS, ITB, rs, 0)
    assert res["reached"] and res["converged"]
    assert res["r_hat"] <= (1.0 + EPS) * rs
    assert res["t_total"] == pytest.approx(res["t_build"] + res["t_solve"])
    assert 0 <= res["itn"] < ITB


@pytest.mark.parametrize("name", ["sparse_lsqr", "blendenpik_warm"])
def test_the_preconditioned_solvers_hold_at_the_certification_ceiling(name):
    """The derived stopping rule keeps its margin at cond 1e9, the edge of what eps=1e-3 certifies."""
    A, b, rs = _task(1e9)
    assert BASELINES[name](A, b, EPS, ITB, rs, 0)["reached"]


def test_normal_equations_fail_the_gate_once_cond_squared_overwhelms_eps():
    """The gate discriminates: `A.T @ A` squares cond(A), so at cond 1e9 the answer is not accurate."""
    A, b, rs = _task(1e9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LinAlgWarning)
        assert not BASELINES["normal_chol"](A, b, EPS, ITB, rs, 0)["reached"]


@pytest.mark.parametrize("name", ["sparse_lsqr", "blendenpik_warm"])
def test_a_sketch_is_determined_by_its_seed(name):
    A, b, rs = _task(1e6)
    x0, x0b, x1 = (BASELINES[name](A, b, EPS, ITB, rs, s)["x"] for s in (0, 0, 1))
    assert np.array_equal(x0, x0b) and not np.array_equal(x0, x1)


def test_without_r_star_a_solve_is_returned_ungraded():
    A, b, _rs = _task(1e4)
    assert "reached" not in direct_lstsq(A, b)
    assert "reached" not in BASELINES["sparse_lsqr"](A, b, EPS, ITB, None, 0)


def test_an_unknown_driver_is_refused():
    A, b, _rs = _task(1e4)
    with pytest.raises(ValueError, match="unknown driver"):
        direct_lstsq(A, b, driver="lu")


def test_a_program_file_is_timed_and_graded(tmp_path):
    f = tmp_path / "prog.py"
    f.write_text("import numpy as np\n\n\ndef solve(A, b, eps, iter_budget):\n"
                 "    return np.linalg.lstsq(A, b, rcond=None)[0]\n")
    A, b, rs = _task(1e4)
    res = program(f)(A, b, EPS, ITB, rs, 0)
    assert res["converged"] and res["r_hat"] == pytest.approx(rs, rel=1e-9)
    assert res["t_total"] == res["t_solve"] > 0


def test_a_program_returning_garbage_fails_the_gate_rather_than_raising(tmp_path):
    f = tmp_path / "prog.py"
    f.write_text("import numpy as np\n\n\ndef solve(A, b, eps, iter_budget):\n"
                 "    return np.full(A.shape[1] + 1, np.nan)\n")
    A, b, rs = _task(1e4)
    res = program(f)(A, b, EPS, ITB, rs, 0)
    assert res["converged"] is False and res["r_hat"] == float("inf")


def test_a_program_without_solve_is_refused(tmp_path):
    f = tmp_path / "prog.py"
    f.write_text("def run(A, b):\n    return b\n")
    with pytest.raises(SystemExit, match="defines no solve"):
        program(f)
