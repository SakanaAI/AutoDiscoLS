"""A study on the user's own task: their matrices and their prompt, with no prep and, optionally, no report.

`pipeline.bundles.train` (and `.test`, if given) may point at matrix files instead of a built bundle;
they are imported into the study once, with r* certified as for a synthetic bundle. `pipeline.task_file`
holds the prompt. Leaving out the test bundle leaves out the report phase.
"""
import json

import numpy as np
import pytest
import scipy.io
import scipy.sparse as sp

from conftest import copy_example, run_module
from autodiscols import cli, config
from autodiscols.baselines import direct_lstsq
from autodiscols.benchmark import IMPORT_RESID, BenchmarkReader, load_matrix, make_instance

EPS = 1e-3


def _instance(seed, m=200, n=10):
    return make_instance("smooth_decay", m, n, seed, cond=1e4)


@pytest.fixture
def exp(tmp_path):
    return copy_example(tmp_path / "study")


@pytest.fixture
def own(tmp_path):
    """Three of the user's own matrices, in three formats: A and b together, A alone, A sparse."""
    d = tmp_path / "my_matrices"
    d.mkdir()
    A, b = _instance(1)
    np.savez(d / "a_with_b.npz", A=A, b=b)
    np.save(d / "b_alone.npy", _instance(2)[0])
    scipy.io.mmwrite(str(d / "c_sparse.mtx"), sp.random(300, 12, density=0.5, random_state=3))
    return d


def _resolve(exp, *sets, require=()):
    return config.resolve(exp / "configs" / "config.yaml", exp, exp, sets=list(sets),
                          require_bundles=require)


def _own(exp, train, test=None, *sets):
    return _resolve(exp, f"pipeline.bundles.train={train}",
                    f"pipeline.bundles.test={test if test else 'null'}", *sets, require=("train", "test"))


# ── reading matrix files ─────────────────────────────────────────────────────────────────────────
def test_every_supported_format_reads_back(tmp_path):
    A, b = _instance(7)
    np.save(tmp_path / "a.npy", A)
    np.savez(tmp_path / "ab.npz", A=A, b=b)
    sp.save_npz(tmp_path / "s.npz", sp.csr_matrix(A))
    scipy.io.mmwrite(str(tmp_path / "m.mtx"), sp.coo_matrix(A))
    assert np.array_equal(load_matrix(tmp_path / "a.npy")[0], A)
    A2, b2 = load_matrix(tmp_path / "ab.npz")
    assert np.array_equal(A2, A) and np.array_equal(b2, b)
    assert np.array_equal(load_matrix(tmp_path / "s.npz")[0], A)
    assert np.allclose(load_matrix(tmp_path / "m.mtx")[0], A, rtol=1e-12, atol=0)


@pytest.mark.parametrize("arrays, message", [
    ({"A": np.ones((5, 8))}, "m > n"),                                     # wide
    ({"A": np.ones((8, 5)) * 1j}, "real"),
    ({"A": np.ones((8, 5)), "b": np.ones(7)}, "length 8"),
    ({"A": np.full((8, 5), np.nan)}, "non-finite"),
    ({"M": np.ones((8, 5))}, "must hold an array `A`"),
])
def test_a_matrix_that_is_not_a_least_squares_problem_is_refused(tmp_path, arrays, message):
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match=message):
        load_matrix(tmp_path / "bad.npz")


# ── importing them: no prep ──────────────────────────────────────────────────────────────────────
def test_own_matrices_are_imported_with_no_prep_and_no_test_bundle(exp, own):
    s = _own(exp, own)
    assert not s.has_test and set(s.bundles) == {"train"}
    assert s.bundles["train"] == exp / "benchmarks" / "imported" / "train"
    info = s.bundle_info["train"]
    assert info["imported"] and info["num"] == 3 and info["seeds"] is None
    rd = BenchmarkReader(s.bundles["train"])
    assert rd.ensembles == ["a_with_b.npz", "b_alone.npy", "c_sparse.mtx"] and rd.eps == EPS
    for i in range(3):
        A, b = (np.asarray(x) for x in rd.matrix_ref(i))
        assert rd.r_star[i] == direct_lstsq(A, b, driver="qr")["r_hat"]
    assert np.array_equal(np.asarray(rd.matrix_ref(0)[1]), _instance(1)[1])        # a given b is kept
    b1 = np.asarray(rd.matrix_ref(1)[1])                                             # a missing b is made
    assert np.linalg.norm(b1) == pytest.approx(1.0) and rd.r_star[1] == pytest.approx(IMPORT_RESID)


def test_a_single_file_is_a_one_matrix_bundle(exp, own):
    assert _own(exp, own / "a_with_b.npz").bundle_info["train"]["num"] == 1


def test_an_import_is_reused_until_the_files_change_or_eps_tightens(exp, own):
    meta = exp / "benchmarks" / "imported" / "train" / "meta.npz"
    _own(exp, own)
    first = meta.stat().st_mtime_ns
    _own(exp, own)
    _own(exp, own, None, "evaluation.eps=1e-2")                        # a looser eps: still certified
    assert meta.stat().st_mtime_ns == first
    np.save(own / "b_alone.npy", _instance(9)[0])
    _own(exp, own)
    assert meta.stat().st_mtime_ns != first
    second = meta.stat().st_mtime_ns
    _own(exp, own, None, "evaluation.eps=1e-4")
    assert meta.stat().st_mtime_ns != second and BenchmarkReader(meta.parent).eps == 1e-4


def test_a_matrix_shared_by_train_and_test_is_refused(exp, own, tmp_path):
    test = tmp_path / "my_test"
    test.mkdir()
    A, _ = _instance(1)
    np.save(test / "same_matrix_other_name.npy", A)              # same A, no b: a different b is made
    with pytest.raises(SystemExit, match="share 1 instance"):
        _own(exp, own, test)
    np.save(test / "same_matrix_other_name.npy", _instance(4)[0])
    assert _own(exp, own, test).has_test


def test_an_uncertifiable_matrix_is_refused_and_nothing_is_imported(exp, tmp_path):
    d = tmp_path / "consistent"
    d.mkdir()
    A, _ = _instance(1)
    np.savez(d / "x.npz", A=A, b=A @ np.ones(A.shape[1]))          # r* ~ 0: no relative gate exists
    with pytest.raises(SystemExit, match="not resolved to eps"):
        _own(exp, d)
    assert not (exp / "benchmarks" / "imported" / "train").exists()


def test_a_folder_without_matrix_files_is_not_built(exp, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="train bundle is not built"):
        _own(exp, tmp_path / "empty")


# ── the task prompt ──────────────────────────────────────────────────────────────────────────────
def test_the_task_file_becomes_the_prompt(exp):
    (exp / "task.md").write_text("Solve my least-squares problems fast.\n")
    s = _resolve(exp, "pipeline.task_file=task.md", "evolution.task_sys_msg=null")
    assert s.cfg["evolution"]["task_sys_msg"] == "Solve my least-squares problems fast.\n"
    assert s.task_file == exp / "task.md" and "task_file" not in s.cfg["pipeline"]


def test_the_prompt_is_set_once(exp):
    (exp / "task.md").write_text("x")
    with pytest.raises(SystemExit, match="set the task prompt once"):
        _resolve(exp, "pipeline.task_file=task.md")
    with pytest.raises(SystemExit, match="does not exist"):
        _resolve(exp, "pipeline.task_file=missing.md", "evolution.task_sys_msg=null")


# ── no test bundle, no report ────────────────────────────────────────────────────────────────────
def test_without_a_test_bundle_the_report_block_is_not_required(exp, own):
    assert not _own(exp, own, None, "pipeline.report=null").has_test


def test_without_a_test_bundle_slurm_runs_discover_only(exp, own):
    s = _own(exp, own)
    jobs = cli.sbatch_jobs(s, cli.argparse.Namespace(
        prep=None, partition=None, account=None, sbatch_args=[], discover_mem="32G", prep_time="1:00:00",
        discover_time="1:00:00", report_time="1:00:00"), s.results_dir / "frozen.yaml")
    assert [name for name, _, _ in jobs] == ["discover"]


def _cli(exp, cmd, *sets):
    args = ["autodiscols", cmd, "--config", str(exp / "configs" / "config.yaml")]
    for s in sets:
        args += ["--set", s]
    return run_module(args, cwd=exp)


def test_plan_and_report_on_own_matrices_without_a_test_bundle(exp, own):
    sets = (f"pipeline.bundles.train={own}", "pipeline.bundles.test=null")
    p = _cli(exp, "plan", *sets)
    assert p.returncode == 0, p.stderr
    assert "3 matrices imported from" in p.stdout and "none configured: no report phase" in p.stdout
    p = _cli(exp, "report", *sets)
    assert p.returncode != 0 and "nothing to report on" in p.stderr


def test_the_evaluator_and_the_report_run_on_imported_matrices(exp, own, tmp_path):
    """Everything a search and a report do with the user's matrices, short of calling an LLM."""
    pytest.importorskip("shinka.core")
    test = tmp_path / "my_test"
    test.mkdir()
    np.save(test / "t.npy", _instance(5)[0])
    s = _own(exp, own, test)
    out = tmp_path / "eval"
    p = run_module(["evaluate", "--program_path", str(exp / "initial_program.py"), "--results_dir",
                    str(out)], cwd=exp, BENCHMARK_PATH=s.bundles["train"], NUM_WORKERS=1,
                   EVAL_MATRICES=0, REPEATS=1)
    assert p.returncode == 0, f"{p.stdout}\n{p.stderr}"
    assert json.loads((out / "metrics.json").read_text())["public"]["frac_solved"] == 1.0

    p = run_module(["autodiscols", "report", "--config", str(exp / "configs" / "config.yaml"),
                    "--champion", str(exp / "initial_program.py"),
                    "--set", f"pipeline.bundles.train={own}", "--set", f"pipeline.bundles.test={test}",
                    "--set", "pipeline.report.n_matrices=1", "--set", "pipeline.report.repeats=1",
                    "--set", "pipeline.report.baselines=[scipy_gels]"], cwd=exp)
    assert p.returncode == 0, f"{p.stdout}\n{p.stderr}"
    verdict = json.loads(next((exp / "champions" / "example_tiny").glob("report_*.json")).read_text())
    assert verdict["bundles"]["test"]["imported"] and verdict["programs"]["champion"]["frac_ok"] == 1.0
