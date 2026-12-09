"""`autodiscols.env`: process setup, project paths and the machine fingerprint, and the package's
independence from where it is checked out.

Timing cells and evaluation workers are spawned processes that import the package and the study's
modules through PYTHONPATH alone. A missing entry makes every cell die with `No module named ...`: a
path bug that reads as a numerical one.
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import PUBLIC
from autodiscols import env

PKG_DIR = Path(env.__file__).resolve().parent
PKG_NAME = PKG_DIR.name


def test_export_pythonpath_includes_the_experiment_and_the_package_parent(tmp_path, monkeypatch):
    """A subprocess inherits PYTHONPATH, not sys.path, so both entries land in the environment, ahead
    of what was there and without duplicates."""
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    monkeypatch.setattr(sys, "path", list(sys.path))
    env.export_pythonpath(tmp_path)
    entries = os.environ["PYTHONPATH"].split(os.pathsep)
    assert entries == [str(tmp_path), str(PUBLIC), "/somewhere/else"]
    assert str(tmp_path) in sys.path and str(PUBLIC) in sys.path


def test_no_module_names_the_package_literally():
    """Every import inside the package is relative and the timing worker is spawned by `__name__`; an
    absolute self-import or a hardcoded module name re-pins the package to its name."""
    offenders = []
    for f in sorted(PKG_DIR.rglob("*.py")):
        tree = ast.parse(f.read_text(), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 \
                    and (node.module or "").split(".")[0] == PKG_NAME:
                offenders.append(f"{f.name}:{node.lineno} from {node.module} import ...")
            elif isinstance(node, ast.Import):
                offenders += [f"{f.name}:{node.lineno} import {a.name}"
                              for a in node.names if a.name.split(".")[0] == PKG_NAME]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and node.value.startswith(f"{PKG_NAME}."):
                offenders.append(f"{f.name}:{node.lineno} module-name literal {node.value!r}")
    assert not offenders, "package name hardcoded:\n  " + "\n  ".join(offenders)


def test_outside_a_git_checkout_the_project_root_is_the_experiment(tmp_path):
    exp = tmp_path / "a" / "exp"
    exp.mkdir(parents=True)
    assert env.experiment_paths(exp) == (exp.resolve(), exp.resolve())


def test_inside_a_git_checkout_the_project_root_is_its_toplevel(tmp_path):
    """The project root is found by asking git, never by counting directory levels."""
    if subprocess.run(["git", "init", "-q", str(tmp_path)], capture_output=True).returncode != 0:
        pytest.skip("git is not available")
    deep = tmp_path / "a" / "b" / "c" / "exp"
    deep.mkdir(parents=True)
    assert env.experiment_paths(deep) == (deep.resolve(), tmp_path.resolve())


def test_pin_blas_threads_sets_every_thread_variable(monkeypatch):
    for v in env._BLAS_ENV:
        monkeypatch.setenv(v, "8")
    env.pin_blas_threads()
    assert all(os.environ[v] == "1" for v in env._BLAS_ENV)


def test_blas_pin_warning_only_when_accelerate_cannot_be_pinned(monkeypatch):
    """Warn exactly when numpy uses Accelerate on macOS and Accelerate has no BLASSetThreading."""
    monkeypatch.setattr(env.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(env, "blas_build", lambda: {"name": "accelerate"})
    monkeypatch.setattr(env, "_accelerate_set_threading", lambda: None)
    assert "BLASSetThreading" in env.blas_pin_warning()
    monkeypatch.setattr(env, "_accelerate_set_threading", lambda: (lambda n: None))
    assert env.blas_pin_warning() is None                          # the call exists
    monkeypatch.setattr(env, "_accelerate_set_threading", lambda: None)
    monkeypatch.setattr(env, "blas_build", lambda: {"name": "openblas"})
    assert env.blas_pin_warning() is None                          # threadpoolctl pins OpenBLAS
    monkeypatch.setattr(env.platform, "system", lambda: "Linux")
    monkeypatch.setattr(env, "blas_build", lambda: {"name": "accelerate"})
    assert env.blas_pin_warning() is None


def test_the_environment_key_ignores_the_host_and_the_job(tmp_path, monkeypatch):
    """The key hashes what changes what a time means; the SLURM job id is recorded but not hashed, so
    two jobs on one machine pool."""
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    a = env.describe(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "2")
    b = env.describe(tmp_path)
    assert a["key"] == b["key"] and b["slurm_job_id"] == "2"
    assert a["key"].startswith(a["host"].split(".")[0].replace("_", "-") + "-" + a["machine"] + "-")
    assert {"platform", "cpu_model", "numpy", "scipy", "blas", "git_rev"} <= set(a)


def test_the_environment_key_does_not_depend_on_the_process_computing_it(tmp_path, monkeypatch):
    """Same machine and installation, same key: whatever the process has loaded or pinned, and with a
    bare PATH (as in a batch job). Process state is recorded by the timing worker instead."""
    a = env.describe(tmp_path)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(env, "_ACCELERATE_PINNED", not env._ACCELERATE_PINNED)
    b = env.describe(tmp_path)
    assert a["key"] == b["key"] and a["cpu_model"] == b["cpu_model"]
    assert a["blas"] and a["blas"]["name"]                       # numpy's build-time BLAS
    assert "accelerate_pinned" not in a and "threadpools" not in a
