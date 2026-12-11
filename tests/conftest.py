"""Shared fixtures: the package's location, a subprocess environment that can import it, and a private
copy of the example study.

Tests never write into `examples/`: anything that runs a command which produces outputs (`report`,
`submit`) works on a copy under `tmp_path`, with its own bundles built there.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PUBLIC = Path(__file__).resolve().parents[1]
EXAMPLE = PUBLIC / "examples" / "least_squares_tiny"

# The files that make up the example study; everything else in its folder is regenerable output.
EXAMPLE_FILES = ("initial_program.py", "anchor.py", "program_run.py", "evaluate.py", "prep.sh",
                 "configs/config_small.yaml")

if str(PUBLIC) not in sys.path:
    sys.path.insert(0, str(PUBLIC))


def pkg_env(**extra):
    """The current environment with the package's parent first on PYTHONPATH, so a spawned
    `python -m autodiscols...` resolves regardless of how pytest itself was started. No bytecode is
    written, so a child that imports the shipped example leaves no `__pycache__` in it."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    old = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([str(PUBLIC)] + ([old] if old else []))
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run_module(args, cwd=None, **env):
    """`python -m <args...>` in a child process with the package importable."""
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True,
                          cwd=str(cwd or PUBLIC), env=pkg_env(**env))


def copy_example(dst):
    """Copy the example study's source files (no bundles, results or champions) into `dst`."""
    dst = Path(dst)
    for name in EXAMPLE_FILES:
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EXAMPLE / name, dst / name)
    return dst


def build_bundle(out, *extra, m=300, n=20, num=2, seed=1000):
    """Build a bundle through the real command line; `extra` is appended to the arguments. Returns the
    completed process."""
    return run_module(["autodiscols.data_generator", "--out", str(out), "--m", str(m), "--n", str(n),
                       "--num-matrices", str(num), "--seed", str(seed), *map(str, extra)])


@pytest.fixture(scope="session")
def tiny_example(tmp_path_factory):
    """A copy of the example study with both bundles built by its own `prep.sh`, shrunk to 300x20."""
    exp = copy_example(tmp_path_factory.mktemp("example") / "least_squares_tiny")
    p = subprocess.run(["bash", str(exp / "prep.sh")], capture_output=True, text=True,
                       env=pkg_env(PYTHON=sys.executable, M=300, N=20))
    assert p.returncode == 0, f"prep.sh failed:\n{p.stdout}\n{p.stderr}"
    return exp
