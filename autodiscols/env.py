"""Process setup and the machine fingerprint. Import before numpy anywhere that times something.

Every timed process runs BLAS on one thread: parallelism comes from separate processes, and a
multi-threaded BLAS would also change which algorithms are fast. A champion is tuned to the machine it
was evolved on, so each report is keyed by a fingerprint of the machine and software it ran on. The key
hashes only what is fixed for a machine and an installation, never the state of the process computing
it, so every command on one machine produces the same key.
"""
import hashlib
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

_BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_PKG_PARENT = str(Path(__file__).resolve().parent.parent)
_ACCELERATE_PINNED = False
_THREAD_LIMIT = None            # threadpoolctl limiter, held for the life of the process


def experiment_paths(experiment_dir):
    """(experiment_dir, project_root). The project root is the git toplevel containing the experiment,
    else the experiment dir. It is where `.env` is looked for and whose git revision is recorded."""
    experiment_dir = Path(experiment_dir).resolve()
    top = _git(experiment_dir, "rev-parse", "--show-toplevel")
    return experiment_dir, (Path(top).resolve() if top else experiment_dir)


def export_pythonpath(experiment_dir):
    """Put the experiment dir (and this package) on sys.path AND PYTHONPATH. Evaluation and timing
    workers are spawned processes: they import the study's harness and anchor through PYTHONPATH."""
    parts = [str(experiment_dir), _PKG_PARENT]
    for p in parts:
        if p not in sys.path:
            sys.path.insert(0, p)
    existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(parts + existing))


def pin_blas_threads():
    """Run every BLAS backend on one thread: environment variables for processes about to load numpy,
    Accelerate's C API on macOS (which ignores the variables), and threadpoolctl if numpy is loaded."""
    global _ACCELERATE_PINNED, _THREAD_LIMIT
    for v in _BLAS_ENV:
        os.environ[v] = "1"
    if platform.system() == "Darwin" and not _ACCELERATE_PINNED:
        set_threading = _accelerate_set_threading()
        if set_threading is not None:
            try:
                set_threading(1)
                _ACCELERATE_PINNED = True
            except Exception:
                pass
    if "numpy" in sys.modules and _THREAD_LIMIT is None:
        try:
            import threadpoolctl
            _THREAD_LIMIT = threadpoolctl.threadpool_limits(limits=1)
        except Exception:
            pass


def _accelerate_set_threading():
    """Accelerate's `BLASSetThreading`, or None where this macOS's Accelerate does not have it."""
    try:
        import ctypes
        return ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate").BLASSetThreading
    except Exception:
        return None


def blas_pin_warning():
    """A warning when BLAS cannot be pinned to one thread on this machine, else None. That happens when
    numpy uses Apple Accelerate and Accelerate lacks `BLASSetThreading`: Accelerate ignores the thread
    variables and threadpoolctl cannot see it, so nothing else limits its threads."""
    if platform.system() != "Darwin" or ((blas_build() or {}).get("name") or "").lower() != "accelerate":
        return None
    if _accelerate_set_threading() is not None:
        return None
    return ("BLAS cannot be pinned to one thread: numpy uses Apple Accelerate, and this macOS version's "
            "Accelerate has no BLASSetThreading. Timings may use several BLAS threads.")


def blas_build():
    """The BLAS numpy was built against: fixed for an installation, unlike the libraries a process
    happens to have loaded. With the CPU model it also fixes which kernels OpenBLAS selects."""
    try:
        import numpy as np
        b = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return {k: b.get(k) for k in ("name", "version", "openblas configuration")}
    except Exception:
        return None


def timing_process():
    """What a timing worker actually ran with: the thread pools it has loaded (BLAS, OpenMP), as
    threadpoolctl reports them (Apple Accelerate is invisible to it), whether Accelerate was pinned, and
    the warning if BLAS could not be pinned. Recorded in a report, never hashed: it describes one process, not the machine."""
    try:
        import threadpoolctl
        pools = [{k: p.get(k) for k in ("user_api", "internal_api", "version", "architecture",
                                        "threading_layer", "num_threads")}
                 for p in threadpoolctl.threadpool_info()]
    except Exception:
        pools = []
    return {"threadpools": pools, "accelerate_pinned": _ACCELERATE_PINNED,
            "blas_pin_warning": blas_pin_warning()}


def _git(cwd, *args):
    try:
        out = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _cpu_model():
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, timeout=10).stdout.strip() or None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return None


def _version(dist):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


def describe(project_root):
    """The environment record stored in every report, with its `key`.

    The key hashes what changes what a measured time means (platform, CPU, library versions, the BLAS
    numpy is built against, git revision), so reports from different machines or code versions never
    overwrite or pool with each other."""
    d = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": _version("numpy"),
        "scipy": _version("scipy"),
        "shinka": _version("shinka-evolve"),
        "blas": blas_build(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "git_rev": _git(project_root, "rev-parse", "--short", "HEAD"),
    }
    hashed = {k: d[k] for k in ("platform", "machine", "cpu_model", "cpu_count", "python", "numpy",
                                "scipy", "blas", "git_rev")}
    digest = hashlib.sha256(repr(sorted(hashed.items())).encode()).hexdigest()[:8]
    host = d["host"].split(".")[0].replace("_", "-")
    d["key"] = f"{host}-{d['machine']}-{digest}"
    return d
