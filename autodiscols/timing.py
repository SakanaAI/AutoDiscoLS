"""Timing for `report`: every program on the same matrices, interleaved.

    for matrix:        a fresh subprocess (`python -m autodiscols.timing JOB`)
      for program:     all programs in that process, on that matrix
        for repeat:    the same seed for every program

Every timed call is preceded by the harness's untimed `common_state_init`. The worker prints a marker
naming the program in flight, so a worker that dies mid-call is blamed on that program, and with
`timeout_s` a program whose timed call overruns (a LAPACK call cannot be interrupted from Python) is
killed with the process. Either way it is banned for the rest of the bundle.
"""
import csv
import importlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .env import pin_blas_threads, timing_process

pin_blas_threads()                  # before numpy, so a worker process runs BLAS on one thread

import numpy as np                  # noqa: E402

CELL_FIELDS = ["method", "inst", "rep", "t_wall", "t_total", "t_build", "t_solve", "itn", "reached",
               "r_hat", "r_star"]

# What `pipeline.modules` must provide: the anchor's `solve`, and the harness's `run_solve` (the timed
# call, which co-times the anchor) and `common_state_init` (the untimed run before every measurement).
MODULE_CONTRACT = {"anchor": ("solve",), "harness": ("run_solve", "common_state_init")}

MARK, RESULT = "MARK ", "RESULT "   # the worker's stdout protocol
INIT_GRACE_S = 300.0                # minimum allowance for untimed work between timed calls
_POLL_S = 0.25


def check_module_contract(modules, experiment_dir):
    """Import the anchor and harness and check they expose the roles timing calls. Returns
    {role: "module.fn/fn"}; raises SystemExit naming every problem."""
    if str(experiment_dir) not in sys.path:
        sys.path.insert(0, str(experiment_dir))
    roles, problems = {}, []
    for role, fns in MODULE_CONTRACT.items():
        name = modules[role]
        try:
            mod = importlib.import_module(name)
        except Exception as exc:
            problems.append(f"{role} module {name!r} does not import: {type(exc).__name__}: {exc}")
            continue
        missing = [f for f in fns if not callable(getattr(mod, f, None))]
        if missing:
            problems.append(f"{role} module {name!r} defines no {', '.join(f + '()' for f in missing)}")
        roles[role] = f"{name}.{'/'.join(fns)}"
    if problems:
        raise SystemExit("FATAL: `pipeline.modules` does not satisfy the timing contract:\n  "
                         + "\n  ".join(problems))
    return roles


# ── inside the worker ────────────────────────────────────────────────────────────────────────────

def _build_program(spec, params, experiment_dir):
    """spec -> (callable, anchored). A spec with a `path` is a program file (the champion); the study's
    anchor runs through its harness, which co-times it; any other name is a built-in baseline."""
    from . import baselines as B
    if "path" in spec:
        return B.program(spec["path"]), False
    if spec["name"] == params["anchor_name"]:
        mods = params["modules"]
        return B.anchor(mods["anchor"], mods["harness"], experiment_dir), True
    return B.BASELINES[spec["name"]], False


def _mark(ev, **kw):
    sys.stdout.write(MARK + json.dumps({"ev": ev, **kw}) + "\n")
    sys.stdout.flush()


def time_cell(specs, bundle, mi, params, experiment_dir):
    """Time every program on matrix `mi`. Returns (cells, errors, banned): every measurement, unaggregated;
    `banned` lists programs that raised MemoryError."""
    from .benchmark import BenchmarkReader

    bench = BenchmarkReader(str(bundle))
    r_star = bench.r_star[mi]
    A, b = bench.matrix_ref(mi)
    # Read-only views of the memory-mapped arrays; the first untimed `common_state_init` faults them in.
    A = np.ascontiguousarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    eps, itb, repeats = float(params["eps"]), int(params["iter_budget"]), int(params["repeats"])

    sys.path.insert(0, str(experiment_dir))
    harness = importlib.import_module(params["modules"]["harness"])
    skip = set(params.get("skip") or ())       # banned earlier in this bundle

    cells, errors, banned = [], [], []
    for spec in specs:
        name = spec["name"]
        if name in skip:                       # error rows keep the program's `frac_ok` honest
            errors += [{"method": name, "inst": mi, "rep": rep, "error": "banned earlier in this bundle"}
                       for rep in range(repeats)]
            continue
        try:
            fn, anchored = _build_program(spec, params, experiment_dir)
        except Exception as exc:
            errors.append({"method": name, "inst": mi, "error": f"load: {type(exc).__name__}: {exc}"})
            continue
        for rep in range(repeats):
            seed = int(params["base_seed"]) + mi * 100 + rep     # identical across programs: the pairing
            try:
                _mark("init", method=name)
                if not anchored:                                 # the harness does its own
                    harness.common_state_init(A, b, eps, itb, seed=seed + 30_000_000)
                _mark("start", method=name)
                try:
                    res = fn(A, b, eps, itb, r_star, seed)
                finally:
                    _mark("done")
            except MemoryError as exc:
                errors += [{"method": name, "inst": mi, "rep": r, "error": f"MemoryError: {exc}"}
                           for r in range(rep, repeats)]
                banned.append({"method": name, "reason": "oom", "detail": f"MemoryError: {exc}",
                               "inst": mi})
                break
            except Exception as exc:                             # a program can blow up out of regime
                errors.append({"method": name, "inst": mi, "rep": rep,
                               "error": f"{type(exc).__name__}: {exc}"})
                continue
            row = {"method": name, "inst": mi, "rep": rep, "t_wall": time.time(),
                   "t_total": float(res.get("t_total", res.get("t_solve"))),
                   "t_build": res.get("t_build"), "t_solve": float(res["t_solve"]),
                   "itn": int(res.get("itn", 0)),
                   "reached": bool(res.get("reached", res.get("converged"))),
                   "r_hat": res.get("r_hat"), "r_star": r_star}
            cells.append(row)
            if res.get("t_anchor"):
                # The co-timed anchor is its own row, which gives the self-check its CI. The harness
                # grades only the candidate, so the anchor row has no residual.
                cells.append({**row, "method": f"anchor@{name}", "t_total": float(res["t_anchor"]),
                              "t_build": None, "t_solve": float(res["t_anchor"]), "itn": 0,
                              "reached": True, "r_hat": None, "r_star": None})
    return cells, errors, banned


def _worker_main(job_json):
    job = json.loads(job_json)
    gb = job["params"].get("mem_cap_gb")
    if gb:
        # RLIMIT_AS turns an over-allocation into a catchable MemoryError. It caps virtual memory,
        # including the memory-mapped bundle, so leave headroom. Not available on macOS.
        try:
            import resource
            _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            cap = int(float(gb) * 1024 ** 3)
            resource.setrlimit(resource.RLIMIT_AS, (cap if hard == resource.RLIM_INFINITY
                                                    else min(cap, hard), hard))
        except Exception as exc:
            sys.stderr.write(f"[warn] mem_cap_gb not applied: {exc}\n")
    sys.path.insert(0, job["experiment_dir"])
    cells, errors, banned = time_cell(job["specs"], job["bundle"], int(job["mi"]), job["params"],
                                      job["experiment_dir"])
    sys.stdout.write(RESULT + json.dumps({"cells": cells, "errors": errors, "banned": banned,
                                          "process": timing_process()}) + "\n")
    sys.stdout.flush()
    os._exit(0)            # skip the interpreter's exit-time GC sweep, which can crash after heavy LAPACK use


# ── the orchestrator ─────────────────────────────────────────────────────────────────────────────

def _run_cell(job, timeout_s, verbose):
    """Run one cell in a fresh process. Returns the worker's result; or a dict whose `killed` names the
    program that blew the deadline or crashed the worker during its timed call; or None (unattributable
    failure, to be retried)."""
    grace = max(INIT_GRACE_S, 5.0 * float(timeout_s)) if timeout_s else math.inf
    limit = float(timeout_s) if timeout_s else math.inf
    st = {"method": None, "timed": False, "deadline": time.monotonic() + grace, "result": None}
    lock = threading.Lock()
    proc = subprocess.Popen([sys.executable, "-m", __name__, json.dumps(job)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=job["experiment_dir"], start_new_session=True)
    err = []

    def pump_out():
        for line in proc.stdout:
            try:
                if line.startswith(MARK):
                    ev = json.loads(line[len(MARK):])
                    with lock:
                        st["timed"] = ev["ev"] == "start"
                        st["method"] = None if ev["ev"] == "done" else ev.get("method")
                        st["deadline"] = time.monotonic() + (limit if st["timed"] else grace)
                elif line.startswith(RESULT):
                    with lock:
                        st["result"] = json.loads(line[len(RESULT):])
            except ValueError:
                pass                               # a program's own output that merely looks similar

    threads = [threading.Thread(target=pump_out, daemon=True),
               threading.Thread(target=lambda: err.extend(proc.stderr), daemon=True)]
    for th in threads:
        th.start()

    killed = None
    while proc.poll() is None:
        time.sleep(_POLL_S)
        with lock:
            if time.monotonic() > st["deadline"]:
                killed = {"method": st["method"], "inst": job["mi"],
                          "reason": "timeout" if st["timed"] else "stalled",
                          "limit_s": limit if st["timed"] else grace}
        if killed:
            try:                                   # the whole group: children of the program too
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait()
            break
    for th in threads:
        th.join(timeout=5.0)

    if killed is None and st["result"] is not None:
        return st["result"]
    if killed is None and proc.returncode < 0 and st["method"] and st["timed"]:
        sig = -proc.returncode                     # died during a timed call: blame that program
        killed = {"method": st["method"], "inst": job["mi"],
                  "reason": "oom" if sig == signal.SIGKILL else "crash",
                  "detail": f"worker killed by signal {sig} while {st['method']!r} was running"}
    if killed is not None:
        if verbose:
            print(f"    [stopped] matrix {job['mi']}: {killed['method']!r} ({killed['reason']}) -- "
                  f"banned for the rest of this bundle", flush=True)
        return {"cells": [], "errors": [], "banned": [], "killed": killed}
    if verbose:
        tail = ("".join(err).strip().splitlines() or ["<no stderr>"])[-1][:160]
        print(f"    matrix {job['mi']}: worker died (exit {proc.returncode}): {tail}", flush=True)
    return None


def write_cells(cells, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CELL_FIELDS, extrasaction="ignore")
        w.writeheader()
        for c in cells:
            w.writerow({k: ("" if c.get(k) is None else c.get(k)) for k in CELL_FIELDS})
    return path


def time_interleaved(specs, bundle, *, n_matrices, params, experiment_dir, cells_csv=None,
                     timeout_s=None, retries=3, verbose=True):
    """Time every program on the first `n_matrices` matrices of `bundle`. `params` carries eps,
    iter_budget, repeats, base_seed, modules, anchor_name and mem_cap_gb. Returns (cells, errors, banned,
    process), `process` being the first worker's `env.timing_process()` record."""
    from .benchmark import BenchmarkReader

    check_module_contract(params["modules"], experiment_dir)
    available = BenchmarkReader(str(bundle)).num
    if int(n_matrices) > available and verbose:
        print(f"    [warn] {Path(bundle).name} holds {available} matrices, not {int(n_matrices)}; "
              f"timing {available}.", flush=True)
    n = min(int(n_matrices), available)
    cells, errors, banned, process = [], [], {}, None
    for mi in range(n):
        # A killed cell is re-run without the offender rather than salvaged: its other programs were
        # interleaved against a set that no longer exists. Each pass bans at least one program.
        failures = 0
        while True:
            job = {"specs": specs, "bundle": str(bundle), "mi": mi,
                   "params": {**params, "skip": sorted(banned)}, "experiment_dir": str(experiment_dir)}
            out = _run_cell(job, timeout_s, verbose)
            if out is None:
                failures += 1
                if failures >= retries:
                    raise SystemExit(f"FATAL: matrix {mi} failed {retries} times; see the worker's "
                                     f"stderr above.")
                continue
            for rec in out["banned"] + ([out["killed"]] if out.get("killed") else []):
                if rec.get("method"):
                    banned.setdefault(rec["method"], rec)
            if not out.get("killed"):
                cells += out["cells"]
                errors += out["errors"]
                process = process or out.get("process")
                break
            if not out["killed"].get("method"):
                raise SystemExit(f"FATAL: matrix {mi} overran its setup allowance with no program "
                                 f"running; this is a worker or bundle problem.")
        if verbose:
            print(f"    matrix {mi + 1}/{n} done", flush=True)
    if cells_csv:
        write_cells(cells, Path(cells_csv))
    return cells, errors, list(banned.values()), process


if __name__ == "__main__":
    _worker_main(sys.argv[1])
