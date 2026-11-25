"""Evaluator for the example study, run by ShinkaEvolve on every candidate. Hidden from the search.

Each run is one call of the program's `run_solve` (timed against the co-timed anchor and graded by the
harness). This file buckets the runs by instance and scores them with `autodiscols.metrics.score`.
Every key under `evaluation:` in the config arrives as an upper-case environment variable.
"""
import argparse
import os

import numpy as np
from shinka.core import run_shinka_eval

from autodiscols import metrics as M
from autodiscols.benchmark import BenchmarkReader

NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "1"))
EPS = float(os.environ.get("EPS", "1e-3"))
ITER_BUDGET = int(os.environ.get("ITER_BUDGET", "100"))
REPEATS = int(os.environ.get("REPEATS", "2"))
EVAL_MATRICES = int(os.environ.get("EVAL_MATRICES", "0"))       # 0 = the whole bundle
BASE_SEED = int(os.environ.get("BASE_SEED", "20260601"))
if "BENCHMARK_PATH" not in os.environ:
    raise SystemExit("BENCHMARK_PATH is not set: run through `auto-disco-ls discover`.")

_BENCH = BenchmarkReader(os.environ["BENCHMARK_PATH"])
NUM_MATRICES = _BENCH.num if EVAL_MATRICES <= 0 else min(_BENCH.num, EVAL_MATRICES)


def get_experiment_kwargs(g):
    """Run g -> matrix g % NUM_MATRICES, repeat g // NUM_MATRICES."""
    i = g % NUM_MATRICES
    A, b = _BENCH.matrix_ref(i)                      # memory-mapped in the worker, not here
    return {"A": A, "b": b, "eps": EPS, "iter_budget": ITER_BUDGET, "r_star": _BENCH.r_star[i],
            "seed": BASE_SEED + g}


def validate_fn(result):
    """A run that did not converge is valid data; only a malformed result is an error."""
    ok = isinstance(result, dict) and all(k in result for k in ("converged", "t_solve", "t_anchor")) \
        and all(np.isfinite(result[k]) and result[k] >= 0 for k in ("t_solve", "t_anchor"))
    return (True, None) if ok else (False, "run_solve must return converged, t_solve and t_anchor")


def aggregate_metrics(results):
    per_instance = [[None] * REPEATS for _ in range(NUM_MATRICES)]
    for g, r in enumerate(results):
        per_instance[g % NUM_MATRICES][g // NUM_MATRICES] = {
            "reached": bool(r["converged"]), "t": r["t_solve"], "t_anchor": r["t_anchor"]}
    sc = M.score(per_instance, REPEATS)
    n, k = sc["n_solved"], sc["n_instances"]
    if n == k:
        feedback = (f"SOLVED all {k} instances, {sc['speedup']:.3f}x the anchor's speed (score "
                    f"{sc['score']:.3f}, higher is faster). Make it faster in wall-clock time.")
    else:
        feedback = (f"UNSOLVED: {n}/{k} instances reached eps={EPS:g}. Return a more accurate x first; "
                    f"solving one more instance beats any speed gain.")
    if sc["n_tail"]:
        feedback += (f" {sc['n_tail']} run(s) took over {M.TAIL_MULT:g}x their anchor's time and do not "
                     f"count as reaching.")
    return {"combined_score": sc["score"],
            "public": {"frac_solved": n / k, "speedup_vs_anchor": sc["speedup"]},
            "private": {"n_tail": sc["n_tail"], "eps": EPS},
            "text_feedback": feedback}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--program_path", required=True)
    p.add_argument("--results_dir", required=True)
    a = p.parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    _, correct, err = run_shinka_eval(
        program_path=a.program_path, results_dir=a.results_dir, experiment_fn_name="run_solve",
        num_runs=NUM_MATRICES * REPEATS, run_workers=NUM_WORKERS,
        get_experiment_kwargs=get_experiment_kwargs, validate_fn=validate_fn,
        aggregate_metrics_fn=aggregate_metrics)
    print("OK" if correct else f"FAILED: {err}")
