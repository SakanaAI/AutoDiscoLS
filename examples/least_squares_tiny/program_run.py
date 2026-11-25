"""HIDDEN run-and-measure harness: never shown to the evolving LLM.

It owns what the search must not touch: the clock, the co-timed frozen anchor, and the accuracy gate.
`r*` is read here, after the clock has stopped, and nowhere else. The pipeline requires two functions:
`run_solve` and `common_state_init`.
"""
from time import perf_counter

import numpy as np
import threadpoolctl

from anchor_lsqr import solve as _anchor_solve
from autodiscols.metrics import residual_quality

# One BLAS thread per process: parallelism is process-level.
_BLAS_LIMIT = threadpoolctl.threadpool_limits(limits=1)

_INIT_STEPS = 3         # iteration cap for the untimed initialization run


def _timed(solve_fn, A, b, eps, iter_budget):
    t0 = perf_counter()
    x = solve_fn(A, b, float(eps), int(iter_budget))
    return perf_counter() - t0, x


def common_state_init(A, b, eps, iter_budget, seed=None):
    """An untimed short run of the frozen anchor, so the machine is in the same state before every
    timed measurement whoever is measured next. A failure here is ignored."""
    if seed is not None:
        np.random.seed(int(seed))
    try:
        _timed(_anchor_solve, A, b, eps, min(_INIT_STEPS, int(iter_budget)))
    except Exception:
        pass


def run_solve(solve_fn, A, b, eps, iter_budget, r_star, seed):
    """Time the frozen anchor, then `solve_fn`, on the same (A, b), and grade the returned x.

    The anchor's timed call is the candidate's predecessor, so one `common_state_init` serves the
    pair. numpy is reseeded before each timed call, so both draw identical sketches.
    """
    A = np.ascontiguousarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    common_state_init(A, b, eps, iter_budget, seed=int(seed) + 10_000_000)
    np.random.seed(int(seed))
    t_anchor, _ = _timed(_anchor_solve, A, b, eps, iter_budget)
    np.random.seed(int(seed))
    t_solve, x = _timed(solve_fn, A, b, eps, iter_budget)

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    ok = x.shape[0] == A.shape[1] and np.all(np.isfinite(x))
    r_hat = float(np.linalg.norm(A @ x - b)) if ok else float("inf")
    return {"t_solve": t_solve, "t_anchor": t_anchor, "r_hat": r_hat,
            "converged": residual_quality(r_hat, r_star, eps)["reached"]}
