"""The reference least-squares solvers, and the callables `report` times.

Every timed callable takes (A, b, eps, iter_budget, r_star, seed) and returns a dict with at least
`t_total` (or `t_solve`), `r_hat` and `reached`/`converged`. `r_star` is read only after the solve, to
grade it. The baselines are the easiest reasonable Python a user would write (`A.T @ A` + Cholesky,
default LAPACK drivers); hand-tuned BLAS tricks are what the search is meant to discover.
"""
import functools
import importlib
import importlib.util
import math
import sys
import time

import numpy as np
import scipy.fft
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, lsqr

from .metrics import residual_quality

OSNAP_D_FACTOR = 3         # OSNAP sketch rows d = D_FACTOR * n
OSNAP_S = 8                # OSNAP nonzeros per column of the sketch
BLENDENPIK_GAMMA = 2       # Blendenpik sketch rows d = min(m, GAMMA * n)
STOP_TOL_C = 0.05          # the constant of the preconditioned solvers' stopping rule; see `_stop_tol`


def _stop_tol(eps):
    """The `atol` a preconditioned LSQR stops on: `c * sqrt(eps*(2+eps)/2) / (1+eps)`.

    LSQR stops on gamma = ||A^T r|| / (||A|| ||r||), while the gate is a residual ratio. With
    t = ||A(x - x*)|| / r* the ratio is sqrt(1 + t^2), so the gate holds iff t <= sqrt(eps*(2+eps)), and
    gamma <= f(eps)/cond(A@M) with f(eps) = sqrt(eps*(2+eps))/(1+eps) is sufficient. A tolerance
    proportional to f(eps) keeps the same safety margin at every eps (unlike `atol = eps`); c = 0.05 is
    safe up to cond(A@M) ~ 28, far above what a 2n-3n row sketch leaves.
    """
    e = float(eps)
    return STOP_TOL_C * math.sqrt(e * (2.0 + e) / 2.0) / (1.0 + e)


def _grade(res, r_star, eps):
    if r_star is not None:
        res["reached"] = residual_quality(res["r_hat"], r_star, eps)["reached"]
    return res


def _sketch_precondition_lsqr(build, A, b, eps, iter_budget):
    """Time `build() -> (M, x0)` as the build, then LSQR on the right-preconditioned A@M from the warm
    start x0 as the solve."""
    m, n = A.shape
    t0 = time.perf_counter()
    M, x0 = build()
    t_build = time.perf_counter() - t0
    M = np.ascontiguousarray(M, dtype=np.float64)        # C order: the matvec layout sets the rounding

    t0 = time.perf_counter()
    b_eff = b - A @ x0
    op = LinearOperator((m, n), matvec=lambda v: A @ (M @ v),
                        rmatvec=lambda u: M.T @ (A.T @ u), dtype=np.float64)
    # btol=0: the generated data's b is exact, so only LSQR's backward-error test applies.
    out = lsqr(op, b_eff, atol=_stop_tol(eps), btol=0.0, conlim=0, iter_lim=iter_budget)
    x = x0 + M @ out[0]
    t_solve = time.perf_counter() - t0
    return {"x": x, "itn": int(out[2]), "r_hat": float(np.linalg.norm(A @ x - b)),
            "converged": int(out[1]) != 7,          # istop 7: iteration limit hit
            "t_build": t_build, "t_solve": t_solve, "t_total": t_build + t_solve}


def osnap_qr(A, b, eps, iter_budget, r_star=None, seed=None):
    """OSNAP sparse-sign sketch -> M = R^-1 from qr(S@A) -> sketch-and-solve warm start -> LSQR on A@M."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    rng = np.random.default_rng(seed)

    def build():
        m, n = A.shape
        d, s = OSNAP_D_FACTOR * n, OSNAP_S
        blk = d // s
        rows = np.empty((m, s), dtype=np.int64)
        for h in range(s):                               # one nonzero per block of d//s rows
            rows[:, h] = h * blk + rng.integers(0, blk, size=m)
        signs = rng.choice((-1.0 / np.sqrt(s), 1.0 / np.sqrt(s)), size=(m, s))
        S = sp.coo_matrix((signs.ravel(), (rows.ravel(), np.repeat(np.arange(m), s))),
                          shape=(d, m)).tocsr()
        SA = np.asarray(S @ A)
        Sb = np.asarray(S @ b).reshape(-1)
        R = np.linalg.qr(SA, mode="r")
        M = sla.solve_triangular(R, np.eye(n), lower=False, check_finite=False)
        return M, M @ (M.T @ (SA.T @ Sb))
    return _grade(_sketch_precondition_lsqr(build, A, b, eps, iter_budget), r_star, eps)


def blendenpik(A, b, eps, iter_budget, r_star=None, seed=None):
    """Blendenpik (Avron, Maymounkov & Toledo 2010): random signs + DCT-II on [A | b], row sampling ->
    M = R^-1 -> sketch-and-solve warm start -> LSQR on A@M."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    rng = np.random.default_rng(seed)

    def build():
        m, n = A.shape
        d = int(min(m, BLENDENPIK_GAMMA * n))
        D = rng.choice((-1.0, 1.0), size=m)
        F = scipy.fft.dct(np.column_stack([A, b]) * D[:, None], type=2, axis=0, norm="ortho")
        Sc = F[rng.choice(m, size=d, replace=False)] * np.sqrt(m / d)
        SA = Sc[:, :n]
        R = np.linalg.qr(SA, mode="r")
        M = sla.solve_triangular(R, np.eye(n), lower=False, check_finite=False)
        return M, M @ (M.T @ (SA.T @ Sc[:, n]))
    return _grade(_sketch_precondition_lsqr(build, A, b, eps, iter_budget), r_star, eps)


def direct_lstsq(A, b, eps=None, iter_budget=None, r_star=None, seed=None, driver="qr"):
    """Dense direct least squares (deterministic; `seed` is ignored). `driver`: "normal" (A.T @ A +
    Cholesky; cheapest, but squares cond(A)), "qr" (Householder QR, LAPACK gels; defines r*) or
    "gelsd" (SVD)."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    t0 = time.perf_counter()
    if driver == "normal":
        G, rhs = A.T @ A, A.T @ b
        try:
            x = sla.cho_solve(sla.cho_factor(G, lower=True, check_finite=False), rhs, check_finite=False)
        except np.linalg.LinAlgError:
            # At high cond(A) the Gram matrix is numerically indefinite; a symmetric solve still returns
            # the (inaccurate) normal-equations answer, so the failure shows up in the gate.
            x = sla.solve(G, rhs, assume_a="sym", check_finite=False)
    elif driver == "qr":
        gels, gels_lwork = sla.get_lapack_funcs(("gels", "gels_lwork"), (A, b))
        m, n = A.shape
        x = gels(A, b, lwork=int(gels_lwork(m, n, 1)[0]), overwrite_a=False, overwrite_b=False)[1][:n]
    elif driver == "gelsd":
        x = sla.lstsq(A, b, lapack_driver="gelsd")[0]
    else:
        raise ValueError(f"unknown driver {driver!r}; choose normal, qr or gelsd")
    t = time.perf_counter() - t0
    res = {"x": x, "itn": 0, "r_hat": float(np.linalg.norm(A @ x - b)), "converged": True,
           "t_build": 0.0, "t_solve": t, "t_total": t}
    return _grade(res, r_star, eps)


# ── the timed callables ─────────────────────────────────────────────────────────────────────────

BASELINES = {
    "sparse_lsqr": osnap_qr,                                      # OSNAP sketch + preconditioned LSQR
    "blendenpik_warm": blendenpik,                                # DCT sketch + preconditioned LSQR
    "normal_chol": functools.partial(direct_lstsq, driver="normal"),
    "qr_gels": functools.partial(direct_lstsq, driver="qr"),      # Householder QR; defines r*
}


def program(path):
    """A program file's `solve`, timed by itself. numpy is seeded right before the call, exactly as
    the harness seeds a co-timed candidate."""
    spec = importlib.util.spec_from_file_location("_program", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solve = getattr(mod, "solve", None)
    if not callable(solve):
        raise SystemExit(f"FATAL: {path} defines no solve().")

    def run(A, b, eps, iter_budget, r_star, seed):
        np.random.seed(int(seed))
        t0 = time.perf_counter()
        x = solve(A, b, float(eps), int(iter_budget))
        t = time.perf_counter() - t0
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        ok = x.shape[0] == A.shape[1] and np.all(np.isfinite(x))
        r_hat = float(np.linalg.norm(A @ x - b)) if ok else math.inf
        return {"t_total": t, "t_solve": t, "r_hat": r_hat,
                "converged": residual_quality(r_hat, r_star, eps)["reached"]}
    return run


def anchor(anchor_module, harness_module, experiment_dir):
    """The study's frozen anchor, timed through its own harness, which co-times a second copy of it:
    the ratio between the two must read ~1.0 (the self-check that harness and anchor agree)."""
    sys.path.insert(0, str(experiment_dir))
    solve = importlib.import_module(anchor_module).solve
    harness = importlib.import_module(harness_module)
    return functools.partial(harness.run_solve, solve)
