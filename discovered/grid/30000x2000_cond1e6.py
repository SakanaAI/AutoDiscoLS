# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.sparse import csr_matrix

_TINY = 1e-20
_RNG = np.random.default_rng()


def _osnap(m, d):
    """Balanced signed one-sparse embedding with deterministic ||S||_2 <= 1."""
    cols = np.arange(m, dtype=np.int32)
    rows = cols % d
    _RNG.shuffle(rows)
    counts = np.bincount(rows, minlength=d)

    signs = _RNG.integers(0, 2, size=m, dtype=np.int8).astype(np.float64)
    signs *= 2.0
    signs -= 1.0
    signs /= np.sqrt(counts[rows])

    S = csr_matrix((signs, (rows, cols)), shape=(d, m))
    return S, 1.0


def solve(A, b, eps, iter_budget):
    """Solve min_x ||Ax-b|| with OSNAP-preconditioned, certified CGLS."""
    m, n = A.shape
    if n == 0:
        return np.empty(0, dtype=np.float64)

    # A 3n-row sketch provides a highly reliable preconditioner.
    d = min(m, 3 * n)
    S, snorm_bound = _osnap(m, d)
    SA = S @ A
    Sb = S @ b
    del S

    # Compute SA.T @ SA using highly-optimized BLAS GEMM.
    G = SA.T @ SA
    try:
        R = sla.cholesky(G, lower=False, overwrite_a=True, check_finite=False)
    except sla.LinAlgError:
        # Robust fallback if normal-equation rounding loses definiteness.
        R = np.linalg.qr(SA, mode="r")

    if not R.flags.f_contiguous:
        R = np.asfortranarray(R)

    # Cache LAPACK dispatch for the triangular solves outside the loop.
    trtrs = sla.get_lapack_funcs("trtrs", (R,))

    # Warm start: solve R.T @ R @ x = SA.T @ Sb
    rhs = SA.T.dot(Sb)
    z = trtrs(R, rhs, lower=0, trans=1, unitdiag=0, overwrite_b=1)[0]
    x = trtrs(R, z, lower=0, trans=0, unitdiag=0, overwrite_b=1)[0]

    del SA, Sb, G, rhs, z

    r = b - A.dot(x)
    rnorm_sq = float(np.dot(r, r))
    if rnorm_sq <= _TINY:
        return np.asarray(x, dtype=np.float64)

    # Certified stopping criterion based on the sketch norm.
    e = max(float(eps), 0.0)
    eta_sq = e * (2.0 + e) / ((1.0 + e) ** 2) if e > 0.0 else 0.0
    stop_ratio = eta_sq / (1.21 * snorm_bound * snorm_bound)

    # CGLS on B = A R^{-1}, updating x directly.
    g = A.T.dot(r)
    g_res = trtrs(R, g, lower=0, trans=1, unitdiag=0, overwrite_b=1)[0]
    gamma = float(np.dot(g_res, g_res))

    if gamma <= stop_ratio * rnorm_sq:
        return np.asarray(x, dtype=np.float64)

    p = g_res.copy()
    q = np.empty(m, dtype=np.float64)
    A_T_r = np.empty(n, dtype=np.float64)
    direction_x = np.empty(n, dtype=np.float64)

    budget = max(0, int(iter_budget))

    for _ in range(budget):
        np.copyto(direction_x, p)
        dir_res = trtrs(R, direction_x, lower=0, trans=0, unitdiag=0, overwrite_b=1)[0]

        A.dot(dir_res, out=q)
        qq = float(np.dot(q, q))

        if not np.isfinite(qq) or qq <= _TINY:
            break

        alpha = gamma / qq

        # Perform memory-saving, in-place scaling and additions
        dir_res *= alpha
        x += dir_res

        q *= alpha
        r -= q

        rnorm_sq = float(np.dot(r, r))
        if rnorm_sq <= _TINY:
            return np.asarray(x, dtype=np.float64)

        A.T.dot(r, out=A_T_r)
        at_res = trtrs(R, A_T_r, lower=0, trans=1, unitdiag=0, overwrite_b=1)[0]
        gamma_new = float(np.dot(at_res, at_res))

        if gamma_new <= stop_ratio * rnorm_sq:
            return np.asarray(x, dtype=np.float64)

        if not np.isfinite(gamma_new) or gamma <= _TINY:
            break

        p *= gamma_new / gamma
        p += at_res
        gamma = gamma_new

    return np.asarray(x, dtype=np.float64)


# EVOLVE-BLOCK-END
