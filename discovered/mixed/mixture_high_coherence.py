# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, lsqr

# Small constant for finite-precision breakdown guards.
_TINY = 1e-20


def _osnap(m, d, s):
    """d x m OSNAP / sparse-sign embedding: s random +/-1 entries per column, scaled 1/sqrt(s). Built as a
    scipy CSR so S @ A is a cheap sparse-times-dense product."""
    rng = np.random.default_rng()
    size = m * s
    cols = np.repeat(np.arange(m, dtype=np.int32), s)
    rows = rng.integers(0, d, size=size, dtype=np.int32)
    signs = (rng.integers(0, 2, size=size) * 2.0 - 1.0) / np.sqrt(s)
    return csr_matrix((signs, (rows, cols)), shape=(d, m))


def solve(A, b, eps, iter_budget):
    """Solve min_x ||A x - b|| using an OSNAP-preconditioned warm-started LSQR,
    avoiding explicit matrix inversion to minimize setup costs.
    """
    m, n = A.shape

    # Moderately oversampled sparse subspace embedding.
    # Reducing d to 2.0*n speeds up the QR bottleneck significantly,
    # and s=2 speeds up sketch formation and application.
    d = max(int(2.0 * n), n + 10)
    s = 2

    S = _osnap(m, d, s)
    SA = S @ A
    Sb = S @ b

    R = np.linalg.qr(SA, mode="r")

    # Warm start: x0 = R^{-1} R^{-T} (SA)^T Sb computed via Cholesky solve.
    rhs = SA.T @ Sb
    x0 = sla.cho_solve((R, False), rhs, check_finite=False)

    residual_rhs = b - A @ x0

    if np.linalg.norm(residual_rhs) <= _TINY:
        return x0

    # Operator using solve_triangular to avoid the O(n^3) inversion of R.
    def matvec(v):
        w = sla.solve_triangular(R, v, lower=False, check_finite=False)
        return A @ w

    def rmatvec(u):
        w = A.T @ u
        return sla.solve_triangular(R, w, trans='T', lower=False, check_finite=False)

    operator = LinearOperator(
        (m, n),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64,
    )

    # Preconditioned least-squares tolerance
    krylov_tol = 0.2 * np.sqrt(max(float(eps), np.finfo(np.float64).eps))

    dy = lsqr(
        operator,
        residual_rhs,
        atol=krylov_tol,
        btol=0.0,
        conlim=0.0,
        iter_lim=iter_budget,
    )[0]

    dx = sla.solve_triangular(R, dy, lower=False, check_finite=False)

    return x0 + dx


# EVOLVE-BLOCK-END
