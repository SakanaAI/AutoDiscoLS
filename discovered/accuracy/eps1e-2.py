# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.sparse import csc_matrix

# Small constant for finite-precision breakdown guards.
_TINY = 1e-20


def _osnap(m, d, s, rng):
    """d x m OSNAP / sparse-sign embedding: s random +/-1 entries per column.
    Built directly as a CSC matrix for minimal Python-side overhead."""
    nnz = m * s
    indptr = np.arange(0, nnz + 1, s, dtype=np.int32)
    rows = rng.integers(0, d, size=nnz, dtype=np.int32)
    signs = np.ones(nnz, dtype=np.float32)
    signs[rng.integers(0, 2, size=nnz, dtype=bool)] = -1.0
    if s != 1:
        signs *= np.float32(1.0 / np.sqrt(s))
    return csc_matrix((signs, rows, indptr), shape=(d, m))


def solve(A, b, eps, iter_budget):
    """Fast approximate LS via Sketch-Preconditioned CGLS.

    This replaces the custom LSQR with a highly optimized Conjugate Gradient
    on the Normal Equations (CGLS) applied to the right-preconditioned system.
    We accumulate the step `dx` directly in the original space to avoid a final
    triangular solve, and we aggressively reuse memory for temporary vectors.
    """
    m, n = A.shape
    rng = np.random.default_rng(12345)

    # Lighter sketch setup
    d = 2 * n

    # Convert A and b to float32 for fast sketching
    A_32 = A.astype(np.float32, copy=False)
    b_32 = b.astype(np.float32, copy=False)

    S = _osnap(m, d, 1, rng)
    SA_32 = S @ A_32
    Sb_32 = S @ b_32

    # Convert to float64 for robust Cholesky factorization
    SA = SA_32.astype(np.float64)
    Sb = Sb_32.astype(np.float64)
    g = SA.T @ Sb

    # Preconditioner via Cholesky of SA^T SA
    syrk, = sla.get_blas_funcs(('syrk',), (SA,))
    G = syrk(alpha=1.0, a=SA.T, trans=0, lower=0)

    try:
        R = sla.cholesky(G, lower=False, overwrite_a=True, check_finite=False)
        x0 = sla.cho_solve((R, False), g, check_finite=False)
    except (sla.LinAlgError, ValueError):
        R = np.linalg.qr(SA, mode="r")
        z_tmp = sla.solve_triangular(R, g, trans='T', lower=False, check_finite=False)
        x0 = sla.solve_triangular(R, z_tmp, trans='N', lower=False, check_finite=False)

    # High-precision initial residual
    b_eff = b - A @ x0
    res2 = np.dot(b_eff, b_eff)
    if res2 <= _TINY:
        return x0

    # CGLS in float32
    R_32 = R.astype(np.float32, copy=False)
    dx = np.zeros(n, dtype=np.float32)
    r = b_eff.astype(np.float32, copy=False)

    # Preallocate temporary arrays for the loop to avoid allocations
    q = np.empty(m, dtype=np.float32)
    at_r = np.empty(n, dtype=np.float32)

    np.dot(A_32.T, r, out=at_r)
    s = sla.solve_triangular(R_32, at_r, trans='T', lower=False, overwrite_b=True, check_finite=False)
    p = s.copy()
    gamma = np.dot(s, s)

    if gamma < _TINY:
        return x0

    for it in range(iter_budget):
        # 1. Apply preconditioner and matrix
        z = sla.solve_triangular(R_32, p, trans='N', lower=False, check_finite=False)
        np.dot(A_32, z, out=q)

        q_norm2 = np.dot(q, q)
        if q_norm2 < _TINY:
            break

        # 2. Update solution and residual in the original space
        alpha = gamma / q_norm2
        dx += alpha * z
        r -= alpha * q

        # 3. Compute next search direction and preconditioned residual
        np.dot(A_32.T, r, out=at_r)
        s = sla.solve_triangular(R_32, at_r, trans='T', lower=False, overwrite_b=True, check_finite=False)

        gamma_next = np.dot(s, s)
        if gamma_next < _TINY:
            break

        # 4. Smart Stopping Test using preconditioned gradient norm
        res2 = np.dot(r, r)
        if gamma_next <= eps * res2:
            break

        beta_cg = gamma_next / gamma

        # In-place update of p to avoid allocation
        p *= beta_cg
        p += s

        gamma = gamma_next

    return x0 + dx.astype(np.float64)
# EVOLVE-BLOCK-END
