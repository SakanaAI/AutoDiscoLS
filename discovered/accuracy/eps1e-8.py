# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpotrf, dpotrs

# Small constant for finite-precision breakdown guards.
_TINY = 1e-20


class CholeskyPreconditioner:
    """Encapsulates the creation and application of the Cholesky/QR preconditioner."""

    def __init__(self, A):
        n = A.shape[1]
        # Compute the upper triangle of A.T @ A using BLAS dsyrk
        if A.flags.f_contiguous:
            C = dsyrk(1.0, A, trans=1, lower=0)
        else:
            C = dsyrk(1.0, A.T, trans=0, lower=0)

        # Factor in place through LAPACK, avoiding the high-level wrapper and
        # an unconditional n-by-n copy on the overwhelmingly common success path.
        self.R, info = dpotrf(C, lower=0, overwrite_a=True, clean=0)
        if info > 0:
            # POTRF may partially overwrite its input on failure, so reconstruct
            # the Gram matrix before applying a regularized robust fallback.
            if A.flags.f_contiguous:
                C = dsyrk(1.0, A, trans=1, lower=0)
            else:
                C = dsyrk(1.0, A.T, trans=0, lower=0)
            diag_mean = float(np.trace(C)) / max(n, 1)
            C.flat[::n + 1] += 1e-11 * max(diag_mean, np.finfo(float).tiny)
            self.R, info = dpotrf(C, lower=0, overwrite_a=True, clean=0)
            if info > 0:
                # Extreme rank-deficient fallback.
                self.R = sla.qr(A, mode="r")[0]

    def solve(self, b):
        """Solves the system R^T R x = b using LAPACK dpotrs with fallback."""
        try:
            x, info = dpotrs(self.R, b, lower=0, overwrite_b=True)
            if info == 0:
                return x
        except Exception:
            pass
        # Robust fallback using triangular solves
        try:
            y = sla.solve_triangular(self.R, b, trans='T', lower=False, check_finite=False)
            return sla.solve_triangular(self.R, y, lower=False, check_finite=False)
        except Exception:
            return np.zeros_like(b)


def solve(A, b, eps, iter_budget):
    """Return x (n,) minimizing ||A x - b||_2, accurate enough that ||Ax - b|| <= (1+eps) * the true minimum."""
    m, n = A.shape

    # Build the preconditioner
    prec = CholeskyPreconditioner(A)

    # Warm start: solve the normal equations directly
    w = A.T @ b
    x = prec.solve(w)

    r = b - A @ x
    rr = r @ r
    if rr <= _TINY:
        return x

    # Iterative Refinement with dual-stopping criteria
    prev_rr = rr
    threshold = max(1.8 * float(eps), 1e-15)

    for _ in range(int(iter_budget)):
        g = A.T @ r
        dx = prec.solve(g)

        # Exact objective gap estimate: v^T v = g^T (A^T A)^{-1} g = g^T dx
        v_norm_sq = g @ dx
        if v_norm_sq <= threshold * rr:
            return x

        x += dx
        r = b - A @ x
        rr = r @ r

        # Stop if we hit finite-precision limits or if residual stops improving
        if rr <= _TINY or rr >= prev_rr * 0.99:
            return x
        prev_rr = rr

    return x
# EVOLVE-BLOCK-END
