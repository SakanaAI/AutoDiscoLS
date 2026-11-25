# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.linalg.blas import dsyrk, dgemv, dnrm2, ddot
from scipy.linalg.lapack import dposv, dpotrs


def solve(A, b, eps, iter_budget):
    """Solve min_x ||A x - b||_2 quickly using SYRK normal equations + certified refinement."""
    m, n = A.shape
    if n == 0:
        return np.empty(0, dtype=A.dtype)

    # Choose orientation to avoid internal BLAS copies.
    if A.flags.f_contiguous:
        work_A = A
        trans_syrk, trans_ax, trans_at = 1, 0, 1
    else:
        # For common C-order A, A.T is typically F-contiguous.
        work_A = A.T
        trans_syrk, trans_ax, trans_at = 0, 1, 0

    # Form Gram matrix (lower triangle only) and rhs.
    ATA = dsyrk(1.0, work_A, trans=trans_syrk, lower=1)
    ATb = dgemv(1.0, work_A, b, trans=trans_at)

    # Solve the normal equations and get the Cholesky factor in one go.
    c, x, info = dposv(ATA, ATb, lower=1, overwrite_a=1, overwrite_b=1)
    if info != 0:
        return sla.lstsq(A, b, lapack_driver="gelsy", check_finite=False)[0]

    if iter_budget <= 0:
        return x

    # Certified threshold for residual objective ratio <= 1 + eps.
    eps = max(float(eps), 0.0)
    tol = np.sqrt(eps * (2.0 + eps)) / (1.0 + eps)
    b_norm = dnrm2(b)
    prev_corr = np.inf
    macheps = np.finfo(np.float64).eps
    round_scale = 8.0 * macheps

    # Preallocate residual and ATr buffers
    r = b.copy()
    ATr = np.empty(n, dtype=np.float64)

    max_outer = min(iter_budget, 6)
    for _ in range(max_outer):
        # Compute r = b - A x
        r[:] = b
        r = dgemv(-1.0, work_A, x, beta=1.0, y=r, trans=trans_ax, overwrite_y=1)
        r_norm = dnrm2(r)

        # Compute ATr = A^T r
        ATr = dgemv(1.0, work_A, r, beta=0.0, y=ATr, trans=trans_at, overwrite_y=1)

        # Solve for correction dx. We do not overwrite ATr so we can compute the dot product.
        dx, info = dpotrs(c, ATr, lower=1, overwrite_b=0)
        if info != 0:
            break

        corr2 = ddot(dx, ATr)
        if corr2 >= 0.0 and np.isfinite(corr2):
            corr = np.sqrt(corr2)
        else:
            break

        x += dx

        roundoff = round_scale * max(r_norm, b_norm, 1.0)
        if corr <= tol * r_norm + roundoff:
            break

        if corr >= prev_corr:
            break
        prev_corr = corr

    if not np.all(np.isfinite(x)):
        return sla.lstsq(A, b, lapack_driver="gelsy", check_finite=False)[0]

    return x
# EVOLVE-BLOCK-END
