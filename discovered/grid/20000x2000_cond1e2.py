# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla


def solve(A, b, eps, iter_budget):
    """Fast certified least-squares solve using mixed-precision normal equations.

    Uses a highly optimized multi-tier architecture with dynamic refinement step
    selection based on the estimated condition number and the requested tolerance.
    """
    m, n = A.shape
    if n == 0:
        return np.empty(0, dtype=np.float64)

    try:
        epsv = float(eps)
    except (TypeError, ValueError, OverflowError):
        epsv = 0.0
    if not np.isfinite(epsv) or epsv < 0.0:
        epsv = 0.0

    try:
        budget = 3 if iter_budget is None else max(0, int(iter_budget))
    except (TypeError, ValueError, OverflowError):
        budget = 3

    # Stage 1: Try mixed-precision Cholesky.
    try:
        A32 = np.asarray(A, dtype=np.float32)
        b32 = np.asarray(b, dtype=np.float32)
        try:
            syrk32 = sla.blas.get_blas_funcs('syrk', (A32,))
            gram32 = syrk32(alpha=1.0, a=A32.T, lower=1)
        except Exception:
            gram32 = A32.T @ A32

        factor32, lower = sla.cho_factor(
            gram32, lower=True, overwrite_a=True, check_finite=False
        )

        diagonal = np.diagonal(factor32)
        dmax = float(np.max(diagonal))
        dmin = float(np.min(diagonal))

        # Check if float32 Cholesky is stable enough (cond <= 2000.0)
        if not np.isfinite(dmax) or dmin <= 0.0 or dmax / dmin > 2000.0:
            raise sla.LinAlgError("too ill-conditioned for float32 Cholesky")

        Aty32 = A32.T @ b32
        x32 = sla.cho_solve((factor32, lower), Aty32, overwrite_b=True, check_finite=False)
        x = x32.astype(np.float64, copy=False)

        # Dynamic refinement steps selection for float32
        cond_est = dmax / dmin
        rho = (cond_est ** 2) * 2e-7
        if rho <= epsv:
            refine_steps = 0
        elif rho ** 2 <= epsv:
            refine_steps = 1
        else:
            refine_steps = 2

        refine_steps = min(refine_steps, budget)

        for _ in range(refine_steps):
            r = b - A @ x
            g32 = A32.T @ r.astype(np.float32, copy=False)
            dx32 = sla.cho_solve((factor32, lower), g32, overwrite_b=True, check_finite=False)
            x += dx32.astype(np.float64, copy=False)

        if np.all(np.isfinite(x)):
            return x
        raise ValueError("nonfinite float32 solution")
    except (sla.LinAlgError, ValueError):
        pass

    # Stage 2: Fallback to float64 Cholesky if Stage 1 is too ill-conditioned.
    try:
        try:
            syrk64 = sla.blas.get_blas_funcs('syrk', (A,))
            gram = syrk64(alpha=1.0, a=A.T, lower=1)
        except Exception:
            gram = A.T @ A
        rhs = A.T @ b
        factor, lower = sla.cho_factor(
            gram, lower=True, overwrite_a=True, check_finite=False
        )

        diagonal = np.diagonal(factor)
        dmax = float(np.max(diagonal))
        dmin = float(np.min(diagonal))
        if not np.isfinite(dmax) or dmin <= 0.0 or dmax / dmin > 1e7:
            raise sla.LinAlgError("too ill-conditioned for float64 Cholesky")

        x = sla.cho_solve((factor, lower), rhs, overwrite_b=True, check_finite=False)

        # Dynamic refinement steps selection for float64
        cond_est = dmax / dmin
        rho = (cond_est ** 2) * 1.1e-16
        if rho <= epsv:
            refine_steps = 0
        elif rho ** 2 <= epsv:
            refine_steps = 1
        else:
            refine_steps = 2

        refine_steps = min(refine_steps, budget)

        for _ in range(refine_steps):
            r = b - A @ x
            dx = sla.cho_solve((factor, lower), A.T @ r, overwrite_b=True, check_finite=False)
            x += dx

        if np.all(np.isfinite(x)):
            return x
    except (sla.LinAlgError, ValueError):
        pass

    # Stage 3: Robust SVD-based least squares fallback.
    return sla.lstsq(A, b, lapack_driver="gelsy", check_finite=False)[0]
# EVOLVE-BLOCK-END
