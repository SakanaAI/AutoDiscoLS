# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla

def solve(A, b, eps, iter_budget):
    """
    Super-fast overdetermined least-squares solver:
    1) Solves normal equations via fast Cholesky factorization.
    2) Estimates optimal residual and gradient in O(n^2) to perform
       the exact stopping check without doing costly O(mn) matvecs.
    3) Falls back to exact computation and one-step refinement if needed.
    """
    m, n = A.shape

    # 1. Compute AtA and Atb using optimized NumPy GEMM/GEMV
    AtA = A.T @ A
    Atb = A.T @ b

    # 2. Diagonal boost for stability
    tr = float(AtA.diagonal().sum())
    lam = max(1e-14 * tr / n, 1e-20)

    # Add the boost to AtA in-place (AtA is a temporary copy, so this is safe)
    np.fill_diagonal(AtA, AtA.diagonal() + lam)

    # 3. Cholesky factorization
    try:
        c, lower = sla.cho_factor(AtA, lower=False, overwrite_a=False, check_finite=False)
        x = sla.cho_solve((c, lower), Atb, overwrite_b=False, check_finite=False)
    except Exception:
        # Robust fallback for extreme cases
        return sla.lstsq(A, b, lapack_driver="gelsy", check_finite=False)[0]

    # 4. Ultra-fast exact stopping test
    b_norm2 = b.dot(b)
    if b_norm2 <= 1e-20:
        return np.zeros(n, dtype=A.dtype)

    tol_factor = (2.0 * eps + eps**2) / (1.0 + eps)**2

    # O(n^2) gradient and residual estimation
    AtA_x = AtA @ x
    unreg_AtA_x = AtA_x - lam * x
    g = Atb - unreg_AtA_x
    r_norm2 = b_norm2 - 2.0 * x.dot(Atb) + x.dot(unreg_AtA_x)

    # If the residual might have had catastrophic cancellation (highly consistent system),
    # fall back to exact O(mn) calculation.
    if r_norm2 < 1e-11 * b_norm2:
        r = b - A @ x
        r_norm2 = r.dot(r)
        g = A.T @ r

    dx = sla.cho_solve((c, lower), g, check_finite=False)
    w_norm2 = max(g.dot(dx), 0.0)

    # Typical case: returns immediately here after almost zero extra cost
    if w_norm2 <= tol_factor * r_norm2:
        return x

    # 5. Iterative Refinement
    x += dx

    # Small budget loop for refinement; usually 1 step is more than enough
    for _ in range(min(5, iter_budget)):
        r = b - A @ x
        r_norm2 = r.dot(r)
        if r_norm2 <= 1e-20:
            return x
        g = A.T @ r
        dx = sla.cho_solve((c, lower), g, check_finite=False)
        w_norm2 = max(g.dot(dx), 0.0)
        if w_norm2 <= tol_factor * r_norm2:
            return x
        x += dx

    return x
# EVOLVE-BLOCK-END
