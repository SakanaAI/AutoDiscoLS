# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla


def solve(A, b, eps, iter_budget):
    """
    Row-sampled QR-preconditioned CGLS for dense tall least squares.

    A sampled-row QR avoids the full dense CountSketch accumulation pass.
    The sampled restriction has operator norm one, which gives the rigorous
    bound sigma_min(A R^{-1}) >= 1 used by the stopping certificate.
    """
    m, n = A.shape
    d = min(3 * n, m)

    # Sampling without replacement makes the sampled restriction an exact
    # row-selection operator with norm one.  Materializing only d rows is
    # substantially cheaper than hashing and accumulating all m rows.
    try:
        indices = np.random.choice(m, size=d, replace=False)
        SA = np.ascontiguousarray(A[indices, :])
        Sb = np.ascontiguousarray(b[indices])
        R = np.linalg.qr(SA, mode="r")

        diagonal = np.diag(R)
        if (not np.all(np.isfinite(diagonal))) or np.any(diagonal == 0.0):
            return np.linalg.lstsq(A, b, rcond=None)[0]
    except Exception:
        return np.linalg.lstsq(A, b, rcond=None)[0]

    # Least-squares solution on the sampled rows, used as a warm start.
    try:
        rhs = SA.T @ Sb
        rhs = sla.solve_triangular(
            R, rhs, trans="T", lower=False,
            overwrite_b=True, check_finite=False
        )
        x0 = sla.solve_triangular(
            R, rhs, lower=False,
            overwrite_b=True, check_finite=False
        )
    except Exception:
        return np.linalg.lstsq(A, b, rcond=None)[0]

    # x = x0 + R^{-1} y, and CGLS is run on B = A R^{-1}.
    r = np.empty(m, dtype=A.dtype)
    q = np.empty(m, dtype=A.dtype)
    w = np.empty(n, dtype=A.dtype)
    s = np.empty(n, dtype=A.dtype)
    z = np.empty(n, dtype=A.dtype)
    y = np.zeros(n, dtype=A.dtype)

    A.dot(x0, out=r)
    np.subtract(b, r, out=r)

    A.T.dot(r, out=w)
    s[...] = w
    try:
        s = sla.solve_triangular(
            R, s, trans="T", lower=False,
            overwrite_b=True, check_finite=False
        )
    except Exception:
        return np.linalg.lstsq(A, b, rcond=None)[0]

    gamma = float(np.dot(s, s))
    rnorm2 = float(np.dot(r, r))

    # For B=A R^{-1}, sampled rows B_I are orthonormal, so
    # sigma_min(B)^2 >= 1.  Hence ||B^T r||^2 bounds the remaining
    # reducible residual energy.  The small margin covers BLAS recurrence
    # roundoff while retaining a considerably looser test than CountSketch.
    effective_eps = max(float(eps), np.finfo(A.dtype).eps)
    excess = (1.0 + effective_eps) ** 2 - 1.0
    stop_ratio = 0.90 * excess / (1.0 + excess)

    p = s.copy()
    converged = gamma <= stop_ratio * rnorm2

    for _ in range(iter_budget):
        if converged:
            break

        z[...] = p
        try:
            z = sla.solve_triangular(
                R, z, lower=False,
                overwrite_b=True, check_finite=False
            )
        except Exception:
            return np.linalg.lstsq(A, b, rcond=None)[0]

        A.dot(z, out=q)
        qnorm2 = float(np.dot(q, q))
        if (not np.isfinite(qnorm2)) or qnorm2 <= 0.0:
            break

        alpha = gamma / qnorm2
        if not np.isfinite(alpha):
            break

        y += alpha * p
        q *= alpha
        r -= q

        A.T.dot(r, out=w)
        s[...] = w
        try:
            s = sla.solve_triangular(
                R, s, trans="T", lower=False,
                overwrite_b=True, check_finite=False
            )
        except Exception:
            return np.linalg.lstsq(A, b, rcond=None)[0]

        gamma_new = float(np.dot(s, s))
        rnorm2 = float(np.dot(r, r))
        if (not np.isfinite(gamma_new)) or (not np.isfinite(rnorm2)):
            break

        if gamma_new <= stop_ratio * rnorm2:
            gamma = gamma_new
            converged = True
            break

        if gamma <= 0.0:
            break

        p *= gamma_new / gamma
        p += s
        gamma = gamma_new

    if not converged:
        return np.linalg.lstsq(A, b, rcond=None)[0]

    # The in-loop certificate has already been evaluated on the final CGLS
    # residual.  Reconstructing needs just one triangular solve; recomputing
    # A @ x and A.T @ (b-Ax) would cost an additional full iteration.
    try:
        correction = sla.solve_triangular(
            R, y, lower=False, overwrite_b=True, check_finite=False
        )
        return x0 + correction
    except Exception:
        return np.linalg.lstsq(A, b, rcond=None)[0]
# EVOLVE-BLOCK-END
