# EVOLVE-BLOCK-START
import numpy as np
from scipy.linalg import blas, lapack


_TINY = 1e-28


def solve(A, b, eps, iter_budget):
    """
    Random row-subset least squares followed by true-residual PCG refinement.
    """
    m, n = A.shape
    if n == 0:
        return np.empty(0, dtype=np.float64)

    ep = max(float(eps), 0.0)
    budget = max(0, int(iter_budget))

    # Choose enough rows to make the sampled normal matrix useful while
    # keeping its O(d*n^2) construction compact for low-accuracy requests.
    allowance = ep * (2.0 + ep)
    if allowance > 0.0:
        ratio = 1.0 + 1.50 / allowance
    else:
        ratio = 4.0
    ratio = min(4.0, max(1.38, ratio))

    d = min(m, max(n + 64, int(np.ceil(ratio * n))))
    if d <= n or d == m:
        return np.linalg.lstsq(A, b, rcond=None)[0]

    # Sampling without replacement avoids collisions and completely removes
    # sparse-sketch construction and sparse-dense multiplication.
    idx = np.random.choice(m, size=d, replace=False)
    SA = np.asarray(A[idx, :], dtype=np.float64, order="C")
    Sb = np.asarray(b[idx], dtype=np.float64).copy()
    del idx

    # Normalize so SA.T @ SA estimates A.T @ A rather than (d/m) A.T @ A.
    scale = np.sqrt(float(m) / float(d))
    SA *= scale
    Sb *= scale

    SAT = SA.T
    gram = blas.dsyrk(
        alpha=1.0, a=SAT, trans=0, lower=1, overwrite_c=0
    )

    diag = gram.flat[::n + 1]
    diag_scale = max(float(np.max(np.abs(diag))), 1.0)
    diag += 1e-13 * diag_scale

    chol, info = lapack.dpotrf(
        gram, lower=1, clean=0, overwrite_a=1
    )

    if info != 0:
        shift = 1e-11 * diag_scale
        for _ in range(5):
            trial = blas.dsyrk(
                alpha=1.0, a=SAT, trans=0, lower=1, overwrite_c=0
            )
            trial.flat[::n + 1] += shift
            chol, info = lapack.dpotrf(
                trial, lower=1, clean=0, overwrite_a=1
            )
            if info == 0:
                break
            shift *= 100.0

        if info != 0:
            return np.linalg.lstsq(A, b, rcond=None)[0]

    rhs = blas.dgemv(
        alpha=1.0, a=SAT, x=Sb, trans=0, overwrite_y=0
    )
    x, info = lapack.dpotrs(
        chol, rhs, lower=1, overwrite_b=1
    )

    del SA, SAT, Sb, gram, rhs

    if info != 0 or not np.all(np.isfinite(x)):
        return np.linalg.lstsq(A, b, rcond=None)[0]

    if budget == 0:
        return x

    r = b - A @ x
    rn2 = float(np.dot(r, r))
    bscale = max(float(np.dot(b, b)), 1.0)

    if rn2 <= _TINY * bscale:
        return x

    g = A.T @ r
    z, info = lapack.dpotrs(
        chol, g, lower=1, overwrite_b=0
    )
    if info != 0:
        return x

    gamma = float(np.dot(g, z))
    if not np.isfinite(gamma) or gamma <= _TINY:
        return x

    # If r = r_* + q, the exact target is
    # ||q||^2 <= tau ||r||^2. The sampled inverse-Hessian energy estimates
    # ||q||^2, with an aspect-ratio correction for finite-sample inflation.
    target = 1.0 + ep
    tau = max(0.0, 1.0 - 1.0 / (target * target))
    aspect_gap = max(1.0 - float(n) / float(d), 0.10)
    stop_factor = min(8.0, tau / (aspect_gap * aspect_gap))

    if gamma <= stop_factor * rn2:
        return x

    p = z.copy()
    Ap = np.empty(m, dtype=np.float64)
    q = np.empty(n, dtype=np.float64)
    max_iter = min(budget, 32)

    for k in range(max_iter):
        np.dot(A, p, out=Ap)
        denom = float(np.dot(Ap, Ap))
        if not np.isfinite(denom) or denom <= _TINY:
            break

        alpha = gamma / denom
        x += alpha * p
        r -= alpha * Ap
        rn2 = float(np.dot(r, r))

        if rn2 <= _TINY * bscale:
            return x

        # Use the CG recurrence for the normal residual, avoiding a separate
        # A.T @ r pass. Recompute periodically to control roundoff drift.
        np.dot(A.T, Ap, out=q)
        g -= alpha * q

        restart = ((k + 1) & 7) == 0
        if restart:
            np.dot(A.T, r, out=g)

        z, info = lapack.dpotrs(
            chol, g, lower=1, overwrite_b=0
        )
        if info != 0:
            break

        gamma_new = float(np.dot(g, z))
        if not np.isfinite(gamma_new) or gamma_new <= _TINY:
            return x

        if gamma_new <= stop_factor * rn2:
            return x

        if restart or gamma <= _TINY:
            p[:] = z
        else:
            p *= gamma_new / gamma
            p += z

        gamma = gamma_new

    return x
# EVOLVE-BLOCK-END
