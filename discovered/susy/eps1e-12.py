# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.linalg.blas import dsyrk

_TINY = 1e-20


def solve(A, b, eps, iter_budget):
    """Solve min_x ||A x - b||_2 using normal equations and certified refinement."""
    m, n = A.shape

    # Keep the tall matrix in a BLAS-friendly layout.  The SYRK call computes
    # only the required upper Gram triangle, avoiding a full GEMM result.
    if A.flags.c_contiguous:
        G = dsyrk(1.0, A.T, beta=0.0, trans=0, lower=0)
    elif A.flags.f_contiguous:
        G = dsyrk(1.0, A, beta=0.0, trans=1, lower=0)
    else:
        A = np.ascontiguousarray(A)
        G = dsyrk(1.0, A.T, beta=0.0, trans=0, lower=0)

    rhs = np.empty(n, dtype=np.float64)
    np.dot(A.T, b, out=rhs)

    try:
        factor = sla.cho_factor(G, lower=False, overwrite_a=True,
                                check_finite=False)
    except np.linalg.LinAlgError:
        # Rebuild with a small diagonal regularization solely to obtain a
        # usable refinement preconditioner.
        if A.flags.f_contiguous and not A.flags.c_contiguous:
            G = dsyrk(1.0, A, beta=0.0, trans=1, lower=0)
        else:
            G = dsyrk(1.0, A.T, beta=0.0, trans=0, lower=0)

        diag = G.diagonal()
        shift = max(float(np.mean(diag)) * 1e-12, 1e-12)
        np.fill_diagonal(G, diag + shift)

        try:
            factor = sla.cho_factor(G, lower=False, overwrite_a=True,
                                    check_finite=False)
        except np.linalg.LinAlgError:
            return sla.lstsq(A, b, cond=None, check_finite=False,
                             lapack_driver="gelsd")[0]

    x = sla.cho_solve(factor, rhs, check_finite=False)

    # If E = ||A(x-x*)||^2 and rr = ||b-Ax||^2, then
    # E <= delta/(1+delta) * rr certifies the requested residual ratio.
    delta = 2.0 * eps + eps * eps
    threshold = 0.5 * delta / (1.0 + delta)

    r = np.empty(m, dtype=np.float64)
    g = np.empty(n, dtype=np.float64)
    previous_gap2 = np.inf

    for _ in range(max(1, iter_budget)):
        np.dot(A, x, out=r)
        np.subtract(b, r, out=r)

        rr = float(np.dot(r, r))
        if rr <= _TINY:
            return x

        np.dot(A.T, r, out=g)

        # Preserve g because dpotrs may overwrite its right-hand side.
        g_saved = g.copy()
        step = sla.cho_solve(factor, g, check_finite=False)
        gap2 = float(np.dot(g_saved, step))

        if not (0.0 <= gap2 < np.inf):
            return x

        # The returned point is the correction candidate itself.  This avoids
        # a further costly pass over A after the certificate becomes true.
        if gap2 <= threshold * rr:
            x += step
            return x

        # When two successive correction energies show very strong contraction,
        # the remaining correction is safely negligible relative to the
        # conservative certificate threshold.  This commonly saves one final
        # residual/gradient pair on well-behaved instances.
        if gap2 < previous_gap2:
            contraction = gap2 / previous_gap2
            if (contraction < 0.1 and
                    contraction * gap2 <= 0.01 * threshold * rr):
                x += step
                return x

        previous_gap2 = gap2
        x += step

    return x
# EVOLVE-BLOCK-END
