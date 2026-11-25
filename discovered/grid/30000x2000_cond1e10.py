# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.linalg.lapack import dtrtrs
from scipy.sparse.linalg import LinearOperator, lsqr


_TINY2 = 1e-40


def solve(A, b, eps, iter_budget):
    """Solve min_x ||A x - b||_2 using sampled-QR preconditioned LSQR."""
    m, n = A.shape

    if n == 0:
        return np.empty(0, dtype=np.float64)

    # A modest reduction from 2n lowers both sampled-matrix construction and
    # QR cost while retaining a well-conditioned preconditioned operator.
    d = min(m, max(n + 16, int(1.9 * n)))

    if d == m:
        SA = np.array(A, dtype=np.float64, order="F", copy=True)
        Sb = np.array(b, dtype=np.float64, copy=True)
    else:
        # Reuse the energy array as the probability array to reduce allocations
        # and full memory passes.
        probabilities = np.einsum("ij,ij->i", A, A, optimize=True)
        total = float(probabilities.sum())

        if not np.isfinite(total) or total <= 0.0:
            return np.zeros(n, dtype=np.float64)

        probabilities *= 0.5 / total
        probabilities += 0.5 / m
        probabilities /= probabilities.sum()

        # Sampling without replacement avoids wasting sketch rows on duplicates.
        idx = np.random.choice(m, size=d, replace=False, p=probabilities)

        inclusion = d * probabilities[idx]
        np.minimum(inclusion, 1.0, out=inclusion)
        scale = 1.0 / np.sqrt(inclusion)

        SA = np.array(A[idx], dtype=np.float64, order="F", copy=True)
        SA *= scale[:, None]
        Sb = b[idx] * scale

    # Form this before QR overwrites the sampled matrix.
    rhs = SA.T @ Sb

    R = sla.qr(
        SA,
        mode="r",
        overwrite_a=True,
        check_finite=False
    )
    R = np.asfortranarray(R)

    # Warm start from the sampled normal equations.
    w, info = dtrtrs(R, rhs, lower=0, trans=1, overwrite_b=1)
    if info != 0:
        w = sla.solve_triangular(
            R, rhs, trans="T", lower=False, check_finite=False
        )

    x0, info = dtrtrs(R, w, lower=0, trans=0, overwrite_b=1)
    if info != 0:
        x0 = sla.solve_triangular(
            R, w, lower=False, check_finite=False
        )

    residual = b - A @ x0
    residual_norm2 = float(residual @ residual)
    if residual_norm2 <= _TINY2:
        return x0

    AT = A.T

    def matvec(v):
        z, _ = dtrtrs(R, v, lower=0, trans=0)
        return A @ z

    def rmatvec(u):
        g = AT @ u
        z, _ = dtrtrs(R, g, lower=0, trans=1, overwrite_b=1)
        return z

    operator = LinearOperator(
        (m, n),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64
    )

    # Objective error is quadratic in the normalized normal-equation residual
    # after sketch preconditioning. The cap also prevents an excessively loose
    # test when callers request low accuracy.
    target = max(float(eps), 0.0)
    atol = min(1.0e-2, 0.16 * np.sqrt(target))

    y = lsqr(
        operator,
        residual,
        atol=atol,
        btol=0.0,
        conlim=0.0,
        iter_lim=int(iter_budget),
        show=False
    )[0]

    correction, info = dtrtrs(
        R, y, lower=0, trans=0, overwrite_b=1
    )
    if info != 0:
        correction = sla.solve_triangular(
            R, y, lower=False, check_finite=False
        )

    return x0 + correction


# EVOLVE-BLOCK-END
