# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.linalg import lapack
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, lsqr


def solve(A, b, eps, iter_budget):
    """Solve min_x ||A x-b|| using OSNAP-preconditioned Golub-Kahan LSQR."""
    m, n = A.shape
    if n == 0:
        return np.empty(0, dtype=np.float64)

    # Two-sparse OSNAP: inexpensive to apply while generally producing a
    # sufficiently well-conditioned right-preconditioned operator.
    d = min(m, max(2 * n, n + 16))
    s = 2
    count = m * s

    cols = np.repeat(np.arange(m, dtype=np.int32), s)
    rows = np.random.randint(0, d, size=count, dtype=np.int32)
    bits = np.frombuffer(np.random.bytes(count), dtype=np.uint8) & 1

    scale = 1.0 / np.sqrt(float(s))
    signs = bits.astype(np.float64, copy=False)
    signs *= 2.0 * scale
    signs -= scale

    S = csr_matrix((signs, (rows, cols)), shape=(d, m))
    del rows, cols, bits, signs

    # Jointly factor [S A, S b]. The last packed QR column contains the
    # transformed sketched right-hand side in its leading n entries.
    C = np.empty((d, n + 1), dtype=np.float64, order="F")
    C[:, :n] = S @ A
    C[:, n] = S @ b
    del S

    geqrf, = lapack.get_lapack_funcs(("geqrf",), (C,))
    _, _, query, info = geqrf(C, lwork=-1, overwrite_a=1)
    if info != 0:
        return sla.lstsq(
            A, b, cond=None, overwrite_a=False, overwrite_b=False,
            check_finite=False, lapack_driver="gelsy"
        )[0]

    C, tau, work, info = geqrf(
        C, lwork=max(1, int(query[0])), overwrite_a=1
    )
    if info != 0:
        return sla.lstsq(
            A, b, cond=None, overwrite_a=False, overwrite_b=False,
            check_finite=False, lapack_driver="gelsy"
        )[0]

    R = np.array(C[:n, :n], dtype=np.float64, order="F", copy=True)
    qtb = np.array(C[:n, n], dtype=np.float64, copy=True)
    del C, tau, work, query

    trtrs, = lapack.get_lapack_funcs(("trtrs",), (R,))

    # Exact solution of the sketched problem supplies a strong warm start.
    x0, info = trtrs(R, qtb, lower=0, trans=0, overwrite_b=1)
    if info != 0:
        return sla.lstsq(
            A, b, cond=None, overwrite_a=False, overwrite_b=False,
            check_finite=False, lapack_driver="gelsy"
        )[0]
    del qtb

    residual = b - A @ x0
    if float(np.dot(residual, residual)) <= 1e-40:
        return x0

    # R remains implicit: triangular solves are cheaper to set up and more
    # stable than explicitly constructing the inverse of this ill-conditioned
    # factor.
    def rinv(v):
        return trtrs(R, v, lower=0, trans=0)[0]

    def rinvt(v):
        return trtrs(R, v, lower=0, trans=1)[0]

    operator = LinearOperator(
        (m, n),
        matvec=lambda v: A @ rinv(v),
        rmatvec=lambda u: rinvt(A.T @ u),
        dtype=np.float64,
    )

    # For a conditioned operator, the excess squared residual is quadratic
    # in the backward error. The safety factor retains margin for sketch
    # distortion and finite-precision effects.
    eps_value = max(float(eps), 0.0)
    eps_positive = max(eps_value, np.finfo(np.float64).eps)
    tolerance = max(eps_value, 0.1 * np.sqrt(eps_positive))

    correction = lsqr(
        operator,
        residual,
        atol=tolerance,
        btol=tolerance,
        conlim=0.0,
        iter_lim=max(0, int(iter_budget)),
        show=False,
    )[0]

    return x0 + rinv(correction)


# EVOLVE-BLOCK-END
