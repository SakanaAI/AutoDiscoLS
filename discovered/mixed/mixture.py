# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.sparse import csr_matrix, csc_matrix
from scipy.sparse.linalg import LinearOperator, lsqr


def solve(A, b, eps, iter_budget):
    """Solve min_x ||A x - b||_2 using highly optimized OSNAP-Cholesky preconditioned LSQR."""
    m, n = A.shape

    if n == 0:
        return np.empty(0, dtype=np.float64)
    if m == 0:
        return np.zeros(n, dtype=np.float64)

    # A slightly stronger embedding materially reduces expensive full passes
    # over A in LSQR.  Its additional sparse sketching cost is small compared
    # with even a few dense A/A.T Krylov products.
    d = min(m, 3 * n)
    s = 4
    sketch_nnz = m * s

    # Fast CSC construction to avoid np.repeat and np.arange for cols
    indptr = np.arange(0, sketch_nnz + 1, s, dtype=np.int32)
    rows = np.random.randint(0, d, size=sketch_nnz, dtype=np.int32)
    signs = np.random.randint(0, 2, size=sketch_nnz).astype(np.float64)
    signs = signs * 1.4142135623730951 - 0.7071067811865475

    S = csc_matrix((signs, rows, indptr), shape=(d, m)).tocsr()
    SA = S @ A
    Sb = S @ b

    del S, rows, indptr, signs

    # Cholesky-QR of the sketch. Since SA is C-contiguous, SA.T is F-contiguous.
    # dsyrk with trans=0 on SA.T avoids copying SA to Fortran format.
    c = SA.T @ Sb
    G = sla.blas.dsyrk(
        alpha=1.0,
        a=SA.T,
        trans=0,
        lower=0,
    )

    try:
        R = sla.cholesky(
            G,
            lower=False,
            overwrite_a=True,
            check_finite=False,
        )
    except (np.linalg.LinAlgError, ValueError):
        R = np.linalg.qr(SA, mode="r")

    del G, SA, Sb

    # Sketched least-squares warm start
    z = sla.solve_triangular(
        R, c, lower=False, trans="T", overwrite_b=True, check_finite=False
    )
    x0 = sla.solve_triangular(
        R, z, lower=False, overwrite_b=True, check_finite=False
    )
    del c, z

    if int(iter_budget) <= 0:
        return x0

    b_eff = b - A @ x0
    if not np.any(b_eff):
        return x0

    def matvec(v):
        return A @ sla.solve_triangular(
            R, v, lower=False, check_finite=False
        )

    def rmatvec(u):
        g = A.T @ u
        return sla.solve_triangular(
            R, g, lower=False, trans="T", overwrite_b=True, check_finite=False
        )

    op = LinearOperator(
        (m, n),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64,
    )

    requested_eps = max(0.0, float(eps))
    # The excess least-squares objective is quadratic in the correction.
    # With the well-conditioned sketched right preconditioner, sqrt(eps)
    # normal-residual accuracy is therefore sufficient; the former factor
    # oversolved by roughly an order of magnitude.
    tol = max(
        0.5 * np.sqrt(requested_eps),
        10.0 * np.finfo(np.float64).eps,
    )

    y = lsqr(
        op,
        b_eff,
        atol=tol,
        btol=0.0,
        conlim=0.0,
        iter_lim=int(iter_budget),
        show=False,
    )[0]

    correction = sla.solve_triangular(
        R, y, lower=False, overwrite_b=True, check_finite=False
    )
    return x0 + correction


# EVOLVE-BLOCK-END
