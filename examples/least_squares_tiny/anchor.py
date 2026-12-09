"""FROZEN co-timing anchor: a copy of the initial program's algorithm that never changes.

Every candidate is scored as `t_solve / t_anchor`, timed on the same matrix in the same process, so
whatever the machine is doing divides out of the pair. It is a copy of `initial_program.py`'s `solve`
rather than an import, because the initial program is evolvable and the anchor must not be.
"""
import numpy as np
import scipy.sparse as sp
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, lsqr


def solve(A, b, eps, iter_budget):
    """Sketch-and-precondition: OSNAP sparse sketch, factor the small sketch, run LSQR on the preconditioned system."""
    m, n = A.shape
    d, s = 3 * n, 8                                               # OSNAP: d sketch rows, s nonzeros per column
    blk = d // s
    rows = np.arange(s) * blk + np.random.randint(0, blk, size=(m, s))   # one nonzero per block of d//s rows
    signs = np.random.choice((-1.0, 1.0), size=(m, s)) / np.sqrt(s)
    S = sp.csr_matrix((signs.ravel(), (rows.ravel(), np.repeat(np.arange(m), s))), shape=(d, m))
    As, bs = S @ A, S @ b                                         # the sketch: d x n, much smaller than A
    R = np.linalg.qr(As, mode="r")                                # n x n upper-triangular
    M = sla.solve_triangular(R, np.eye(n))                        # M = R^-1, the right-preconditioner

    # Warm start: solve the sketched problem outright, then iterate on what is LEFT. LSQR halts on
    # ||r|| <= btol * ||rhs||; with the raw b (norm ~1, optimal residual ~1e-3) that threshold sits at
    # the answer and LSQR stops just short of the gate. Iterating on b - A @ x0, whose norm is already
    # ~r*, makes btol a genuinely relative tolerance.
    x0 = M @ (M.T @ (As.T @ bs))                                  # sketch-and-solve
    b_eff = b - A @ x0
    op = LinearOperator((m, n), matvec=lambda v: A @ (M @ v),
                        rmatvec=lambda u: M.T @ (A.T @ u), dtype=np.float64)
    y = lsqr(op, b_eff, atol=eps, btol=eps, conlim=0, iter_lim=iter_budget)[0]
    return x0 + M @ y
