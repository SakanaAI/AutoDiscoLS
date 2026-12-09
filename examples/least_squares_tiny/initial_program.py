# EVOLVE-BLOCK-START
import numpy as np
import scipy.sparse as sp
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, lsqr


def solve(A, b, eps, iter_budget):
    """Return x (n,) minimizing ||A x - b||_2, accurate enough that ||A x - b|| <= (1 + eps) * the true minimum.

    Nothing tells you when you have got there: deciding that is part of the problem. This program sketches A
    with an OSNAP sparse sign sketch, factors the (much smaller) sketch to build a right-preconditioner, and
    hands the well-conditioned system to LSQR, which stops on its own backward-error test at tolerance
    `eps`. Because the preconditioned operator A @ M has condition number ~1, a backward error of eps there
    buys a true residual comfortably inside (1 + eps).

    `iter_budget` is advice, not a rule: the same iteration cap the reference solvers get. A direct solve
    is free to ignore it and pay for whatever it costs in wall-clock.
    """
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


# EVOLVE-BLOCK-END

# ── Fixed tail, outside the evolve block ───────────────────────────────────────────────────────────
# ShinkaEvolve calls `run_solve`; the timing, the co-timed anchor and the accuracy gate live in the
# hidden harness, so the search only ever sees `solve` above.
from program_run import run_solve as _run


def run_solve(A, b, eps, iter_budget, r_star, seed):
    return _run(solve, A, b, eps, iter_budget, r_star, seed)
