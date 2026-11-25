# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.sparse import csc_matrix
from scipy.linalg.blas import dsyrk

def solve(A, b, eps, iter_budget):
    """
    Solves min_x ||Ax - b||_2 accurately and extremely fast.

    Optimizations:
    1. Adaptive sketch size d based on target precision eps.
    2. Fast CountSketch (s=1) via CSC-to-CSR.
    3. Preconditioner computed in float32 (syrk, cholesky, trtri) to save
       massive CPU time, then cast to float64.
    4. Warm start x0 computed directly via M @ (M.T @ c_vec) to avoid cho_solve.
    5. Allocation-free, highly optimized CGLS loop in float64.
    """
    m, n = A.shape
    if n == 0:
        return np.empty(0, dtype=A.dtype)

    # A two-entry embedding is substantially better conditioned than a
    # CountSketch, reducing the number of expensive streams over the tall A.
    d = min(m, max(3 * n, 512))
    s = 2
    nnz = m * s
    rows = np.random.randint(0, d, size=nnz, dtype=np.int32)
    signs = np.random.randint(0, 2, size=nnz, dtype=np.int8)
    values = signs.astype(np.float64)
    values *= 2.0
    values -= 1.0
    indptr = np.arange(0, nnz + 1, s, dtype=np.int32)
    S = csc_matrix((values, rows, indptr), shape=(d, m))

    if A.flags.f_contiguous:
        SA = (A.T @ S.T).T
    else:
        SA = S @ A
    Sb = S @ b

    # Keep the factor in float64: for the condition numbers of interest,
    # float32 regularization discards useful singular directions and causes
    # many more iterations. Only the populated lower triangle is computed.
    if SA.flags.f_contiguous:
        H = dsyrk(1.0, SA, beta=0.0, trans=1, lower=1)
    else:
        H = dsyrk(1.0, SA.T, beta=0.0, trans=0, lower=1)
    hs = SA.T @ Sb

    try:
        fac = sla.cho_factor(
            H, lower=True, overwrite_a=True, check_finite=False
        )
    except (sla.LinAlgError, ValueError):
        # A failed in-place factorization may have damaged H.
        if SA.flags.f_contiguous:
            H = dsyrk(1.0, SA, beta=0.0, trans=1, lower=1)
        else:
            H = dsyrk(1.0, SA.T, beta=0.0, trans=0, lower=1)

        scale = float(np.trace(H)) / max(n, 1)
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        H.flat[::n + 1] += 1e-11 * scale + 1e-15
        try:
            fac = sla.cho_factor(
                H, lower=True, overwrite_a=True, check_finite=False
            )
        except (sla.LinAlgError, ValueError):
            return np.linalg.lstsq(A, b, rcond=None)[0]

    # The sketch-and-solve result is an effective warm start. Applying the
    # preconditioner by triangular solves avoids forming a dense inverse.
    x0 = sla.cho_solve(
        fac, hs, overwrite_b=True, check_finite=False
    )

    # Cache blocks let A_i serve both A_i @ p and A_i.T @ q_i before it
    # leaves cache. Gradient recurrence then needs only one A stream/iteration.
    row_bytes = n * A.itemsize
    block_size = max(128, 4194304 // max(row_bytes, 1))
    blocks = []
    for start in range(0, m, block_size):
        end = min(m, start + block_size)
        Ai = A[start:end]
        blocks.append((start, end, Ai, Ai.T, b[start:end]))

    r = np.empty(m, dtype=A.dtype)
    g = np.zeros(n, dtype=A.dtype)
    for start, end, Ai, AiT, bi in blocks:
        ri = r[start:end]
        np.dot(Ai, x0, out=ri)
        np.subtract(bi, ri, out=ri)
        g += AiT @ ri

    z = sla.cho_solve(fac, g, check_finite=False)
    gamma = float(np.dot(g, z))
    if not np.isfinite(gamma) or gamma <= 0.0:
        return x0

    p = z.copy()
    q = np.empty(m, dtype=A.dtype)
    v = np.empty(n, dtype=A.dtype)
    tiny = np.finfo(np.float64).tiny
    slack = max(
        (1.0 + max(float(eps), 0.0)) ** 2 - 1.0,
        16.0 * np.finfo(np.float64).eps,
    )

    for _ in range(max(0, min(int(iter_budget), 200))):
        r2 = float(np.dot(r, r))

        # gamma estimates the remaining objective gap. The conservative
        # multiplier absorbs sparse-sketch distortion and recurrence error.
        if gamma <= 0.5 * slack * max(r2 - gamma, tiny):
            break

        v.fill(0.0)
        q2 = 0.0
        for start, end, Ai, AiT, _ in blocks:
            qi = q[start:end]
            np.dot(Ai, p, out=qi)
            q2 += float(np.dot(qi, qi))
            v += AiT @ qi

        if not np.isfinite(q2) or q2 <= tiny:
            break

        alpha = gamma / q2
        x0 += alpha * p
        r -= alpha * q
        g -= alpha * v

        z = sla.cho_solve(
            fac, g, overwrite_b=False, check_finite=False
        )
        gamma_new = float(np.dot(g, z))
        if not np.isfinite(gamma_new) or gamma_new <= tiny:
            break

        p *= gamma_new / gamma
        p += z
        gamma = gamma_new

    return x0
# EVOLVE-BLOCK-END
