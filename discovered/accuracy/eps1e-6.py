# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dposv, dpotrs


def solve(A, b, eps, iter_budget):
    """
    Solve min_x ||A x - b||_2 using a subset-certified, preconditioned
    conjugate-gradient method with a direct normal-equation fallback.
    """
    m, n = A.shape
    if n == 0:
        return np.empty(0, dtype=A.dtype)

    b2 = float(np.dot(b, b))
    if b2 == 0.0:
        return np.zeros(n, dtype=A.dtype)

    if not (A.flags.c_contiguous or A.flags.f_contiguous):
        A = np.ascontiguousarray(A)

    target = max(float(eps), 0.0)
    tau = target * (2.0 + target) / ((1.0 + target) ** 2)
    certified_tau = 0.5 * tau
    trigger_tau = 0.25 * tau

    # Use enough rows for a strong preconditioner while retaining a sizable
    # reduction in the dominant Gram-matrix construction cost.
    sample_rows = min(m, max(n + 32, 4 * n))
    use_sketch = sample_rows < 0.70 * m and int(iter_budget) > 0

    if use_sketch:
        try:
            # A contiguous prefix avoids the large gather/copy required by a
            # randomly indexed sketch. The certificate remains valid for any
            # row subset; poor subsets simply activate the direct fallback.
            if A.flags.c_contiguous:
                B = A[:sample_rows]
            else:
                B = np.asfortranarray(A[:sample_rows])

            bs = b[:sample_rows]

            H = np.empty((n, n), dtype=np.float64, order="F")
            if B.flags.c_contiguous:
                H = dsyrk(
                    alpha=1.0, a=B.T, beta=0.0, c=H,
                    trans=0, lower=0, overwrite_c=1
                )
            else:
                H = dsyrk(
                    alpha=1.0, a=B, beta=0.0, c=H,
                    trans=1, lower=0, overwrite_c=1
                )

            hs = B.T @ bs
            c, x, info = dposv(
                H, hs, lower=0, overwrite_a=1, overwrite_b=1
            )
            if info != 0:
                raise np.linalg.LinAlgError("subset Gram matrix is not SPD")

            del B, H, hs

            # Start from the subset least-squares solution.
            r = b - A @ x
            g = A.T @ r
            z, info = dpotrs(c, g, lower=0, overwrite_b=0)
            if info != 0:
                raise np.linalg.LinAlgError("preconditioner solve failed")

            rz = float(np.dot(g, z))
            f = float(np.dot(r, r))

            if not np.isfinite(rz) or rz < 0.0:
                raise FloatingPointError("invalid initial certificate")

            # Since H = B.T B <= A.T A,
            #
            #   objective excess
            #       = g.T (A.T A)^(-1) g
            #       <= g.T H^(-1) g.
            #
            # Thus rz <= tau*||r||^2 is an observable sufficient condition.
            if f == 0.0 or rz <= certified_tau * f:
                return x

            p = z.copy()
            max_iterations = min(max(int(iter_budget), 1), 48)
            initial_ratio = rz / max(f, 1e-300)

            for k in range(max_iterations):
                w = A @ p
                denom = float(np.dot(w, w))
                if not np.isfinite(denom) or denom <= 0.0:
                    raise FloatingPointError("PCG curvature breakdown")

                Gp = A.T @ w
                alpha = rz / denom
                if not np.isfinite(alpha):
                    raise FloatingPointError("invalid PCG step")

                x += alpha * p
                r -= alpha * w
                g -= alpha * Gp

                z_new, info = dpotrs(c, g, lower=0, overwrite_b=0)
                if info != 0:
                    raise np.linalg.LinAlgError("preconditioner solve failed")

                rz_new = float(np.dot(g, z_new))
                if not np.isfinite(rz_new) or rz_new < 0.0:
                    raise FloatingPointError("PCG lost positive definiteness")

                f = float(np.dot(r, r))
                if f == 0.0:
                    return x

                if rz_new <= trigger_tau * f:
                    # Recompute both residual and gradient before accepting so
                    # recurrence drift cannot invalidate the stopping test.
                    r = b - A @ x
                    g = A.T @ r
                    z_new, info = dpotrs(c, g, lower=0, overwrite_b=0)
                    if info != 0:
                        raise np.linalg.LinAlgError(
                            "certificate solve failed"
                        )

                    rz_new = float(np.dot(g, z_new))
                    f = float(np.dot(r, r))

                    if (
                        np.isfinite(rz_new)
                        and rz_new >= 0.0
                        and (f == 0.0 or rz_new <= certified_tau * f)
                    ):
                        return x

                    # Restart after replacing recurrent quantities by freshly
                    # evaluated ones.
                    p = z_new.copy()
                    rz = rz_new
                    continue

                # Abandon a clearly ineffective subset before it creates a
                # long-tail runtime; the direct path below is predictable.
                if k == 15 and rz_new / max(f, 1e-300) > 0.5 * initial_ratio:
                    raise RuntimeError("ineffective subset preconditioner")

                beta = rz_new / rz
                if not np.isfinite(beta) or beta < 0.0:
                    p = z_new.copy()
                else:
                    p *= beta
                    p += z_new

                z = z_new
                rz = rz_new

        except Exception:
            # Any sketch or Krylov failure is handled by the direct path.
            pass

    # Predictable direct fallback: exact full Gram matrix, Cholesky solve,
    # and certificate-driven iterative refinement.
    try:
        AtA = np.empty((n, n), dtype=np.float64, order="F")
        if A.flags.c_contiguous:
            AtA = dsyrk(
                alpha=1.0, a=A.T, beta=0.0, c=AtA,
                trans=0, lower=0, overwrite_c=1
            )
        else:
            AtA = dsyrk(
                alpha=1.0, a=A, beta=0.0, c=AtA,
                trans=1, lower=0, overwrite_c=1
            )

        Atb = A.T @ b
        c, x, info = dposv(
            AtA, Atb, lower=0, overwrite_a=1, overwrite_b=1
        )
        if info != 0:
            raise np.linalg.LinAlgError("full Gram matrix is not SPD")

        refinement_rounds = max(1, min(int(iter_budget), 4))
        certified = False

        for _ in range(refinement_rounds):
            r = b - A @ x
            f = float(np.dot(r, r))
            if f == 0.0:
                return x

            g = A.T @ r
            step, info = dpotrs(c, g, lower=0, overwrite_b=0)
            if info != 0:
                raise np.linalg.LinAlgError("refinement solve failed")

            q = float(np.dot(g, step))
            if not np.isfinite(q):
                raise FloatingPointError("invalid refinement certificate")

            x += step

            # The correction improves the iterate even when the certificate
            # describes the objective before that correction.
            if max(q, 0.0) <= certified_tau * f:
                certified = True
                break

        if certified or target == 0.0:
            return x

    except Exception:
        pass

    # Rank-deficient, exceptionally ill-conditioned, or uncertified fallback.
    return sla.lstsq(
        A, b, lapack_driver="gelsy", check_finite=False
    )[0]

# EVOLVE-BLOCK-END
