# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpotrf, dpotrs, dposv


def solve(A, b, eps, iter_budget):
    """
    Row-subsampled Cholesky-preconditioned CG for dense least squares.

    For g = A.T @ (b - A@x), the excess squared residual is
        g.T @ inv(A.T@A) @ g.
    If G = As.T@As is formed from any subset of A's rows, then
        G <= A.T@A
    in the positive-semidefinite order, and consequently
        g.T @ inv(A.T@A) @ g <= g.T @ inv(G) @ g.
    This supplies a cheap, observable stopping certificate.
    """
    m, n = A.shape
    At = A.T

    requested = max(0, int(iter_budget))
    tolerance = float(eps)

    # Four rows per unknown generally gives a strong preconditioner while
    # requiring only 40% of the full Gram work when m/n is ten.
    sample_size = min(m, 4 * n)

    if tolerance > 0.0 and requested > 0 and sample_size < m:
        indices = np.random.choice(m, size=sample_size, replace=False)
        indices.sort()

        As = A[indices, :]
        bs = b[indices]

        G = dsyrk(1.0, As.T, trans=0, lower=0)
        sampled_rhs = As.T @ bs

        factor, factor_info = dpotrf(
            G, lower=0, clean=0, overwrite_a=True
        )

        if factor_info == 0:
            x, solve_info = dpotrs(
                factor, sampled_rhs, lower=0, overwrite_b=True
            )

            # Release the large sampled copy before repeatedly scanning A.
            del As, bs, G, sampled_rhs, indices

            if solve_info == 0 and np.all(np.isfinite(x)):
                residual = b - A @ x
                gradient = At @ residual

                z, z_info = dpotrs(
                    factor, gradient, lower=0, overwrite_b=False
                )
                rho = float(np.dot(gradient, z))
                residual_sq = float(np.dot(residual, residual))

                # Equivalent to 1 - 1/(1+eps)^2, evaluated without
                # cancellation for small eps.
                target_fraction = (
                    tolerance * (2.0 + tolerance)
                    / ((1.0 + tolerance) * (1.0 + tolerance))
                )
                certificate_limit = 0.90 * target_fraction

                if (
                    z_info == 0
                    and np.isfinite(rho)
                    and rho >= 0.0
                    and rho <= certificate_limit * residual_sq
                ):
                    return x

                if z_info == 0 and np.isfinite(rho) and rho > 0.0:
                    direction = z.copy()

                    # Bound the speculative work: an unusually poor sample
                    # is cheaper and safer to abandon for the direct fallback.
                    max_iterations = min(requested, 24)

                    for _ in range(max_iterations):
                        Adirection = A @ direction
                        Hdirection = At @ Adirection
                        denominator = float(np.dot(direction, Hdirection))

                        if (
                            not np.isfinite(denominator)
                            or denominator <= 0.0
                        ):
                            break

                        alpha = rho / denominator
                        x += alpha * direction
                        residual -= alpha * Adirection
                        gradient -= alpha * Hdirection

                        z_new, z_info = dpotrs(
                            factor, gradient, lower=0,
                            overwrite_b=False
                        )
                        if z_info != 0:
                            break

                        rho_new = float(np.dot(gradient, z_new))
                        if not np.isfinite(rho_new) or rho_new < 0.0:
                            break

                        residual_sq = float(np.dot(residual, residual))

                        if rho_new <= certificate_limit * residual_sq:
                            # Recompute both quantities from A to eliminate
                            # accumulated CG recurrence error before accepting.
                            true_residual = b - A @ x
                            true_gradient = At @ true_residual
                            true_z, true_info = dpotrs(
                                factor, true_gradient, lower=0,
                                overwrite_b=False
                            )

                            if true_info == 0:
                                true_certificate = float(
                                    np.dot(true_gradient, true_z)
                                )
                                true_residual_sq = float(
                                    np.dot(true_residual, true_residual)
                                )

                                if (
                                    np.isfinite(true_certificate)
                                    and true_certificate >= 0.0
                                    and true_certificate
                                    <= certificate_limit * true_residual_sq
                                ):
                                    return x

                                # Restart CG from the accurately recomputed
                                # gradient if the recurrence was optimistic.
                                if (
                                    np.isfinite(true_certificate)
                                    and true_certificate > 0.0
                                ):
                                    residual = true_residual
                                    gradient = true_gradient
                                    z_new = true_z
                                    rho_new = true_certificate
                                    direction = z_new.copy()
                                    rho = rho_new
                                    continue
                            break

                        if rho_new == 0.0:
                            return x

                        beta = rho_new / rho
                        direction *= beta
                        direction += z_new
                        rho = rho_new

    # Dependable fallback for singular samples, nearly consistent systems,
    # exhausted budgets, or unusually slow preconditioned convergence.
    full_gram = dsyrk(1.0, At, trans=0, lower=0)
    full_rhs = At @ b
    _, x, info = dposv(
        full_gram, full_rhs, lower=0,
        overwrite_a=True, overwrite_b=True
    )

    if info == 0:
        return x

    # Rank-revealing QR preserves the original unregularized objective.
    x, _, _, _ = sla.lstsq(
        A, b,
        cond=None,
        overwrite_a=False,
        overwrite_b=False,
        check_finite=False,
        lapack_driver="gelsy",
    )
    return x
# EVOLVE-BLOCK-END
