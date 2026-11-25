# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla
from scipy.sparse import csr_matrix

def solve(A, b, eps, iter_budget):
    """Hybrid fast solver using optimally switched CountSketch preconditioning and direct normal equations."""
    try:
        m, n = A.shape
        
        # Abstraction to maximally exploit symmetry using BLAS-3 regardless of memory layout
        def compute_syrk(mat):
            if mat.flags.f_contiguous:
                return sla.blas.dsyrk(1.0, mat, beta=0.0, lower=1, trans=1)
            elif mat.flags.c_contiguous:
                return sla.blas.dsyrk(1.0, mat.T, beta=0.0, lower=1, trans=0)
            else:
                mat_f = np.asfortranarray(mat)
                return sla.blas.dsyrk(1.0, mat_f, beta=0.0, lower=1, trans=1)
                
        AT = A.T
        budget = int(iter_budget)

        # 1. Moderately overdetermined or slender block: direct normal equations win out
        if m <= 4 * n or n <= 100:
            G = compute_syrk(A)
            rhs = AT @ b
            
            potrf, potrs = sla.get_lapack_funcs(("potrf", "potrs"), (G, rhs))
            C, info = potrf(G, lower=1, clean=0, overwrite_a=1)
            
            # Robust self-healing ridge for numerical degeneracy
            if info != 0:
                G = compute_syrk(A)
                scale = float(np.max(np.abs(np.diag(G))))
                reg = max(scale * 1e-12, 1e-14)
                G.flat[::n + 1] += reg
                C, info = potrf(G, lower=1, clean=0, overwrite_a=1)
                if info != 0:
                    raise sla.LinAlgError("normal-equation Cholesky failed")
                    
            x, info = potrs(C, rhs, lower=1, overwrite_b=1)
            if budget <= 0:
                return x
                
            tau = max((2.0 * eps + eps * eps) / ((1.0 + eps) ** 2), 1e-15)
            one_pass_cutoff = np.sqrt(tau)
            
            # Fast bounded iterative refinement
            for k in range(min(3, budget)):
                r = A @ x
                r -= b
                r2 = float(np.dot(r, r))
                if r2 <= 1e-30:
                    break
                    
                grad = AT @ r
                dx, info = potrs(C, grad, lower=1, overwrite_b=0)
                removable = abs(float(np.dot(dx, grad)))
                
                # Applying optimal jump before evaluation skip test secures result quality
                x -= dx
                if k == 0 and removable <= one_pass_cutoff * r2:
                    break
                if removable <= tau * r2:
                    break
                    
            return x

        # 2. Highly overdetermined: sketch and precondition
        d = min(int(2.5 * n), m)
        
        rows = np.random.randint(0, d, size=m, dtype=np.int32)
        cols = np.arange(m, dtype=np.int32)
        signs = np.where(np.random.rand(m) < 0.5, 1.0, -1.0)
        S = csr_matrix((signs, (rows, cols)), shape=(d, m))
        
        SA = S @ A
        Sb = S @ b
        
        # Preconditioner formation
        G = compute_syrk(SA)
        potrf, potrs = sla.get_lapack_funcs(("potrf", "potrs"), (G, Sb))
        c_chol, info = potrf(G, lower=1, clean=0, overwrite_a=1)
        
        if info != 0:
            G = compute_syrk(SA)
            scale = float(np.max(np.abs(np.diag(G))))
            reg = max(scale * 1e-11, 1e-14)
            G.flat[::n+1] += reg
            c_chol, info = potrf(G, lower=1, clean=0, overwrite_a=1)
            if info != 0:
                raise sla.LinAlgError("preconditioner Cholesky failed")
                
        SAtSb = SA.T @ Sb
        x, info = potrs(c_chol, SAtSb, lower=1, overwrite_b=0)
        
        if budget <= 0:
            return x
            
        r = b - A @ x
        r2 = float(np.dot(r, r))
        if r2 <= 1e-30:
            return x
            
        r_ne = AT @ r
        z, info = potrs(c_chol, r_ne, lower=1, overwrite_b=0)
        p = z.copy()
        rz = float(np.dot(r_ne, z))
        
        tau = max((2.0 * eps + eps * eps) / ((1.0 + eps)**2), 1e-15)
        stop_thresh = 0.8 * tau
        
        # Fast inner PCG implementation
        for i in range(budget):
            if rz <= stop_thresh * r2:
                break
                
            Ap = A @ p
            AtAp = AT @ Ap
            p_AtAp = float(np.dot(p, AtAp))
            
            if p_AtAp <= 1e-30:
                break
                
            alpha = rz / p_AtAp
            x += alpha * p
            r -= alpha * Ap
            r2 = float(np.dot(r, r))
            
            if r2 <= 1e-30:
                break
                
            r_ne -= alpha * AtAp
            
            # Periodically rebuild strict residuals avoiding accumulation traps
            if (i + 1) % 15 == 0:
                r = b - A @ x
                r2 = float(np.dot(r, r))
                r_ne = AT @ r
                
            z, info = potrs(c_chol, r_ne, lower=1, overwrite_b=0)
            rz_new = float(np.dot(r_ne, z))
            
            if rz_new <= 1e-30:
                break
                
            beta = rz_new / rz
            p = z + beta * p
            rz = rz_new
            
        return x

    except Exception:
        # Failsafe path catching severe numerically degenerated configurations
        return sla.lstsq(A, b, check_finite=False)[0]
# EVOLVE-BLOCK-END
