# EVOLVE-BLOCK-START
import numpy as np
from scipy import linalg as sla

def solve(A, b, eps, iter_budget):
    """
    Structurally streamlined mixed-precision solver.
    Uses a unified pipeline:
    1. Setup mixed precision.
    2. Factorize Gram matrix.
    3. Refine in float32.
    4. Promote and refine in float64 if needed.
    """
    m, n = A.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    target = 0.9 * max(1.0 - 1.0 / ((1.0 + eps) * (1.0 + eps)), 1e-12)

    # 1. Setup mixed precision
    A32 = A.astype(np.float32, copy=False)
    b32 = b.astype(np.float32, copy=False)
    At32 = A32.T

    # 2. Initial solve
    try:
        G32 = At32 @ A32
        rhs32 = At32 @ b32
        c32, lower = sla.cho_factor(G32, lower=False, overwrite_a=True, check_finite=False)
        x = sla.cho_solve((c32, lower), rhs32, overwrite_b=True, check_finite=False)
        factor = (c32, lower)
        precision = np.float32
    except Exception:
        # Fallback to float64 direct
        try:
            At = A.T
            G64 = At @ A
            rhs64 = At @ b
            c64, lower = sla.cho_factor(G64, lower=False, overwrite_a=True, check_finite=False)
            x = sla.cho_solve((c64, lower), rhs64, overwrite_b=True, check_finite=False)
            factor = (c64, lower)
            precision = np.float64
        except Exception:
            return sla.lstsq(A, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=False, lapack_driver="gelsy")[0]

    # 3. Refine in float32
    if precision == np.float32:
        fast_steps = min(max(int(iter_budget), 0), 3)
        prev_rr32 = float("inf")
        best_x32 = x.copy()
        
        for _ in range(fast_steps + 1):
            r32 = b32 - A32 @ x
            rr = float(np.dot(r32, r32))
            
            if rr <= 1e-20:
                return x.astype(np.float64)
            if rr >= prev_rr32:
                x = best_x32
                break
                
            best_x32 = x.copy()
            prev_rr32 = rr
                
            g32 = At32 @ r32
            delta = sla.cho_solve(factor, g32, check_finite=False)
            
            removable = float(np.dot(g32, delta))
            if not np.isfinite(removable):
                x = best_x32
                break
            removable = max(0.0, removable)
            
            x += delta
            
            if removable <= target * rr:
                return x.astype(np.float64)
                
        # Promote to float64
        x = x.astype(np.float64)
        factor = (c32.astype(np.float64), lower)

    # 4. Refine in float64
    At = A.T
    max_refine = min(max(int(iter_budget), 0), 8)
    prev_rr = float("inf")
    best_x = x.copy()
    
    for _ in range(max_refine + 1):
        r = b - A @ x
        rr = float(np.dot(r, r))
        
        if rr <= 1e-20:
            return x
        if rr >= prev_rr:
            return best_x
            
        best_x = x.copy()
        prev_rr = rr
        
        g = At @ r
        delta = sla.cho_solve(factor, g, check_finite=False)
        
        removable = float(np.dot(g, delta))
        if not np.isfinite(removable):
            return best_x
        removable = max(0.0, removable)
        
        x += delta
        
        if removable <= target * rr:
            return x
            
    return x
# EVOLVE-BLOCK-END
