"""How measurements become numbers (see docs/timing.md for the reasoning).

- The gate: a run reaches the target when ||A x - b|| <= (1 + eps) * r*.
- The search's score: the paired log2-speedup over the co-timed anchor when every instance is solved,
  else a ladder below TAU with one level per unsolved instance.
- Aggregation: median over repeats (noise), then mean over matrices (real difficulty); ratios per
  matrix, combined with the geometric mean.
"""
import math
import statistics
from collections import defaultdict

import numpy as np

R_FLOOR = 1e-10     # guard for r* ~ 0 in the residual ratio
TAU = -5.0          # log2 units: the solved / not-yet-solved line
TAIL_MULT = 10.0    # a run slower than this x its own co-timed anchor does not count as reached


# ── the accuracy gate ────────────────────────────────────────────────────────────────────────────

def residual_quality(r_hat, r_star, eps):
    """Grade one solution: {reached, r_hat, r_star}, where `r_hat` = ||A x - b|| (inf if unusable)."""
    r_hat = float(r_hat) if r_hat is not None and math.isfinite(float(r_hat)) else math.inf
    return {"reached": r_hat / max(float(r_star), R_FLOOR) <= 1.0 + float(eps),
            "r_hat": r_hat, "r_star": float(r_star)}


def accuracy(cells):
    """Mean over matrices of the median ||Ax-b|| / r* over repeats, or None if no cell has a finite one.
    Cells without a residual (the co-timed `anchor@` rows) are skipped."""
    by_inst = defaultdict(list)
    for c in cells:
        if c.get("r_hat") is not None and c.get("r_star") is not None and math.isfinite(c["r_hat"]):
            by_inst[c["inst"]].append(c["r_hat"] / max(c["r_star"], R_FLOOR))
    return statistics.fmean(statistics.median(v) for v in by_inst.values()) if by_inst else None


# ── the search's score ───────────────────────────────────────────────────────────────────────────

def score(per_instance, repeats):
    """Score one candidate. `per_instance` holds one list of run records per instance (`reached`, `t`,
    `t_anchor`; None for a missing run); an instance is solved iff all `repeats` runs reached.
    Returns {score, n_solved, n_instances, n_tail, speedup} (speedup over the anchor on solved instances)."""
    if not per_instance:
        raise ValueError("score() needs at least one instance")
    logs, n_solved, n_tail = [], 0, 0
    for runs in per_instance:
        runs = [r for r in runs if r is not None]
        tailed = [r["reached"] and r["t"] > TAIL_MULT * max(r["t_anchor"], 1e-12) for r in runs]
        n_tail += sum(tailed)
        if len(runs) >= repeats and all(r["reached"] for r in runs) and not any(tailed):
            n_solved += 1
            logs.append(-math.log2(statistics.median(r["t"] / max(r["t_anchor"], 1e-12) for r in runs)))
    k = len(per_instance)
    f = statistics.fmean(logs) if logs else None
    if n_solved == k:
        out = max(f, TAU)
    else:
        # sigmoid(f) lies strictly inside (0, 1), so a level never reaches the one above it.
        out = TAU - (k - n_solved) + (0.0 if f is None else 1.0 / (1.0 + math.exp(-f)))
    return {"score": out, "n_solved": n_solved, "n_instances": k, "n_tail": n_tail,
            "speedup": None if f is None else 2.0 ** f}


# ── runtime aggregation ──────────────────────────────────────────────────────────────────────────

def per_matrix(cells, method):
    """{matrix: median t_total over repeats} for one method."""
    g = defaultdict(list)
    for c in cells:
        if c["method"] == method:
            g[c["inst"]].append(c["t_total"])
    return {inst: float(np.median(v)) for inst, v in g.items()}


def ensemble_mean(cells, method):
    """Mean over matrices of the per-matrix median, in ms, with its standard error over matrices.
    Returns (mean_ms, se_ms); se is NaN with fewer than two matrices."""
    v = np.array([t for t in per_matrix(cells, method).values() if np.isfinite(t)]) * 1e3
    if v.size == 0:
        return math.nan, math.nan
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else math.nan


def paired_ratio(cells, a, b, n_boot=2000):
    """Geometric mean over matrices of the per-matrix ratio a/b, with a bootstrap 95% CI and the
    standard error of the log ratio in percent. Returns {ratio, ci, se_pct}."""
    ta, tb = per_matrix(cells, a), per_matrix(cells, b)
    logs = np.array([np.log(ta[i] / tb[i]) for i in sorted(set(ta) & set(tb)) if ta[i] > 0 and tb[i] > 0])
    if logs.size == 0:
        return {"ratio": math.nan, "ci": [math.nan, math.nan], "se_pct": math.nan}
    boot = np.exp(np.random.default_rng(0).choice(logs, size=(n_boot, logs.size)).mean(axis=1))
    se = 100.0 * logs.std(ddof=1) / np.sqrt(logs.size) if logs.size > 1 else math.nan
    return {"ratio": float(np.exp(logs.mean())), "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "se_pct": float(se)}
