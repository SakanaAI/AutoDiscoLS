"""`autodiscols.metrics`: the accuracy gate, the search's score, and runtime aggregation.

A sign slip or an off-by-one in any of them is invisible end to end: every run still completes and
every artifact is well-formed, and the only symptom is a search optimizing the wrong thing. So each is
asserted as arithmetic against the real function, never against a re-typed copy of its formula.
"""
import math
import statistics

import numpy as np
import pytest

from autodiscols import metrics as M


# ══ the accuracy gate ════════════════════════════════════════════════════════════════════════════
def test_the_gate_is_inclusive_at_one_plus_eps():
    eps = 1e-3
    assert M.residual_quality(1.0 + eps, 1.0, eps)["reached"]
    assert not M.residual_quality(1.0 + 1.01 * eps, 1.0, eps)["reached"]


def test_the_gate_returns_only_its_verdict_and_inputs():
    assert M.residual_quality(1.0001, 1.0, 1e-3) == {"reached": True, "r_hat": 1.0001, "r_star": 1.0}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_a_degenerate_residual_fails(bad):
    q = M.residual_quality(bad, 1.0, 1e-3)
    assert q["reached"] is False and q["r_hat"] == math.inf


def test_r_star_is_floored_so_a_consistent_system_is_still_gradeable():
    """With r* ~ 0 the ratio is taken against R_FLOOR rather than dividing by zero."""
    assert M.residual_quality(0.5 * M.R_FLOOR, 0.0, 1e-3)["reached"]
    assert not M.residual_quality(2.0 * M.R_FLOOR, 0.0, 1e-3)["reached"]


def _row(inst, r_hat, r_star=1.0):
    return {"inst": inst, "r_hat": r_hat, "r_star": r_star}


def test_accuracy_medians_repeats_then_means_matrices():
    rows = [_row(0, 1.001), _row(0, 1.001), _row(0, 1.5),        # matrix 0: a straggler, median 1.001
            _row(1, 1.003), _row(1, 1.003), _row(1, 1.003)]
    assert M.accuracy(rows) == pytest.approx(1.002)


def test_accuracy_skips_rows_without_a_finite_residual():
    """Co-timed anchor rows carry no residual and unusable runs carry an infinite one; neither enters
    the mean, and with nothing left there is no accuracy to report."""
    rows = [_row(0, 1.0), {"inst": 0, "r_hat": None, "r_star": None},
            _row(1, float("inf")), _row(2, 1.004)]
    assert M.accuracy(rows) == pytest.approx(1.002)
    assert M.accuracy([{"inst": 0, "r_hat": None, "r_star": None}, _row(1, float("inf"))]) is None
    assert M.accuracy([]) is None


# ══ the search's score ═══════════════════════════════════════════════════════════════════════════
K = 10
# The sweep stays INSIDE the tail rule: a run slower than TAIL_MULT x its anchor does not count as
# reaching, so ratios beyond that would silently change which level a candidate is on.
BITS = 3.0                                          # sweep +/- this many doublings of speedup
RATIOS = [2.0 ** (-p) for p in [-BITS + i * (2 * BITS / 40) for i in range(41)]]   # slow -> fast
assert 2.0 ** BITS < M.TAIL_MULT


def _runs(ratio, n=3, reached=True, t_anchor=1.0):
    """`n` identical runs of one instance at a given t/t_anchor."""
    return [{"reached": reached, "t": ratio * t_anchor, "t_anchor": t_anchor} for _ in range(n)]


def _candidate(n_solved, ratio, n_instances=K, repeats=3):
    """`n_solved` instances solved at `ratio`; the rest miss the gate."""
    return ([_runs(ratio, repeats) for _ in range(n_solved)]
            + [_runs(ratio, repeats, reached=False) for _ in range(n_instances - n_solved)])


def _score(per_instance, repeats=3):
    return M.score(per_instance, repeats)["score"]


def test_solved_scores_are_f_and_never_below_tau():
    for ratio in RATIOS:
        rec = M.score(_candidate(K, ratio), 3)
        assert rec["n_solved"] == rec["n_instances"] == K and rec["n_tail"] == 0
        assert rec["score"] >= M.TAU
        assert rec["score"] == pytest.approx(max(-math.log2(ratio), M.TAU))
        assert rec["speedup"] == pytest.approx(1.0 / ratio)


def test_the_record_holds_exactly_the_documented_fields():
    assert set(M.score(_candidate(K, 1.0), 3)) == {"score", "n_solved", "n_instances", "n_tail", "speedup"}


def test_unsolved_scores_stay_inside_the_band():
    for j in range(1, K + 1):                        # j = instances NOT solved
        for ratio in RATIOS:
            v = _score(_candidate(K - j, ratio))
            assert M.TAU - K <= v < M.TAU, f"level {j} escaped the band at ratio {ratio}: {v}"


def test_count_dominates_speed():
    """Every score at level j is strictly below every score at level j-1: solving one more instance
    beats any speed gain."""
    per_level = {j: [_score(_candidate(K - j, r)) for r in RATIOS] for j in range(1, K)}
    for a, b in zip(range(1, K), range(2, K)):       # a is BETTER (fewer unsolved) than b
        assert min(per_level[a]) > max(per_level[b]), f"levels {a}/{b} overlap"


def test_speed_orders_strictly_within_a_level():
    for j in range(1, K):
        vals = [_score(_candidate(K - j, r)) for r in RATIOS]
        assert all(x < y for x, y in zip(vals, vals[1:])), f"level {j} is not monotone in speed"


def test_nothing_solved_sits_exactly_on_the_floor():
    """With nothing solved, f is undefined on the empty set, so the sigmoid term is 0 rather than
    sigmoid(0) = 0.5."""
    rec = M.score(_candidate(0, 1.0), 3)
    assert rec["score"] == pytest.approx(M.TAU - K) == pytest.approx(-15.0)      # TAU=-5, K=10
    assert rec["speedup"] is None and rec["n_solved"] == 0


def test_no_instances_is_refused_rather_than_scored():
    with pytest.raises(ValueError, match="at least one instance"):
        M.score([], 2)


def test_an_instance_short_of_its_repeats_is_unsolved_not_vacuously_solved():
    """`all([])` is True, so an instance whose runs never arrived would otherwise be solved by a
    program that never ran."""
    cand = _candidate(K, 1.0)
    cand[3] = []
    assert M.score(cand, 3)["n_solved"] == K - 1
    cand[3] = _runs(1.0, n=2)                        # short of `repeats`
    assert M.score(cand, 3)["n_solved"] == K - 1


def test_a_crashed_run_is_a_hole_not_a_success():
    """`None` marks a missing run; its instance falls short of `repeats` and is unsolved."""
    cand = _candidate(K, 1.0)
    cand[0] = [None] + _runs(1.0, n=2)
    assert M.score(cand, 3)["n_solved"] == K - 1


def test_a_runaway_unsolves_its_instance_rather_than_clamping_the_program():
    """A run over TAIL_MULT x its anchor does not count as reached, however good the median is."""
    cand = _candidate(K, 0.5)                        # everything twice as fast as the anchor
    cand[0] = [{"reached": True, "t": 10.1, "t_anchor": 1.0}] + _runs(0.5, n=2)
    rec = M.score(cand, 3)
    assert rec["n_tail"] == 1 and rec["n_solved"] == K - 1
    assert M.TAU - 1 < rec["score"] < M.TAU, "a runaway must land on the ladder, not on the floor"


def test_a_run_that_missed_the_gate_is_not_a_tail():
    cand = _candidate(K, 1.0)
    cand[0] = [{"reached": False, "t": 50.0, "t_anchor": 1.0}] + _runs(1.0, n=2)
    rec = M.score(cand, 3)
    assert rec["n_tail"] == 0 and rec["n_solved"] == K - 1


def _reference_f(per_instance):
    """An independent transcription of f: median the ratio over repeats, geometric mean over
    instances, score = -log2 of that."""
    meds = [statistics.median([r["t"] / max(r["t_anchor"], 1e-12) for r in runs])
            for runs in per_instance]
    geo = math.exp(statistics.fmean([math.log(v) for v in meds]))
    return -math.log2(geo)


def test_f_is_the_median_over_repeats_then_the_geometric_mean_over_instances():
    per_instance = [_runs(r, n=3, t_anchor=1.0 + 0.1 * i)
                    for i, r in enumerate([0.25, 0.4, 0.5, 0.8, 1.0, 1.3, 1.7, 2.0, 2.5, 3.0])]
    for runs in per_instance:                        # jitter the repeats so the median does real work
        runs[0]["t"] *= 1.30
        runs[2]["t"] *= 0.80
    rec = M.score(per_instance, 3)
    assert rec["n_solved"] == K
    assert rec["score"] == pytest.approx(_reference_f(per_instance), rel=1e-12)     # well above TAU
    assert rec["speedup"] == pytest.approx(2.0 ** rec["score"])


def test_the_floor_keeps_a_solved_program_above_every_partial_one(monkeypatch):
    """`max(f, TAU)` holds the invariant for ANY tail rule. Shown with the tail rule disabled, the only
    way a solved program can reach f < TAU."""
    monkeypatch.setattr(M, "TAIL_MULT", math.inf)
    slow = M.score(_candidate(K, 2.0 ** 8), 3)       # 256x the anchor -> f = -8
    assert slow["n_solved"] == K and slow["speedup"] == pytest.approx(2.0 ** -8)
    assert slow["score"] == pytest.approx(M.TAU)
    best_partial = max(_score(_candidate(K - 1, r)) for r in RATIOS)
    assert slow["score"] > best_partial


def test_at_the_default_constants_the_floor_is_unreachable():
    """Every run of a solved program is within TAIL_MULT of its anchor, so f >= -log2(TAIL_MULT), which
    is above TAU."""
    assert -math.log2(M.TAIL_MULT) > M.TAU
    rec = M.score([_runs(M.TAIL_MULT - 1e-9, n=3)] * K, 3)
    assert rec["n_solved"] == K and rec["score"] > M.TAU


# ══ runtime aggregation ══════════════════════════════════════════════════════════════════════════
def _cells(per_matrix_times, method="p", repeats=3, straggler=None):
    """One cell per (method, inst, rep), times in seconds. `straggler` inflates ONE repeat of every
    matrix."""
    out = []
    for inst, t in enumerate(per_matrix_times):
        for rep in range(repeats):
            v = straggler if (straggler and rep == repeats - 1) else t
            out.append({"method": method, "inst": inst, "rep": rep, "t_total": float(v),
                        "reached": True})
    return out


def test_mean_sees_the_hard_matrix_and_the_median_does_not():
    """Nine easy matrices and one hard one: the ensemble mean reports the ensemble, in ms."""
    cells = _cells([1.0] * 9 + [5.0])
    assert float(np.median(list(M.per_matrix(cells, "p").values()))) == pytest.approx(1.0)
    assert M.ensemble_mean(cells, "p")[0] == pytest.approx(1400.0)


def test_noise_is_medianed_away_before_the_matrix_mean():
    """A straggling REPEAT must not reach the ensemble mean."""
    cells = _cells([1.0] * 10, straggler=50.0)
    assert M.ensemble_mean(cells, "p")[0] == pytest.approx(1000.0)


def test_per_matrix_is_the_building_block():
    pm = M.per_matrix(_cells([1.0, 2.0, 3.0]), "p")
    assert pm == {0: pytest.approx(1.0), 1: pytest.approx(2.0), 2: pytest.approx(3.0)}


def test_other_methods_are_kept_apart():
    cells = _cells([1.0, 2.0], method="a") + _cells([7.0, 7.0], method="b")
    assert M.ensemble_mean(cells, "a")[0] == pytest.approx(1500.0)
    assert M.per_matrix(cells, "b") == {0: 7.0, 1: 7.0}
    assert all(math.isnan(v) for v in M.ensemble_mean(cells, "absent"))


def test_the_standard_error_is_the_spread_of_the_per_matrix_values():
    """sd/sqrt(n) over the per-matrix medians, in milliseconds."""
    mean, se = M.ensemble_mean(_cells([1.0, 2.0, 3.0, 4.0]), "p")
    assert mean == pytest.approx(2500.0)
    assert se == pytest.approx(np.std([1000, 2000, 3000, 4000], ddof=1) / 2.0)


def test_one_matrix_has_a_mean_but_no_standard_error():
    """One matrix has no spread to estimate; 0 would read as a perfectly precise level."""
    mean, se = M.ensemble_mean(_cells([1.0]), "p")
    assert mean == pytest.approx(1000.0) and math.isnan(se)


def test_the_paired_ratio_is_the_mean_of_per_matrix_scores():
    """The geometric mean of the ratio IS the arithmetic mean of the per-matrix -log2 scores."""
    cells = _cells([1.0, 2.0, 4.0, 8.0], method="a") + _cells([1.0] * 4, method="b")
    g = M.paired_ratio(cells, "a", "b", n_boot=200)
    assert set(g) == {"ratio", "ci", "se_pct"}
    assert -math.log2(g["ratio"]) == pytest.approx(float(np.mean([-np.log2(x) for x in (1, 2, 4, 8)])))
    assert g["ci"][0] <= g["ratio"] <= g["ci"][1]
    assert g["se_pct"] == pytest.approx(100.0 * np.std(np.log([1, 2, 4, 8]), ddof=1) / 2.0)


def test_the_paired_ratio_is_symmetric():
    """2x faster and 2x slower are equal and opposite."""
    cells = _cells([1.0, 1.5, 3.0], method="a") + _cells([2.0, 2.0, 1.0], method="b")
    ab = M.paired_ratio(cells, "a", "b", n_boot=200)["ratio"]
    assert ab * M.paired_ratio(cells, "b", "a", n_boot=200)["ratio"] == pytest.approx(1.0)


def test_pairing_cancels_a_factor_shared_on_a_matrix():
    """Whatever slows one matrix's cell down hits both programs timed in it; the per-matrix ratio is
    blind to that, however different the factor is between matrices."""
    clean, contended = [], []
    for inst in range(6):
        f = 1.0 + 2.0 * inst                         # each matrix's cell ran under a different load
        for rep in range(3):
            for m, base in (("a", 2.0), ("b", 1.0)):
                clean.append({"method": m, "inst": inst, "rep": rep, "t_total": base})
                contended.append({"method": m, "inst": inst, "rep": rep, "t_total": base * f})
    g = M.paired_ratio(contended, "a", "b", n_boot=200)
    assert g["ratio"] == pytest.approx(M.paired_ratio(clean, "a", "b", n_boot=200)["ratio"])
    assert g["ratio"] == pytest.approx(2.0) and g["se_pct"] == pytest.approx(0.0, abs=1e-9)
    assert g["ci"] == pytest.approx([2.0, 2.0])


def test_the_paired_ratio_pairs_only_shared_matrices_and_skips_nonpositive_times():
    cells = _cells([1.0, 2.0, 0.0, 5.0], method="a") + _cells([1.0, 1.0, 1.0], method="b")
    g = M.paired_ratio(cells, "a", "b", n_boot=50)   # inst 2 has a zero time, inst 3 is unpaired
    assert g["ratio"] == pytest.approx(math.sqrt(2.0))
    empty = M.paired_ratio(_cells([1.0], method="a"), "a", "b", n_boot=50)
    assert math.isnan(empty["ratio"]) and all(math.isnan(x) for x in empty["ci"])
    one = M.paired_ratio(_cells([2.0], method="a") + _cells([1.0], method="b"), "a", "b", n_boot=50)
    assert one["ratio"] == pytest.approx(2.0) and math.isnan(one["se_pct"])
