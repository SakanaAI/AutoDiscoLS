"""`autodiscols.benchmark`: what a synthetic task is, and how a bundle is stored.

These pin properties an edit could break silently, not the spectra themselves:

  1. The stored r* and the `scipy_gels` baseline are ONE solve, bit for bit.
  2. The r* certification refuses, as a function of eps, and a refused build writes nothing.
  3. The RHS invariants ||b|| = 1 and r* = resid hold in both `--x-star` modes.
  4. ||A||_2 = 1 across the ensemble registry, which makes ||b|| = 1 a matched scaling.
  5. A bundle stores exactly its documented metadata, reads back as built, and is bit-reproducible.

Kept to m=800, n=40 so the in-process tests run in well under a second.
"""
import numpy as np
import pytest

from conftest import build_bundle, run_module
from autodiscols.baselines import BASELINES, direct_lstsq
from autodiscols.benchmark import (ENSEMBLES, X_STAR_MODES, BenchmarkReader, MmapRef, build,
                                     make_instance, r_star)
from autodiscols.metrics import residual_quality

M, N, EPS = 800, 40, 1.0e-3


def _instance(cond=1e6, resid=1e-3, x_star="whitened", seed=7):
    return make_instance("smooth_decay", M, N, seed, cond=cond, resid=resid, x_star=x_star)


def _files(path):
    return {f.name: f.read_bytes() for f in sorted(path.iterdir())}


# ── 1. r* is the scipy_gels baseline, exactly ────────────────────────────────────────────────────
def test_r_star_is_bit_identical_to_the_scipy_gels_baseline():
    """The bundle's r* and the report's `scipy_gels` row are the same number, through the registry
    entry the report actually times."""
    A, b = _instance()
    rs = r_star(A, b, EPS)
    assert isinstance(rs, float)
    assert rs == float(BASELINES["scipy_gels"](A, b, EPS, 100, 1.0, None)["r_hat"])
    assert rs == float(direct_lstsq(A, b, driver="qr")["r_hat"])


def test_the_qr_reference_reaches_the_gate_at_exactly_r_star():
    A, b = _instance()
    q = residual_quality(direct_lstsq(A, b, driver="qr")["r_hat"], r_star(A, b, EPS), EPS)
    assert q["reached"] and q["r_hat"] == q["r_star"]


# ── 2. the certification ─────────────────────────────────────────────────────────────────────────
def test_certification_refuses_an_instance_it_cannot_resolve():
    with pytest.raises(ValueError, match="not resolved to eps"):
        r_star(*_instance(cond=1e14), EPS)


def test_certification_passes_where_the_ceiling_says_it_should():
    """cond_max ~ eps*1e15, so at eps=1e-3 cond=1e6 builds."""
    assert np.isfinite(r_star(*_instance(cond=1e6), EPS))


def test_a_tighter_eps_lowers_the_ceiling():
    """The check is a function of eps: fine at 1e-3, refused at 1e-8."""
    A, b = _instance(cond=1e9)
    assert np.isfinite(r_star(A, b, 1.0e-3))
    with pytest.raises(ValueError, match="not resolved to eps"):
        r_star(A, b, 1.0e-8)


def test_a_refused_build_writes_nothing(tmp_path):
    """A refused instance aborts the build: no bundle, no temp dir, and an existing bundle at the
    output path survives."""
    out = tmp_path / "bundle"
    with pytest.raises(SystemExit, match="instance 0 .*not resolved to eps"):
        build(str(out), M, N, 2, ["smooth_decay"], seed=11, eps=1.0e-8, cond=1e9)
    assert not out.exists() and not (tmp_path / "bundle.tmp").exists()

    build(str(out), 60, 4, 1, ["gaussian_iid"], seed=11, eps=EPS)
    before = _files(out)
    with pytest.raises(SystemExit):
        build(str(out), M, N, 2, ["smooth_decay"], seed=11, eps=1.0e-8, cond=1e9)
    assert _files(out) == before and not (tmp_path / "bundle.tmp").exists()


# ── 3. the RHS invariants, in both modes ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("x_star", X_STAR_MODES)
@pytest.mark.parametrize("resid", [1e-1, 1e-3, 1e-4])
def test_b_is_unit_norm_and_r_star_equals_resid(x_star, resid):
    A, b = _instance(resid=resid, x_star=x_star)
    assert np.linalg.norm(b) == pytest.approx(1.0, abs=1e-12)
    assert r_star(A, b, EPS) == pytest.approx(resid, rel=1e-6)


def test_an_unknown_x_star_mode_is_refused():
    with pytest.raises(ValueError, match="unknown x_star"):
        _instance(x_star="aligned")


# ── 4. ||A||_2 = 1 across the registry ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", sorted(ENSEMBLES))
def test_every_ensemble_has_unit_spectral_norm(name):
    """`clustered_spectrum`'s jitter can lift the top cluster a few percent, hence the tolerance."""
    A, _b = make_instance(name, M, N, 3)
    assert np.linalg.norm(A, 2) == pytest.approx(1.0, rel=0.15)


def test_cond_sets_the_realized_condition_number():
    s = np.linalg.svd(_instance(cond=1e6)[0], compute_uv=False)
    assert s[0] / s[-1] == pytest.approx(1e6, rel=1e-6)


def test_whitened_scales_x_star_with_cond_and_gaussian_does_not():
    def med_nx(**kw):
        return np.median([np.linalg.norm(direct_lstsq(*_instance(seed=s, **kw), driver="qr")["x"])
                          for s in range(5)])
    w4, w8 = med_nx(cond=1e4), med_nx(cond=1e8)
    g4, g8 = med_nx(cond=1e4, x_star="gaussian"), med_nx(cond=1e8, x_star="gaussian")
    assert w8 / w4 > 1e3, "whitened: ||x*|| must grow with cond"
    assert g8 / g4 < 10.0, "gaussian: ||x*|| must be ~flat in cond"


def test_instances_are_reproducible_from_their_seed():
    A1, b1 = _instance(seed=99)
    A2, b2 = _instance(seed=99)
    assert np.array_equal(A1, A2) and np.array_equal(b1, b2)
    assert not np.array_equal(A1, _instance(seed=100)[0])


# ── 5. storage ───────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("bundle") / "seeded"
    build(str(out), 120, 8, 3, ["smooth_decay", "gaussian_iid"], seed=4242, eps=EPS, cond=1e4)
    return out


def test_meta_holds_exactly_the_documented_keys(bundle):
    with np.load(bundle / "meta.npz") as z:
        assert set(z.files) == {"num", "seed", "seeds", "ensembles", "mn", "r", "eps", "digests"}
        assert z["mn"].tolist() == [[120, 8]] * 3
    assert sorted(_files(bundle)) == ["A_0.npy", "A_1.npy", "A_2.npy", "b_0.npy", "b_1.npy", "b_2.npy",
                                      "meta.npz"]
    assert not bundle.with_name("seeded.tmp").exists()


def test_a_bundle_reads_back_as_built(bundle):
    """Instance i is `make_instance` at seed + i, with its certified r*; the first ensemble takes the
    remainder."""
    rd = BenchmarkReader(str(bundle))
    assert (rd.num, rd.seed, rd.seeds, rd.eps) == (3, 4242, [4242, 4243, 4244], EPS)
    assert rd.ensembles == ["smooth_decay", "smooth_decay", "gaussian_iid"]
    for i, name in enumerate(rd.ensembles):
        A, b = make_instance(name, 120, 8, 4242 + i, cond=1e4)
        A_ref, b_ref = rd.matrix_ref(i)
        assert isinstance(A_ref, MmapRef) and np.array_equal(np.asarray(A_ref), A)
        assert np.array_equal(np.asarray(b_ref), b)
        assert rd.r_star[i] == r_star(A, b, EPS)


def test_a_bundle_is_bit_reproducible(bundle, tmp_path):
    again = tmp_path / "again"
    build(str(again), 120, 8, 3, ["smooth_decay", "gaussian_iid"], seed=4242, eps=EPS, cond=1e4)
    assert _files(again) == _files(bundle)


def test_a_bundle_path_must_be_a_directory(tmp_path):
    f = tmp_path / "not_a_bundle.npz"
    f.write_bytes(b"")
    with pytest.raises(NotADirectoryError):
        BenchmarkReader(str(f))


# ── the command line ─────────────────────────────────────────────────────────────────────────────
def test_the_cli_builds_a_smooth_decay_bundle_by_default(tmp_path):
    out = tmp_path / "cli_bundle"
    p = build_bundle(out, "--cond", "1e4", m=200, n=10, num=3, seed=500)
    assert p.returncode == 0, p.stderr
    rd = BenchmarkReader(str(out))
    assert rd.num == 3 and rd.seeds == [500, 501, 502]
    assert rd.ensembles == ["smooth_decay"] * 3
    for i in range(3):
        A, b = (np.asarray(x) for x in rd.matrix_ref(i))
        assert A.shape == (200, 10)
        assert rd.r_star[i] == float(direct_lstsq(A, b, driver="qr")["r_hat"])
    assert not (tmp_path / "cli_bundle.tmp").exists()


def test_the_cli_refuses_an_uncertifiable_bundle_and_writes_nothing(tmp_path):
    p = build_bundle(tmp_path / "x", "--cond", "1e9", "--eps", "1e-8", m=200, n=10, num=1)
    assert p.returncode != 0 and "not resolved to eps" in p.stderr
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.tmp").exists()


@pytest.mark.parametrize("bad", [["--m", "10", "--n", "20"], ["--resid", "1.5"], ["--num-matrices", "0"],
                                 ["--ensembles", "no_such_ensemble"]])
def test_the_cli_refuses_bad_arguments_before_building(tmp_path, bad):
    p = build_bundle(tmp_path / "x", *bad, m=200, n=10, num=1)
    assert p.returncode != 0
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("missing", ["--out", "--m", "--n", "--seed"])
def test_the_cli_requires_out_shape_and_seed(tmp_path, missing):
    args = {"--out": str(tmp_path / "x"), "--m": "200", "--n": "10", "--seed": "1"}
    del args[missing]
    p = run_module(
        ["autodiscols.benchmark", "--num-matrices", "1", *[t for kv in args.items() for t in kv]])
    assert p.returncode != 0 and missing.lstrip("-") in p.stderr
    assert not (tmp_path / "x").exists()
