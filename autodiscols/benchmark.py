"""Least-squares benchmarks: synthetic instances or the user's own matrices, stored as bundles.

Each synthetic instance is min_x ||A x - b|| with A (m x n, m > n) drawn from a matrix ensemble;
instance i uses rng seed `seed + i`. Every ensemble has ||A||_2 = 1, and b has ||b|| = 1 with an optimal
residual of exactly `--resid`. `--x-star whitened` makes ||x*|| grow like cond(A), so conditioning matters to the
solver; `--x-star gaussian` draws x* ~ N(0, I).

r* is the residual of a stable Householder QR, the same solve as the `scipy_gels` baseline. An
independent SVD solve cross-checks it, and an instance whose two values disagree by more than eps/10 is
refused, since its residual ratio would grade rounding error. That caps cond(A) at roughly eps * 1e15.

A bundle is a directory of A_i.npy / b_i.npy (memory-mappable, so worker processes share one copy) and
meta.npz: num, ensembles (each instance's label), mn, r, eps (the accuracy r* was certified at) and
digests (a hash of each A, so two bundles can be checked for shared matrices). A synthetic bundle adds
seed and seeds; an imported one adds source and source_key.

    python -m autodiscols.benchmark --out benchmarks/x --m 4000 --n 500 --num-matrices 10 \\
        --ensembles smooth_decay --cond 1e6 --eps 1e-3 --seed 1000

The user's own matrices (`import_matrices`) are .npy files holding A, .npz files holding `A` and
optionally `b` (or a scipy.sparse matrix), or Matrix Market .mtx files; sparse matrices are densified.
A matrix given without b gets one with a known optimal residual, IMPORT_RESID * ||b||.
"""
import argparse
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np

from .baselines import direct_lstsq
from .metrics import R_FLOOR

X_STAR_MODES = ("whitened", "gaussian")
MATRIX_SUFFIXES = (".npy", ".npz", ".mtx")
IMPORT_RESID = 1e-3         # the optimal residual of a b generated for an imported matrix, with ||b|| = 1


# ── ensembles: (rng, m, n, cond, resid, x_star) -> (A, b) ─────────────────────────────────────────

def _make_b(rng, A, resid, x_star, U=None):
    """b = sqrt(1 - resid^2) c + resid u, with c a unit vector in col(A) and u a unit vector orthogonal
    to it, so ||b|| = 1 and r* = resid. `U` is an orthonormal basis of col(A), computed if not given."""
    m, n = A.shape
    if U is None:
        U = np.linalg.svd(A, full_matrices=False)[0]
    if x_star == "gaussian":
        y = A @ rng.standard_normal(n)
        c = y / np.linalg.norm(y)
    elif x_star == "whitened":
        g = rng.standard_normal(n)
        c = U @ (g / np.linalg.norm(g))
    else:
        raise ValueError(f"unknown x_star {x_star!r}; choose from {X_STAR_MODES}")
    h = rng.standard_normal(m)
    u = h - U @ (U.T @ h)
    return np.sqrt(1.0 - resid * resid) * c + resid * (u / np.linalg.norm(u))


def _from_spectrum(rng, m, n, s, resid, x_star, U=None):
    """A = U diag(s) V^T with Haar-random U (unless given) and V."""
    if U is None:
        U = np.linalg.qr(rng.standard_normal((m, n)))[0]
    V = np.linalg.qr(rng.standard_normal((n, n)))[0]
    A = (U * s) @ V.T
    return A, _make_b(rng, A, resid, x_star, U=U)


def gaussian_iid(rng, m, n, cond=None, resid=1e-3, x_star="whitened"):
    """IID Gaussian entries scaled to ||A||_2 = 1; well conditioned, `cond` is ignored."""
    A = rng.standard_normal((m, n))
    A /= np.linalg.norm(A, 2)
    return A, _make_b(rng, A, resid, x_star)


def smooth_decay(rng, m, n, cond=1e6, resid=1e-3, x_star="whitened"):
    """Singular values decaying geometrically from 1 to 1/cond."""
    return _from_spectrum(rng, m, n, np.logspace(0.0, -np.log10(cond), n), resid, x_star)


def fast_spectral_decay(rng, m, n, cond=1e6, resid=1e-3, x_star="whitened"):
    """Singular values exp(-k/2), floored at 1/cond: many tiny directions, hard for a sketch."""
    return _from_spectrum(rng, m, n, np.maximum(np.exp(-0.5 * np.arange(n)), 1.0 / cond), resid, x_star)


def power_law_decay(rng, m, n, cond=1e6, resid=1e-3, x_star="whitened"):
    """Singular values (k+1)^-p with p set so cond(A) = cond: a heavier tail than smooth_decay."""
    p = np.log10(cond) / np.log10(n)
    return _from_spectrum(rng, m, n, (1.0 + np.arange(n, dtype=float)) ** (-p), resid, x_star)


def clustered_spectrum(rng, m, n, cond=1e4, resid=1e-3, x_star="whitened"):
    """Singular values in 3 tight clusters log-spaced from 1 to 1/cond; a good preconditioner makes a
    Krylov method converge in about 3 iterations."""
    centers = np.logspace(0.0, -np.log10(cond), 3)
    s = centers[rng.integers(0, 3, size=n)] * (1.0 + 0.05 * rng.standard_normal(n))
    return _from_spectrum(rng, m, n, np.abs(s), resid, x_star)


def near_rank_deficient(rng, m, n, cond=1e8, resid=1e-3, x_star="whitened"):
    """A singular-value cliff: half the spectrum spans 1 .. 0.1, the rest sits at 1/cond."""
    k = max(1, int(round(0.5 * n)))
    s = np.full(n, 1.0 / cond)
    s[:k] = np.logspace(0.0, -1.0, k)
    return _from_spectrum(rng, m, n, s, resid, x_star)


def coherence_controlled(rng, m, n, cond=1e6, resid=1e-3, x_star="whitened"):
    """Geometric spectrum with a coherent left factor (Ipsen & Wentworth): U orthonormalizes
    0.5 * Haar + 0.5 * [I_n; 0], concentrating leverage on the first n rows."""
    s = np.logspace(0.0, -np.log10(cond), n)
    Q = np.linalg.qr(rng.standard_normal((m, n)))[0]
    E = np.zeros((m, n))
    E[np.arange(n), np.arange(n)] = 1.0
    return _from_spectrum(rng, m, n, s, resid, x_star, U=np.linalg.qr(0.5 * Q + 0.5 * E)[0])


ENSEMBLES = {f.__name__: f for f in (gaussian_iid, smooth_decay, fast_spectral_decay, power_law_decay,
                                     clustered_spectrum, near_rank_deficient, coherence_controlled)}


def make_instance(name, m, n, seed, cond=None, resid=1e-3, x_star="whitened"):
    """One instance of ensemble `name` (each ensemble's own default cond if `cond` is None)."""
    kw = {} if cond is None else {"cond": cond}
    A, b = ENSEMBLES[name](np.random.default_rng(seed), m, n, resid=resid, x_star=x_star, **kw)
    return np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def r_star(A, b, eps):
    """The QR residual, refused unless an SVD solve agrees with it to eps/10."""
    r_qr = direct_lstsq(A, b, driver="qr")["r_hat"]
    r_svd = direct_lstsq(A, b, driver="gelsd")["r_hat"]
    gap = abs(r_qr / max(r_svd, R_FLOOR) - 1.0)
    if gap > eps / 10.0:
        raise ValueError(f"r* is not resolved to eps={eps:g}: QR and SVD disagree by {gap:.1e}")
    return r_qr


def matrix_digest(A):
    """A short hash of A's shape and values: equal matrices, equal digests."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    h = hashlib.sha256(repr(A.shape).encode())
    h.update(memoryview(A).cast("B"))
    return h.hexdigest()[:16]


# ── the user's own matrices ──────────────────────────────────────────────────────────────────────

def matrix_files(src):
    """The matrix files `src` names: the file itself, or a directory's supported files in name order.
    [] if there are none, or if `src` is a built bundle."""
    src = Path(src)
    if src.is_file():
        return [src] if src.suffix in MATRIX_SUFFIXES else []
    if src.is_dir() and not (src / "meta.npz").exists():
        return sorted(p for p in src.iterdir() if p.is_file() and p.suffix in MATRIX_SUFFIXES)
    return []


def load_matrix(path):
    """(A, b or None) from one file, checked: A real, finite and tall (m > n); b of length m."""
    path = Path(path)
    b = None
    if path.suffix == ".mtx":
        import scipy.io
        try:
            A = scipy.io.mmread(str(path), spmatrix=False)
        except TypeError:                               # scipy < 1.15 has no `spmatrix` argument
            A = scipy.io.mmread(str(path))
    elif path.suffix == ".npy":
        A = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            if "A" in keys:
                A, b = z["A"], (z["b"] if "b" in keys else None)
        if "A" not in keys:
            if "format" not in keys:
                raise ValueError("an .npz file must hold an array `A` (and optionally `b`)")
            import scipy.sparse as sp
            A = sp.load_npz(path)
    A = np.asarray(A.toarray() if hasattr(A, "toarray") else A)
    if np.iscomplexobj(A) or A.ndim != 2 or A.shape[0] <= A.shape[1]:
        raise ValueError(f"A must be a real m x n matrix with m > n, got {A.dtype} {A.shape}")
    A = np.ascontiguousarray(A, dtype=np.float64)
    if not np.all(np.isfinite(A)):
        raise ValueError("A has non-finite entries")
    if b is not None:
        b = np.asarray(b)
        if np.iscomplexobj(b) or b.size != A.shape[0]:
            raise ValueError(f"b must be a real vector of length {A.shape[0]}, got {b.dtype} {b.shape}")
        b = np.ascontiguousarray(b, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(b)):
            raise ValueError("b has non-finite entries")
    return A, b


def files_key(files):
    """Identifies a set of matrix files by path, size and modification time, so an import is redone
    when any of them changes."""
    h = hashlib.sha256()
    for f in files:
        st = Path(f).stat()
        h.update(f"{Path(f).resolve()}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def import_matrices(src, out, eps):
    """Write the matrices in `src` (a file or a directory) as a bundle at `out`, certifying each r* at
    `eps`. A matrix without b gets one generated from a seed derived from A, so imports are reproducible."""
    files = matrix_files(src)
    if not files:
        raise SystemExit(f"FATAL: no matrix files ({', '.join(MATRIX_SUFFIXES)}) in {src}.")

    def instances():
        for f in files:
            try:
                A, b = load_matrix(f)
            except (ValueError, OSError) as exc:
                raise SystemExit(f"FATAL: cannot import {f}: {exc}")
            if b is None:
                b = _make_b(np.random.default_rng(int(matrix_digest(A), 16)), A, IMPORT_RESID, "whitened")
            yield f.name, A, b

    print(f"  importing {len(files)} matrices from {src} (computing r*) ...", flush=True)
    _write_bundle(out, instances(), eps, hint="The matrix may be too ill-conditioned to grade at this "
                  "eps, or b lies (almost) in the range of A. Loosen `evaluation.eps` or drop the matrix.",
                  source=str(Path(src).resolve()), source_key=files_key(files))


# ── bundles ──────────────────────────────────────────────────────────────────────────────────────

class MmapRef:
    """A picklable handle to one .npy file, memory-mapped read-only when numpy first uses it. It pickles
    to its path, so it travels cheaply to a worker process."""

    def __init__(self, path):
        self.path = str(path)

    def __array__(self, dtype=None, copy=None):
        a = np.load(self.path, mmap_mode="r")
        a = a if dtype is None else a.astype(dtype, copy=False)
        return np.array(a) if copy else a


class BenchmarkReader:
    """A bundle's metadata, with matrices returned as `MmapRef` handles (no array data is read here)."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        meta = np.load(os.path.join(self.path, "meta.npz"))
        has = set(meta.files)
        self.num = int(meta["num"])
        self.ensembles = [str(s) for s in meta["ensembles"]]          # instance labels
        self.r_star = [float(x) for x in meta["r"]]
        self.eps = float(meta["eps"]) if "eps" in has else None       # certification accuracy
        self.digests = [str(s) for s in meta["digests"]] if "digests" in has else None
        # Synthetic bundles only:
        self.seed = int(meta["seed"]) if "seed" in has else None
        self.seeds = [int(s) for s in meta["seeds"]] if "seeds" in has else None
        # Imported bundles only: where the matrices came from, and the state of those files.
        self.source = str(meta["source"]) if "source" in has else None
        self.source_key = str(meta["source_key"]) if "source_key" in has else None

    def matrix_ref(self, i):
        return (MmapRef(os.path.join(self.path, f"A_{i}.npy")),
                MmapRef(os.path.join(self.path, f"b_{i}.npy")))


def build(out, m, n, num, ensembles, seed, eps, cond=None, resid=1e-3, x_star="whitened"):
    """Generate `num` instances split evenly across `ensembles` (in order, the first taking any
    remainder), certify each r* at `eps`, and write the bundle atomically to `out`."""
    counts = [num // len(ensembles) + (k < num % len(ensembles)) for k in range(len(ensembles))]
    names = [name for name, c in zip(ensembles, counts) for _ in range(c)]
    instances = ((name, *make_instance(name, m, n, seed + i, cond, resid, x_star))
                 for i, name in enumerate(names))
    _write_bundle(out, instances, eps, hint="Lower --cond (the ceiling is roughly eps*1e15), raise "
                  "--resid, or use --x-star gaussian.", seed=seed, seeds=np.arange(seed, seed + num))
    print(f"wrote {num} instances ({m}x{n}, seeds {seed}..{seed + num - 1}) to {out}")


def _write_bundle(out, instances, eps, hint, **meta):
    """Write `(label, A, b)` instances, each r* certified at `eps`, and meta.npz (plus `meta`) to `out`.
    Written beside it and moved into place at the end, so a failure leaves no bundle behind."""
    tmp = os.path.abspath(out) + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    labels, mn, r, digests = [], [], [], []
    try:
        for i, (label, A, b) in enumerate(instances):
            try:
                r.append(r_star(A, b, eps))
            except ValueError as exc:
                raise SystemExit(f"instance {i} ({label}): {exc}. {hint}")
            np.save(os.path.join(tmp, f"A_{i}.npy"), A)
            np.save(os.path.join(tmp, f"b_{i}.npy"), b)
            labels.append(label)
            mn.append(A.shape)
            digests.append(matrix_digest(A))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    np.savez(os.path.join(tmp, "meta.npz"), num=len(r), ensembles=np.array(labels), mn=np.array(mn),
             r=np.array(r), eps=eps, digests=np.array(digests), **meta)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="bundle directory to write")
    p.add_argument("--m", type=int, required=True, help="rows")
    p.add_argument("--n", type=int, required=True, help="columns (< m)")
    p.add_argument("--num-matrices", type=int, default=10)
    p.add_argument("--ensembles", default="smooth_decay",
                   help=f"comma-separated, or 'all': {', '.join(ENSEMBLES)}")
    p.add_argument("--seed", type=int, required=True, help="instance i uses seed + i")
    p.add_argument("--cond", type=float, default=None, help="condition number (default: per ensemble)")
    p.add_argument("--resid", type=float, default=1e-3, help="optimal residual r*, with ||b|| = 1")
    p.add_argument("--x-star", choices=X_STAR_MODES, default="whitened")
    p.add_argument("--eps", type=float, default=1e-3, help="the accuracy the bundle will be graded at")
    a = p.parse_args(argv)
    names = list(ENSEMBLES) if a.ensembles == "all" else a.ensembles.split(",")
    unknown = [e for e in names if e not in ENSEMBLES]
    if unknown or a.m <= a.n or not 0 < a.resid < 1 or a.num_matrices < 1:
        p.error(f"unknown ensemble(s) {unknown}" if unknown else "need m > n, 0 < resid < 1, num >= 1")
    build(a.out.rstrip("/"), a.m, a.n, a.num_matrices, names, a.seed, a.eps, a.cond, a.resid, a.x_star)


if __name__ == "__main__":
    main()
