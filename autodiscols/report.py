"""The report phase: the champion against the baselines on the held-out test bundle.

The champion is re-timed together with the baselines on instances the search never saw, since its
in-search score is the best of many noisy measurements. A program that fails the accuracy gate is
excluded from the ranking rather than recorded as slow; one the timing guard stopped is excluded with
its own status.

Writes `champions/<id>/report_<env>_<protocol>.{json,png}` and `report_cells_<env>_<protocol>.csv`
(every measurement), where <env> is the machine fingerprint and <protocol> hashes the report settings,
the baselines and the test bundle's contents: re-running with the same settings on the same machine replaces
a verdict, with different settings it sits beside it. With an explicit `--champion FILE` the names gain
the file's stem.

The `evaluation:` block is exported as environment variables, as in discovery, so the harness is
configured alike in both phases.
"""
import hashlib
import json
import os
from pathlib import Path

from . import env
from . import metrics as M
from . import timing as T
from .baselines import BASELINES


def report(study, champion_path=None):
    env.pin_blas_threads()
    os.environ.update(study.evaluation_env())           # inherited by every timing worker
    s = study.report_settings()
    unknown = [n for n in s["baselines"] if n != study.anchor_name and n not in BASELINES]
    if unknown:
        raise SystemExit(f"FATAL: unknown baseline(s) {unknown}; choose from {study.anchor_name!r} "
                         f"(the anchor) and {sorted(BASELINES)}.")
    path = _champion_path(study, champion_path)
    names = ["champion"] + list(s["baselines"])
    specs = [{"name": "champion", "path": str(path)}] + [{"name": n} for n in s["baselines"]]

    machine = env.describe(study.project_root)
    protocol = {k: s.get(k) for k in ("repeats", "n_matrices", "base_seed", "eps", "iter_budget",
                                      "reliability_min", "timeout_s", "mem_cap_gb")}
    protocol_key = hashlib.sha256(json.dumps(
        {**protocol, "baselines": s["baselines"],
         "test_bundle": {k: study.bundle_info["test"][k] for k in ("num", "seeds", "digest")}},
        sort_keys=True, default=str).encode()).hexdigest()[:6]
    stem = f"{path.stem}_" if champion_path else ""
    tag = f"{stem}{machine['key']}_{protocol_key}"
    out = study.champions_dir / f"report_{tag}.json"
    cells_csv = out.with_name(f"report_cells_{tag}.csv")
    print(f"  timing {len(specs)} programs ({s['n_matrices']} matrices x {s['repeats']} repeats) "
          f"on {Path(study.bundle_info['test']['source']).name}", flush=True)
    params = {k: s.get(k) for k in ("eps", "iter_budget", "repeats", "base_seed", "mem_cap_gb")}
    params.update(modules=study.modules, anchor_name=study.anchor_name)
    cells, errors, banned, process = T.time_interleaved(
        specs, study.bundles["test"], n_matrices=s["n_matrices"], params=params,
        experiment_dir=study.experiment_dir, cells_csv=cells_csv, timeout_s=s.get("timeout_s"))

    programs = {n: _summarize(n, cells, errors, s["reliability_min"]) for n in names}
    for b in banned:
        programs[b["method"]].update(status=b["reason"], killed=b)
    ranking = sorted((n for n in names if programs[n]["status"] == "ok"),
                     key=lambda n: programs[n]["mean_ms"])
    if "champion" in ranking:
        for n in ranking:
            if n != "champion":
                programs[n]["vs_champion"] = M.paired_ratio(cells, n, "champion")

    verdict = {
        "pipeline_id": study.pipeline_id, "champion_program": str(path),
        "test_bundle": str(study.bundles["test"]), "bundles": study.bundle_info,
        "eval_fingerprint": study.eval_fingerprint,
        "protocol": protocol, "protocol_key": protocol_key,
        "environment": {**machine, "timing_process": process}, "programs": programs, "ranking": ranking,
        "failed": [n for n in names if n not in ranking], "errors": errors,
        "artifacts": {"verdict": str(out), "cells": str(cells_csv)},
    }
    try:                                    # a failed plot must never lose the timing
        verdict["artifacts"]["figure"] = str(figure(verdict, out.with_suffix(".png")))
    except Exception as exc:
        print(f"  [warn] figure failed: {exc}")
    out.write_text(json.dumps(verdict, indent=2, default=str) + "\n")
    _print(verdict, study.anchor_name)
    return verdict


def _champion_path(study, champion_path):
    if champion_path:
        p = Path(champion_path).resolve()
    else:
        from .discover import harvest
        harvest(study, verbose=False)       # never re-time a stale champion
        p = study.champions_dir / "champion.py"
    if not p.is_file():
        raise SystemExit(f"FATAL: {p} does not exist; run `discover` first or pass --champion PATH.")
    return p


def _summarize(name, cells, errors, reliability_min):
    mine = [c for c in cells if c["method"] == name]
    n_err = sum(e["method"] == name for e in errors)
    frac_ok = sum(c["reached"] for c in mine) / max(len(mine) + n_err, 1)
    mean, se = M.ensemble_mean(cells, name)
    out = {"mean_ms": mean, "se_ms": se, "frac_ok": frac_ok, "n_errors": n_err,
           "accuracy": M.accuracy(mine),          # mean ||Ax-b|| / r*; qr_gels defines r* and reads 1
           "status": "ok" if frac_ok >= reliability_min else "failed_gate"}
    if any(c["method"] == f"anchor@{name}" for c in cells):
        # The anchor against its own co-timed copy inside the harness: must read ~1.0.
        out["self_check"] = M.paired_ratio(cells, name, f"anchor@{name}")
    return out


def _f(v, spec):
    return "-" if v is None or v != v else format(v, spec)


def _print(verdict, anchor_name):
    progs = verdict["programs"]
    print(f"\n  {'program':18s} {'mean ms':>10s} {'s.e.':>8s} {'vs champ':>9s} {'frac_ok':>8s} "
          f"{'r/r*-1':>9s} status")
    for n in verdict["ranking"] + verdict["failed"]:
        p = progs[n]
        ratio = (p.get("vs_champion") or {}).get("ratio")
        acc = p["accuracy"] - 1.0 if p["accuracy"] is not None else None
        print(f"  {n:18s} {_f(p['mean_ms'], '10.3f'):>10s} {_f(p['se_ms'], '8.3f'):>8s} "
              f"{_f(ratio, '.3f'):>9s} {p['frac_ok']:8.3f} {_f(acc, '9.2e'):>9s} {p['status']}")
    for n in verdict["failed"]:
        print(f"  ({n}: " + ("failed the accuracy gate, so it is excluded, not counted as slow)"
                             if progs[n]["status"] == "failed_gate" else
                             f"stopped ({progs[n]['status']}) and never graded)"))
    check = (progs.get(anchor_name) or {}).get("self_check")
    if check:
        print(f"  self-check: {anchor_name} vs its own co-timed copy = {check['ratio']:.4f} (should be ~1.0)")
    warning = ((verdict.get("environment") or {}).get("timing_process") or {}).get("blas_pin_warning")
    if warning:
        print(f"  WARNING: {warning}")
    for p in verdict["artifacts"].values():
        print(f"  -> {p}")


def figure(verdict, out_path):
    """One bar per program: the champion blue, baselines grey, out-of-ranking programs hatched red."""
    import matplotlib
    matplotlib.use("Agg")                   # headless, so it works on a cluster node
    import matplotlib.pyplot as plt

    progs, failed = verdict["programs"], verdict["failed"]
    order = verdict["ranking"] + failed
    top = max((progs[n]["mean_ms"] for n in verdict["ranking"]), default=1.0) * 1.15
    vals = [top if n in failed else progs[n]["mean_ms"] for n in order]
    errs = [0.0 if n in failed or progs[n]["se_ms"] != progs[n]["se_ms"] else progs[n]["se_ms"]
            for n in order]
    fig, ax = plt.subplots(figsize=(9.6, 0.55 * len(order) + 2.2))
    bars = ax.barh(range(len(order)), vals, xerr=errs, edgecolor="#222222", linewidth=0.7,
                   color=["#C44E52" if n in failed else "#4C72B0" if n == "champion" else "#8C8C8C"
                          for n in order])
    for i, n in enumerate(order):
        p = progs[n]
        if n in failed:
            bars[i].set_hatch("///")
            ax.text(vals[i] * 0.98, i, ("fails gate  " if p["status"] == "failed_gate"
                                        else f"stopped: {p['status']}  "),
                    va="center", ha="right", color="white", fontweight="bold")
            continue
        ratio = (p.get("vs_champion") or {}).get("ratio")
        ax.text(vals[i] + errs[i], i, f"  {p['mean_ms']:.1f} ms" + (f"   {ratio:.2f}×" if ratio else ""),
                va="center")
    labels = [n + (f"\nr/r*-1 = {progs[n]['accuracy'] - 1:.1e}" if progs[n]["accuracy"] else "")
              for n in order]
    ax.set_yticks(range(len(order)), labels)
    ax.set_xlim(0, max(v + e for v, e in zip(vals, errs)) * 1.25)
    ax.set_xlabel("runtime (ms): mean over matrices of the per-matrix median, ±1 s.e.")
    p, m = verdict["protocol"], verdict["environment"]
    ax.set_title(f"{verdict['pipeline_id']} (test set): {p['n_matrices']} matrices x {p['repeats']} "
                 f"repeats, {m['machine']} {m['host']}", fontsize=10)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
