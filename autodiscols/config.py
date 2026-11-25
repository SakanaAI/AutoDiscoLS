"""Loading and checking a study's config: everything settled before any money is spent.

`resolve()` refuses to start on what would silently corrupt a study: a mistyped or missing key, a
hand-set budget, a missing bundle, a bundle certified at a looser eps than the study grades at, or
training and test bundles that share instances.
"""
import copy
import difflib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

# Allowed keys per `pipeline:` sub-block (None: a leaf). Unknown keys are refused, not ignored.
PIPELINE_SCHEMA = {
    "id": None, "total_budget_usd": None, "anchor_name": None, "task_file": None,
    "bundles": {"train", "test"},
    "modules": {"anchor", "harness"},
    "report": {"repeats", "n_matrices", "reliability_min", "base_seed", "baselines",
               "timeout_s", "mem_cap_gb"},
}
BLOCKS = ("pipeline", "evaluation", "job", "database", "evolution", "concurrency")
REQUIRED = ("pipeline.id", "pipeline.total_budget_usd", "pipeline.bundles.train",
            "pipeline.modules.anchor", "pipeline.modules.harness", "evaluation.eps",
            "evaluation.iter_budget", "evolution.init_program_path", "job.eval_program_path")
# Required only with a test bundle: without one there is no report.
REPORT_REQUIRED = ("pipeline.report.repeats", "pipeline.report.n_matrices",
                   "pipeline.report.reliability_min", "pipeline.report.base_seed")
# Set by the pipeline; declaring them by hand would make two sources of truth for one number.
OWNED = {"evolution.max_api_costs": "pipeline.total_budget_usd",
         "evolution.results_dir": "pipeline.id",
         "evaluation.benchmark_path": "pipeline.bundles.train"}


def _get(cfg, dotted):
    node = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return None
        node = node[p]
    return node


def load_config(path, sets=()):
    """Load YAML, following an `extends:` chain relative to each file, then apply `--set KEY=VALUE`
    overrides (VALUE parsed as YAML)."""
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    for item in sets:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        dotted, raw = item.split("=", 1)
        node, keys = cfg, dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return cfg


def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def _problems(cfg):
    out = []
    for block in sorted(set(cfg) - set(BLOCKS)):
        out.append(f"unknown top-level block `{block}`")
    for k, v in (cfg.get("pipeline") or {}).items():
        allowed = PIPELINE_SCHEMA.get(k, ...)
        if allowed is ...:
            near = difflib.get_close_matches(k, PIPELINE_SCHEMA, n=1)
            out.append(f"unknown key `pipeline.{k}`" + (f" (did you mean `{near[0]}`?)" if near else ""))
        elif allowed is not None:
            out += [f"unknown key `pipeline.{k}.{sub}`" for sub in (v or {}) if sub not in allowed]
    out += [f"missing block `{b}`" for b in BLOCKS if b not in cfg]
    required = REQUIRED + (REPORT_REQUIRED if _get(cfg, "pipeline.bundles.test") is not None else ())
    out += [f"missing key `{k}`" for k in required if _get(cfg, k) is None]
    out += [f"`{k}` is set by the pipeline (from `{src}`); remove it" for k, src in OWNED.items()
            if _get(cfg, k) is not None]
    if _get(cfg, "pipeline.task_file") is not None and _get(cfg, "evolution.task_sys_msg") is not None:
        out.append("set the task prompt once: `pipeline.task_file` or `evolution.task_sys_msg`, not both")
    return out


@dataclass(frozen=True)
class Study:
    cfg: dict
    experiment_dir: Path
    project_root: Path
    bundles: dict                       # {split: bundle dir}; no "test" key without a test bundle
    bundle_info: dict                   # built bundles only: {split: {source, imported, num, seeds, digest}}
    eval_fingerprint: str
    task_file: Path = None              # where the task prompt came from (None: the config itself)

    @property
    def pipeline_id(self):
        return str(self.cfg["pipeline"]["id"])

    @property
    def budget_usd(self):
        return float(self.cfg["pipeline"]["total_budget_usd"])

    @property
    def results_dir(self):
        return self.experiment_dir / "results" / self.pipeline_id

    @property
    def champions_dir(self):
        return self.experiment_dir / "champions" / self.pipeline_id

    @property
    def modules(self):
        return {k: str(v) for k, v in self.cfg["pipeline"]["modules"].items()}

    @property
    def anchor_name(self):
        """The anchor's row name in reports: the algorithm it implements."""
        return str(self.cfg["pipeline"].get("anchor_name") or self.modules["anchor"])

    def evaluation_env(self):
        """`evaluation:` as the upper-case environment variables the evaluator and harness read
        (`repeats: 3` -> REPEATS=3). Exported by both phases, so the harness is configured alike."""
        return {k.upper(): str(v) for k, v in self.cfg["evaluation"].items()}

    @property
    def has_test(self):
        """Whether a test bundle is configured, i.e. whether there is a report phase."""
        return "test" in self.bundles

    def report_settings(self):
        """`pipeline.report`, plus eps / iter_budget from `evaluation:`, so the report grades at the
        tolerance the search was scored at."""
        out = dict(self.cfg["pipeline"].get("report") or {})
        out.setdefault("baselines", [])
        out["eps"] = float(self.cfg["evaluation"]["eps"])
        out["iter_budget"] = int(self.cfg["evaluation"]["iter_budget"])
        return out


def _task_files(cfg):
    """The four files that define the evaluation: initial program, anchor, harness, evaluator."""
    mods = cfg["pipeline"]["modules"]
    return (str(cfg["evolution"]["init_program_path"]), f"{mods['anchor']}.py", f"{mods['harness']}.py",
            str(cfg["job"]["eval_program_path"]))


def _fingerprint(cfg, experiment_dir):
    """sha256 of the evaluation contract: the `evaluation:` and `job:` blocks, the four task files, and
    the shared scoring module. Written beside every evolution and into every report."""
    h = hashlib.sha256(json.dumps({"evaluation": cfg["evaluation"], "job": cfg["job"]},
                                  sort_keys=True, default=str).encode())
    files = [experiment_dir / n for n in _task_files(cfg)] + [Path(__file__).parent / "metrics.py"]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit(f"FATAL: missing file(s): {', '.join(missing)}")
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return "sha256:" + h.hexdigest()[:32]


def _search_problems(cfg):
    """Unknown keys in the blocks handed to ShinkaEvolve, checked against its own config classes so a
    typo fails here rather than when the search starts. Imports ShinkaEvolve, so only commands that run a
    search ask for it."""
    import dataclasses
    import inspect

    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig
    allowed = {block: {f.name for f in dataclasses.fields(cls)} for block, cls in
               (("evolution", EvolutionConfig), ("database", DatabaseConfig), ("job", LocalJobConfig))}
    runner = inspect.signature(ShinkaEvolveRunner).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in runner.values()):
        allowed["concurrency"] = set(runner) - {"evo_config", "job_config", "db_config", "verbose"}
    out = []
    for block, keys in allowed.items():
        for k in cfg.get(block) or {}:
            if k not in keys:
                near = difflib.get_close_matches(k, keys, n=1)
                out.append(f"unknown key `{block}.{k}`" + (f" (did you mean `{near[0]}`?)" if near else ""))
    return out


def resolve(config_path, experiment_dir, project_root, sets=(), require_bundles=(), check_search=False):
    """Load and check a study. `require_bundles` names the splits the calling command reads; only those
    must already be built, if configured. `check_search` also checks the blocks passed to ShinkaEvolve."""
    cfg = load_config(config_path, sets)
    problems = _problems(cfg)
    if check_search and not problems:
        problems = _search_problems(cfg)
    if not problems:
        try:
            if float(cfg["pipeline"]["total_budget_usd"]) <= 0:
                problems.append("`pipeline.total_budget_usd` must be > 0")
        except (TypeError, ValueError):
            problems.append("`pipeline.total_budget_usd` must be a number")
    if problems:
        raise SystemExit("FATAL: the config is not valid:\n  " + "\n  ".join(problems))

    task_file = None
    if cfg["pipeline"].get("task_file") is not None:
        # Inlined into the config, so a frozen copy (`submit`) carries the prompt as of submission.
        task_file = (experiment_dir / str(cfg["pipeline"].pop("task_file"))).resolve()
        if not task_file.is_file():
            raise SystemExit(f"FATAL: `pipeline.task_file` {task_file} does not exist.")
        cfg["evolution"]["task_sys_msg"] = task_file.read_text()

    eps = float(cfg["evaluation"]["eps"])
    bundles, info, readers = {}, {}, {}
    for split in ("train", "test"):
        if _get(cfg, f"pipeline.bundles.{split}") is None:
            continue                                    # only the test bundle may be left out
        d, src = _bundle_dir(experiment_dir, split, cfg["pipeline"]["bundles"][split], eps)
        bundles[split] = d
        if (d / "meta.npz").is_file():
            readers[split] = reader = _check_certified(split, d, eps)
            info[split] = {
                "source": str(src), "imported": reader.source is not None, "num": reader.num,
                "seeds": [min(reader.seeds), max(reader.seeds)] if reader.seeds else None,
                "digest": hashlib.sha256("".join(reader.digests).encode()).hexdigest()[:16]
                if reader.digests else None}
        elif split in require_bundles:
            raise SystemExit(f"FATAL: the {split} bundle is not built ({d}); run the study's prep script "
                             f"or point `pipeline.bundles.{split}` at your own matrices.")
    _check_disjoint(readers)
    return Study(cfg=cfg, experiment_dir=experiment_dir, project_root=project_root, bundles=bundles,
                 bundle_info=info, eval_fingerprint=_fingerprint(cfg, experiment_dir), task_file=task_file)


def _bundle_dir(experiment_dir, split, path, eps):
    """(bundle dir, configured path). A configured path holding the user's own matrix files is imported
    into `benchmarks/imported/<split>/` in the study, and imported again only when those files change or
    `eps` tightens; any other path is used as a bundle as it is."""
    from .benchmark import BenchmarkReader, files_key, import_matrices, matrix_files
    src = (experiment_dir / str(path)).resolve()
    files = matrix_files(src)
    if not files:
        return src, src
    d = experiment_dir / "benchmarks" / "imported" / split
    if (d / "meta.npz").is_file():
        cached = BenchmarkReader(d)
        if cached.source_key == files_key(files) and cached.eps is not None and cached.eps <= eps:
            return d, src
    import_matrices(src, d, eps)
    return d, src


def _check_certified(split, d, eps):
    """The bundle's reader, if its r* were certified at `eps` or finer."""
    from .benchmark import BenchmarkReader
    reader = BenchmarkReader(d)
    if reader.eps is None or eps < reader.eps:
        why = ("does not record the eps its r* was certified at" if reader.eps is None else
               f"was certified at eps={reader.eps:g}, looser than `evaluation.eps` = {eps:g}, so "
               f"its r* is not resolved finely enough to grade that accuracy")
        raise SystemExit(f"FATAL: the {split} bundle {d} {why}. Delete it and rebuild it with "
                         f"`--eps {eps:g}` (or smaller).")
    return reader


def _check_disjoint(readers):
    """Refuse training and test bundles that share a matrix (by digest) or a synthetic seed."""
    if len(readers) < 2:
        return
    e, t = readers["train"], readers["test"]
    shared = max(len(set(e.digests or ()) & set(t.digests or ())),
                 len(set(e.seeds or ()) & set(t.seeds or ())))
    if shared:
        raise SystemExit(f"FATAL: the training and test bundles share {shared} instance(s); reporting on "
                         f"data the search saw makes the number meaningless.")


def freeze(study, path):
    """Write the merged config, so queued cluster jobs run the config as of submission."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(study.cfg, sort_keys=False))
    return path
