"""The discovery phase: one ShinkaEvolve evolution on the training bundle, then harvesting its champion.

Every key under `evaluation:` reaches the study's evaluator and harness as an upper-case environment
variable (`repeats: 3` -> REPEATS=3), plus DATA_PATH, the training bundle. A missing API key stops
the run before anything is written. `harvest` copies the
evolution's best program to `champions/<id>/champion.py`, the file `report` reads by default.

OPENROUTER. Configs name models bare (`gpt-5.3-codex`, `gemini-3.5-flash`). When OPENROUTER_API_KEY is
set, bare OpenAI and Gemini names are rewritten to `openrouter/<vendor>/<id>`, so one config runs on
either key setup; any other bare name must be written in that form. `llm_route.json` records the route.
"""
import asyncio
import dataclasses
import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path

from . import env

_OPENROUTER_VENDORS = (("gpt-", "openai"), ("o1", "openai"), ("o3", "openai"), ("o4", "openai"),
                       ("text-embedding-", "openai"), ("gemini-", "google"))
_MODEL_FIELDS = ("llm_models", "meta_llm_models", "novelty_llm_models", "prompt_llm_models",
                 "embedding_model")


def openrouter_name(model):
    """`gpt-5.3-codex` -> `openrouter/openai/gpt-5.3-codex`. Names containing `/` pass through."""
    if "/" in model:
        return model
    for prefix, vendor in _OPENROUTER_VENDORS:
        if model.startswith(prefix):
            return f"openrouter/{vendor}/{model}"
    raise SystemExit(f"FATAL: no OpenRouter vendor known for {model!r}; write it as "
                     f"'openrouter/<vendor>/<id>' in the config.")


def route_llms(evo_config, environ=os.environ):
    """Return (evo_config, record), with every model field routed through OpenRouter when
    OPENROUTER_API_KEY is set. Applied to the constructed config, so Shinka's defaults are routed too."""
    if not environ.get("OPENROUTER_API_KEY"):
        return evo_config, {"route": "native"}
    changes, mapping = {}, {}
    for field in _MODEL_FIELDS:
        value = getattr(evo_config, field, None)
        if not value:
            continue
        names = [value] if isinstance(value, str) else list(value)
        routed = [openrouter_name(m) for m in names]
        mapping.update(zip(names, routed))
        changes[field] = routed[0] if isinstance(value, str) else routed
    return dataclasses.replace(evo_config, **changes), {"route": "openrouter", "models": mapping}


def check_api_keys(evo_config):
    """Exit with one message, before anything is written, if a model the search will call has no key.
    Mirrors the models ShinkaEvolve itself validates when the runner starts."""
    from shinka.model_availability import validate_model_env_access
    e = evo_config
    llm = list(e.llm_models or []) + list(e.novelty_llm_models or [])
    if getattr(e, "meta_rec_interval", None):
        llm += list(e.meta_llm_models or [])
    if getattr(e, "evolve_prompts", False):
        llm += list(e.prompt_llm_models or [])
    try:
        validate_model_env_access(llm_models=list(dict.fromkeys(llm)),
                                  embedding_models=[e.embedding_model] if e.embedding_model else [])
    except ValueError as exc:
        raise SystemExit(f"FATAL: missing API key. {exc}\n  Put OPENROUTER_API_KEY (one key for every "
                         f"model) or the provider keys named above in a .env file; see the README.")


def run_discover(study):
    """Run one evolution against the training bundle; returns its results dir."""
    import dotenv
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    for env_file in (study.experiment_dir / ".env", study.project_root / ".env", Path.cwd() / ".env"):
        if env_file.is_file():
            dotenv.load_dotenv(env_file)
            break
    env.export_pythonpath(study.experiment_dir)    # evaluation workers are spawned processes
    env.pin_blas_threads()
    if warning := env.blas_pin_warning():
        print(f"  WARNING: {warning}", flush=True)
    cfg = study.cfg
    os.environ.update({**study.evaluation_env(), "DATA_PATH": str(study.bundles["train"])})

    out = study.results_dir / f"discover_{dt.datetime.now():%Y%m%d_%H%M%S}"
    evo = {**cfg["evolution"], "max_api_costs": study.budget_usd, "results_dir": str(out),
           "init_program_path": str(study.experiment_dir / cfg["evolution"]["init_program_path"])}
    job = {**cfg["job"], "eval_program_path": str(study.experiment_dir / cfg["job"]["eval_program_path"])}
    evo_config, route = route_llms(EvolutionConfig(**evo))
    check_api_keys(evo_config)
    out.mkdir(parents=True, exist_ok=True)
    (out / "llm_route.json").write_text(json.dumps(route, indent=2) + "\n")
    (out / "eval_fingerprint.txt").write_text(study.eval_fingerprint + "\n")
    (out / "environment.json").write_text(json.dumps(env.describe(study.project_root), indent=2) + "\n")
    print(f"> discover budget ${study.budget_usd:.2f}  bundle {study.bundles['train'].name}  "
          f"llm route {route['route']}\n> results -> {out}", flush=True)

    runner = ShinkaEvolveRunner(evo_config=evo_config, job_config=LocalJobConfig(**job),
                                db_config=DatabaseConfig(**cfg["database"]), verbose=True,
                                **cfg["concurrency"])
    asyncio.run(runner.run_async())
    return Path(runner.results_dir)


def latest_run_dir(results_dir):
    """The newest `discover_<timestamp>` dir holding a `best/main.py`, else None."""
    runs = sorted(d for d in Path(results_dir).glob("discover_*") if (d / "best" / "main.py").is_file())
    return runs[-1] if runs else None


def api_cost_from_log(run_dir):
    """(spent, budget) in dollars from Shinka's `evolution_run.log` ("... $0.8170/$2.00 ..."), taking
    the largest amount spent seen; (None, None) without a log."""
    spent = budget = None
    try:
        for line in open(Path(run_dir) / "evolution_run.log", errors="replace"):
            for s, b in re.findall(r"\$\s*([0-9.]+)\s*/\s*\$\s*([0-9.]+)", line):
                spent, budget = max(spent or 0.0, float(s)), float(b)
    except OSError:
        pass
    return spent, budget


def harvest(study, verbose=True):
    """Copy the latest evolution's best program to `champions/<id>/champion.py` and write
    `discover.json` (score, spend, where it came from). Returns the record, or None if nothing ran."""
    run = latest_run_dir(study.results_dir)
    if run is None:
        if verbose:
            print(f"  nothing to harvest: no discover_*/best/main.py under {study.results_dir}")
        return None
    out = study.champions_dir
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / "best" / "main.py", out / "champion.py")
    metrics = run / "best" / "results" / "metrics.json"
    score = None
    if metrics.is_file():
        shutil.copy2(metrics, out / "champion.metrics.json")
        score = json.loads(metrics.read_text()).get("combined_score")
    spent, budget = api_cost_from_log(run)
    fp = run / "eval_fingerprint.txt"
    rec = {"pipeline_id": study.pipeline_id, "results_dir": str(run), "score": score,
           "api_cost_usd": spent, "budget_usd": budget,
           "eval_fingerprint": fp.read_text().strip() if fp.is_file() else None}
    (out / "discover.json").write_text(json.dumps(rec, indent=2) + "\n")
    if verbose:
        print(f"  score={score}  spend=${spent}  champion -> {out / 'champion.py'}")
    return rec
