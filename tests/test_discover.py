"""`autodiscols.discover`: OpenRouter routing, and the champion harvest.

Routing pins what a run's spend depends on: the switch is the PRESENCE of OPENROUTER_API_KEY, every
model field is routed (including ShinkaEvolve's own defaults), and an unmapped bare name fails before
any spend. The harvest crowns the evolution's best program and never destroys a record it did not
produce.
"""
import dataclasses
import json
import types
from typing import List, Optional

import pytest

from conftest import EXAMPLE
from autodiscols.config import load_config
from autodiscols.discover import (api_cost_from_log, check_api_keys, harvest, latest_run_dir,
                                   openrouter_name, route_llms)


# ── OpenRouter routing ───────────────────────────────────────────────────────────────────────────
@dataclasses.dataclass
class _Evo:
    """Stand-in for ShinkaEvolve's EvolutionConfig: the model fields, with its defaults' shape."""
    llm_models: List[str] = dataclasses.field(default_factory=lambda: ["gpt-5.3-codex"])
    meta_llm_models: Optional[List[str]] = None
    novelty_llm_models: Optional[List[str]] = None
    prompt_llm_models: Optional[List[str]] = None
    embedding_model: Optional[str] = "text-embedding-3-small"
    num_generations: int = 201


ENSEMBLE = dict(llm_models=["gpt-5.3-codex", "o4-mini", "gemini-3.5-flash", "gemini-3.1-pro-preview"],
                novelty_llm_models=["gpt-5.6-luna"])
OR_KEY = {"OPENROUTER_API_KEY": "sk-or-test"}


def test_no_openrouter_key_leaves_the_config_untouched():
    evo = _Evo(**ENSEMBLE)
    routed, record = route_llms(evo, environ={"OPENAI_API_KEY": "x", "GEMINI_API_KEY": "y"})
    assert routed is evo and record == {"route": "native"}


def test_an_empty_openrouter_key_counts_as_absent():
    evo = _Evo(**ENSEMBLE)
    assert route_llms(evo, environ={"OPENROUTER_API_KEY": ""})[0] is evo


def test_a_mixed_ensemble_routes_to_openrouter_ids():
    routed, record = route_llms(_Evo(**ENSEMBLE), environ=OR_KEY)
    assert routed.llm_models == ["openrouter/openai/gpt-5.3-codex", "openrouter/openai/o4-mini",
                                 "openrouter/google/gemini-3.5-flash",
                                 "openrouter/google/gemini-3.1-pro-preview"]
    assert routed.novelty_llm_models == ["openrouter/openai/gpt-5.6-luna"]
    assert record["route"] == "openrouter" and len(record["models"]) == 6


def test_shinka_default_embedding_is_routed_too():
    """The embedding model is usually not in the YAML; the default must not slip through natively."""
    routed, _ = route_llms(_Evo(**ENSEMBLE), environ=OR_KEY)
    assert routed.embedding_model == "openrouter/openai/text-embedding-3-small"
    assert routed.meta_llm_models is None and routed.num_generations == 201


def test_explicit_routes_pass_through():
    for name in ("openrouter/anthropic/claude-sonnet-4.5", "local/qwen@http://localhost:8000/v1"):
        assert openrouter_name(name) == name


def test_unmapped_bare_name_fails_before_spend():
    with pytest.raises(SystemExit, match="claude-sonnet-4-5"):
        route_llms(_Evo(llm_models=["claude-sonnet-4-5-20250929"]), environ=OR_KEY)


def test_every_model_the_example_names_is_routable():
    """The example runs on either key setup, so each model it names needs an OpenRouter id."""
    evo = load_config(EXAMPLE / "configs" / "config_small.yaml")["evolution"]
    fields = {k: evo[k] for k in ("llm_models", "meta_llm_models", "novelty_llm_models",
                                  "prompt_llm_models", "embedding_model") if k in evo}
    routed, _record = route_llms(_Evo(**fields), environ=OR_KEY)
    assert all(m.startswith("openrouter/") for m in routed.llm_models)


def test_real_evolution_config_has_the_routed_fields():
    """Guards the field list against a rename in ShinkaEvolve."""
    shinka = pytest.importorskip("shinka.core")
    names = {f.name for f in dataclasses.fields(shinka.EvolutionConfig)}
    assert {"llm_models", "meta_llm_models", "novelty_llm_models", "prompt_llm_models",
            "embedding_model"} <= names


# ── API keys ─────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def no_keys(monkeypatch):
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_a_missing_key_stops_with_one_message_naming_both_options(no_keys):
    shinka = pytest.importorskip("shinka.core")
    evo = shinka.EvolutionConfig(llm_models=["gpt-5.3-codex"], embedding_model="text-embedding-3-small")
    with pytest.raises(SystemExit) as e:
        check_api_keys(evo)
    msg = str(e.value)
    assert msg.startswith("FATAL: missing API key") and "OPENAI_API_KEY" in msg
    assert "OPENROUTER_API_KEY" in msg and ".env" in msg


def test_an_openrouter_key_covers_every_routed_model(no_keys):
    shinka = pytest.importorskip("shinka.core")
    no_keys.setenv("OPENROUTER_API_KEY", "sk-or-test")
    evo, _ = route_llms(shinka.EvolutionConfig(llm_models=["gpt-5.3-codex"]))
    check_api_keys(evo)


# ── the harvest ──────────────────────────────────────────────────────────────────────────────────
FP = "sha256:abc"


def _study(tmp_path):
    """A stand-in for `config.Study` carrying only what `harvest` reads."""
    champions, results = tmp_path / "champions" / "t", tmp_path / "results" / "t"
    champions.mkdir(parents=True)
    results.mkdir(parents=True)
    return types.SimpleNamespace(champions_dir=champions, results_dir=results, pipeline_id="t")


def _run(r, stamp, program="# best\n", score=None, fingerprint=FP, log=None):
    """One evolution's output directory, as `run_discover` and ShinkaEvolve leave it."""
    d = r.results_dir / f"discover_{stamp}"
    (d / "best" / "results").mkdir(parents=True)
    (d / "best" / "main.py").write_text(program)
    if score is not None:
        (d / "best" / "results" / "metrics.json").write_text(json.dumps({"combined_score": score}))
    if fingerprint is not None:
        (d / "eval_fingerprint.txt").write_text(fingerprint + "\n")
    if log is not None:
        (d / "evolution_run.log").write_text(log)
    return d


def test_the_best_program_is_crowned_with_its_record(tmp_path):
    r = _study(tmp_path)
    d = _run(r, "20260101_000000", program="# the winner\n", score=0.87)
    rec = harvest(r, verbose=False)
    assert (r.champions_dir / "champion.py").read_text() == "# the winner\n"
    assert json.loads((r.champions_dir / "champion.metrics.json").read_text())["combined_score"] == 0.87
    assert rec == {"pipeline_id": "t", "results_dir": str(d), "score": 0.87, "api_cost_usd": None,
                   "budget_usd": None, "eval_fingerprint": FP}
    assert json.loads((r.champions_dir / "discover.json").read_text()) == rec


def test_the_newest_evolution_wins(tmp_path):
    """Run directories are timestamped, so a re-run never clobbers an old one and the latest is the
    one harvested."""
    r = _study(tmp_path)
    _run(r, "20260101_000000", program="# old\n")
    new = _run(r, "20260102_000000", program="# new\n")
    assert latest_run_dir(r.results_dir) == new
    harvest(r, verbose=False)
    assert (r.champions_dir / "champion.py").read_text() == "# new\n"


def test_a_run_without_a_best_program_is_not_a_candidate(tmp_path):
    r = _study(tmp_path)
    old = _run(r, "20260101_000000")
    (r.results_dir / "discover_20260102_000000").mkdir()            # started, never produced a best
    assert latest_run_dir(r.results_dir) == old
    assert latest_run_dir(tmp_path / "nowhere") is None


def test_an_empty_harvest_leaves_an_existing_record_alone(tmp_path):
    """A finished cluster study re-reported from a laptop has `champions/` but not `results/`. `report`
    harvests before timing, so an empty harvest is a no-op."""
    r = _study(tmp_path)
    recorded = {"score": 0.87}
    (r.champions_dir / "discover.json").write_text(json.dumps(recorded))
    (r.champions_dir / "champion.py").write_text("# the real champion\n")

    assert harvest(r, verbose=False) is None
    assert json.loads((r.champions_dir / "discover.json").read_text()) == recorded
    assert (r.champions_dir / "champion.py").read_text() == "# the real champion\n"


def test_an_unrecorded_fingerprint_is_none(tmp_path):
    r = _study(tmp_path)
    _run(r, "20260101_000000", fingerprint=None)
    assert harvest(r, verbose=False)["eval_fingerprint"] is None


LOG = ("progress (cost: $0.2000/$1.00, 20.0%)\n"
       "progress (cost: $0.4170/$1.00, 41.7%)\n"
       "unrelated line\n")


def test_spend_is_the_largest_amount_the_log_reports(tmp_path):
    r = _study(tmp_path)
    _run(r, "20260101_000000", log=LOG)
    rec = harvest(r, verbose=False)
    assert (rec["api_cost_usd"], rec["budget_usd"]) == (0.417, 1.0)
    assert api_cost_from_log(tmp_path / "missing") == (None, None)
