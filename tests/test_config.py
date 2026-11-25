"""`autodiscols.config.resolve`: a config that would silently corrupt a study is refused up front.

Exercised in-process against a private copy of the example study, with tiny bundles.
"""
import pytest

from conftest import copy_example
from autodiscols import config
from autodiscols.benchmark import build


@pytest.fixture
def exp(tmp_path):
    return copy_example(tmp_path / "least_squares_tiny")


def _resolve(exp, *sets, require=()):
    return config.resolve(exp / "configs" / "config.yaml", exp, exp, sets=list(sets),
                          require_bundles=require)


def _bundle(path, seed, num):
    build(str(path), 8, 2, num, ["gaussian_iid"], seed, eps=1e-3)


def test_the_example_resolves_and_inherits_the_search_tolerance(exp):
    s = _resolve(exp)
    assert s.pipeline_id == "example_tiny" and s.budget_usd == 1.0
    assert s.anchor_name == "sketch_lsqr"
    assert s.modules == {"anchor": "anchor_lsqr", "harness": "program_run"}
    rs = s.report_settings()
    assert rs["eps"] == 1e-3 and rs["iter_budget"] == 100
    assert s.eval_fingerprint.startswith("sha256:")
    assert s.bundle_info == {}                        # nothing built, nothing required


@pytest.mark.parametrize("key, message", [
    ("pipeline.anchr_name=x", "did you mean `anchor_name`"),
    ("pipeline.report.cpus=4", "unknown key `pipeline.report.cpus`"),
    ("evolutoin.num_generations=4", "unknown top-level block `evolutoin`"),
    ("evolution.results_dir=x", "`evolution.results_dir` is set by the pipeline"),
    ("evaluation.benchmark_path=x", "`evaluation.benchmark_path` is set by the pipeline"),
    ("pipeline.total_budget_usd=0", "must be > 0"),
    ("pipeline.total_budget_usd=lots", "must be a number"),
])
def test_an_invalid_config_is_refused_not_ignored(exp, key, message):
    with pytest.raises(SystemExit, match="not valid") as e:
        _resolve(exp, key)
    assert message in str(e.value)


def test_a_required_bundle_that_is_not_built_is_refused(exp):
    with pytest.raises(SystemExit, match="the test bundle is not built"):
        _resolve(exp, require=("test",))


def test_overlapping_train_and_test_seeds_are_refused(exp):
    _bundle(exp / "benchmarks" / "tiny_train", seed=100, num=3)
    _bundle(exp / "benchmarks" / "tiny_test", seed=102, num=2)
    with pytest.raises(SystemExit, match="share 1 instance"):
        _resolve(exp)
    _bundle(exp / "benchmarks" / "tiny_test", seed=200, num=2)
    info = _resolve(exp, require=("train", "test")).bundle_info
    assert (info["train"]["seeds"], info["test"]["seeds"]) == ([100, 102], [200, 201])


@pytest.mark.parametrize("key, message", [
    ("evolution.num_generatons=3", "unknown key `evolution.num_generatons` (did you mean `num_generations`?)"),
    ("database.num_islandz=2", "unknown key `database.num_islandz`"),
    ("job.eval_verbos=true", "unknown key `job.eval_verbos`"),
    ("concurrency.max_evaluation_jobz=2", "unknown key `concurrency.max_evaluation_jobz`"),
])
def test_a_typo_in_a_shinka_block_is_refused_before_the_search(exp, key, message):
    assert _resolve(exp, key).pipeline_id                  # `report` does not check these blocks
    with pytest.raises(SystemExit, match="not valid") as e:
        config.resolve(exp / "configs" / "config.yaml", exp, exp, sets=[key], check_search=True)
    assert message in str(e.value)


def test_the_example_shinka_blocks_are_valid(exp):
    config.resolve(exp / "configs" / "config.yaml", exp, exp, check_search=True)


def test_a_bundle_certified_at_a_looser_eps_is_refused(exp):
    _bundle(exp / "benchmarks" / "tiny_train", seed=100, num=3)      # certified at eps=1e-3
    assert _resolve(exp, "evaluation.eps=1e-2").bundle_info["train"]["seeds"] == [100, 102]
    with pytest.raises(SystemExit, match=r"certified at eps=0.001, looser than `evaluation.eps` = 1e-06"):
        _resolve(exp, "evaluation.eps=1e-6")


def test_evaluation_becomes_upper_case_environment_variables(exp):
    env = _resolve(exp, "evaluation.repeats=5").evaluation_env()
    assert env["REPEATS"] == "5" and env["EPS"] == "0.001" and env["ITER_BUDGET"] == "100"


def test_extends_and_set_layer_over_the_base(exp):
    child = exp / "configs" / "child.yaml"
    child.write_text("extends: config.yaml\npipeline:\n  id: child\n")
    cfg = config.load_config(child, sets=["evaluation.repeats=5"])
    assert cfg["pipeline"]["id"] == "child" and cfg["pipeline"]["total_budget_usd"] == 1.0
    assert cfg["evaluation"]["repeats"] == 5 and "extends" not in cfg


def test_the_fingerprint_follows_the_task_files(exp):
    before = _resolve(exp).eval_fingerprint
    with open(exp / "program_run.py", "a") as fh:
        fh.write("\n# edited\n")
    assert _resolve(exp).eval_fingerprint != before
