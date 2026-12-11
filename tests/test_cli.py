"""`auto-disco-ls submit`: the SLURM chain [prep ->] discover -> report, built from the resolved config.

Every property here is invisible until a job is already queued: a core count that disagrees with the
config, a report that shares its node, a chain whose report starts before discovery has finished, or a
job reading a config that was edited after submission. No test calls `sbatch`.
"""
import argparse
import re
import types
from pathlib import Path

import pytest
import yaml

from conftest import copy_example, run_module
from autodiscols import cli, config


def _args(**kw):
    """The namespace `cli.main` builds for `submit`, with its defaults."""
    base = dict(prep=None, partition=None, account=None, sbatch_args=[], discover_mem="32G",
                prep_time="01:00:00", discover_time="2-00:00:00", report_time="12:00:00", no_report=False,
                dry_run=False)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def study(tmp_path):
    """The example config resolved against a private copy of the study; no bundles are needed."""
    exp = copy_example(tmp_path / "least_squares_tiny")

    def resolve(*sets):
        return config.resolve(exp / "configs" / "config_small.yaml", exp, exp, sets=list(sets))
    return resolve


def _jobs(r, **kw):
    frozen = r.results_dir / "resolved_config.yaml"
    return {name: (argv, after) for name, argv, after in cli.sbatch_jobs(r, _args(**kw), frozen)}, frozen


def _opt(argv, flag):
    vals = [a.split("=", 1)[1] for a in argv if a.startswith(flag + "=")]
    assert len(vals) == 1, f"{flag} appears {len(vals)} times in {argv}"
    return vals[0]


TEMPLATES = Path(cli.__file__).parent / "slurm"


# ── the discover job's core count ─────────────────────────────────────────────────────────────────
def test_discover_cpus_is_evaluation_jobs_times_workers(study):
    assert _opt(_jobs(study())[0]["discover"][0], "--cpus-per-task") == "2"   # 1 job x 2 workers
    assert _opt(_jobs(study("concurrency.max_evaluation_jobs=3"))[0]["discover"][0],
                "--cpus-per-task") == "6"


def test_discover_cpus_is_at_least_one(study):
    r = study("concurrency.max_evaluation_jobs=0")
    assert _opt(_jobs(r)[0]["discover"][0], "--cpus-per-task") == "1"


# ── the chain ────────────────────────────────────────────────────────────────────────────────────
def test_without_prep_the_chain_is_discover_then_report(study):
    jobs, _ = _jobs(study())
    assert list(jobs) == ["discover", "report"]
    assert jobs["discover"][1] is None and jobs["report"][1] == "discover"


def test_prep_is_a_job_only_when_asked_for_and_discover_waits_on_it(study):
    r = study()
    jobs, _ = _jobs(r, prep="prep.sh")
    assert list(jobs) == ["prep", "discover", "report"]
    assert jobs["prep"][1] is None and jobs["discover"][1] == "prep" and jobs["report"][1] == "discover"
    assert f"AUTODISCOLS_PREP={r.experiment_dir / 'prep.sh'}" in _opt(jobs["prep"][0], "--export")
    assert "AUTODISCOLS_PREP" not in _opt(jobs["discover"][0], "--export")


def test_no_report_drops_the_report_job(study):
    assert list(_jobs(study(), no_report=True)[0]) == ["discover"]
    assert list(_jobs(study(), prep="prep.sh", no_report=True)[0]) == ["prep", "discover"]


def test_a_missing_prep_script_is_refused_before_anything_is_submitted(study):
    with pytest.raises(SystemExit, match="does not exist"):
        _jobs(study(), prep="no_such_prep.sh")


def test_the_report_job_asks_for_the_whole_node(study):
    """Report is a timed phase: co-tenants on the node would bias the measurement."""
    jobs, _ = _jobs(study())
    report = jobs["report"][0]
    assert "--exclusive" in report and "--mem=0" in report
    assert not any(a.startswith("--cpus-per-task") for a in report)
    assert "--exclusive" not in jobs["discover"][0]


def test_every_job_reads_the_frozen_config(study):
    """Jobs read the config as of submission, so editing the YAML while they are queued cannot change
    what they run."""
    r = study()
    jobs, frozen = _jobs(r, prep="prep.sh")
    for name, (argv, _after) in jobs.items():
        env = _opt(argv, "--export").split(",")
        assert env[0] == "ALL"
        assert f"AUTODISCOLS_CONFIG={frozen}" in env, name
        assert f"AUTODISCOLS_EXPERIMENT_DIR={r.experiment_dir}" in env, name
        assert any(e.startswith("AUTODISCOLS_PYTHON=") for e in env), name


def test_site_options_reach_every_job(study):
    jobs, _ = _jobs(study(), prep="prep.sh", partition="gpu", account="lab",
                    sbatch_args=["--qos=high"], discover_mem="64G", discover_time="1:00:00",
                    report_time="2:00:00")
    for name, (argv, _after) in jobs.items():
        assert _opt(argv, "--partition") == "gpu" and _opt(argv, "--account") == "lab"
        assert "--qos=high" in argv
        assert _opt(argv, "--job-name") == f"example_tiny-{name}"
    assert _opt(jobs["discover"][0], "--mem") == "64G"
    assert _opt(jobs["discover"][0], "--time") == "1:00:00"
    assert _opt(jobs["report"][0], "--time") == "2:00:00"


def test_every_job_has_a_template_shipped_inside_the_package(study):
    """`submit` reads its job scripts relative to the package, so they travel with it."""
    jobs, _ = _jobs(study(), prep="prep.sh")
    for name in jobs:
        assert (TEMPLATES / f"{name}.sbatch").is_file(), name


# ── submission ───────────────────────────────────────────────────────────────────────────────────
def test_a_dry_run_calls_no_sbatch_and_writes_nothing(study, monkeypatch, capsys):
    r = study()

    def no_sbatch(*a, **k):
        raise AssertionError("a dry run called subprocess.run")

    monkeypatch.setattr(cli.subprocess, "run", no_sbatch)
    assert cli.cmd_submit(r, _args(prep="prep.sh", dry_run=True)) == 0
    out = capsys.readouterr().out
    assert out.count("sbatch --parsable") == 3
    assert "--dependency=afterok:<prep>" in out and "--dependency=afterok:<discover>" in out
    assert not list(r.results_dir.glob("resolved_config_*.yaml"))
    assert not (r.experiment_dir / "logs").exists()


def test_submission_chains_real_job_ids_and_freezes_a_timestamped_config(study, monkeypatch):
    r = study()
    calls, ids = [], iter(["101", "102;cluster", "103"])

    def fake_sbatch(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=next(ids) + "\n", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_sbatch)
    assert cli.cmd_submit(r, _args(prep="prep.sh")) == 0

    assert [c[0] for c in calls] == ["sbatch"] * 3
    assert [c[-1] for c in calls] == [str(TEMPLATES / f"{n}.sbatch") for n in ("prep", "discover", "report")]
    assert not any(a.startswith("--dependency") for a in calls[0])
    assert "--dependency=afterok:101" in calls[1]
    assert "--dependency=afterok:102" in calls[2]          # the cluster suffix is stripped

    frozen = sorted(r.results_dir.glob("resolved_config_*.yaml"))
    assert len(frozen) == 1 and re.fullmatch(r"resolved_config_\d{8}_\d{6}\.yaml", frozen[0].name)
    assert yaml.safe_load(frozen[0].read_text()) == r.cfg
    assert all(f"AUTODISCOLS_CONFIG={frozen[0]}" in _opt(c, "--export").split(",") for c in calls)
    assert (r.experiment_dir / "logs").is_dir()


def test_a_failed_sbatch_stops_the_chain_and_names_what_was_submitted(study, monkeypatch):
    r = study()
    results = iter([types.SimpleNamespace(returncode=0, stdout="101\n", stderr=""),
                    types.SimpleNamespace(returncode=1, stdout="", stderr="invalid partition")])
    calls = []

    def fake_sbatch(cmd, **kw):
        calls.append(cmd)
        return next(results)

    monkeypatch.setattr(cli.subprocess, "run", fake_sbatch)
    with pytest.raises(SystemExit, match="(?s)invalid partition.*already submitted.*101"):
        cli.cmd_submit(r, _args())
    assert len(calls) == 2


def test_the_cli_dry_run_with_prep_needs_no_bundles(tmp_path):
    """With `--prep` the bundles are built by the first job, so `submit` does not demand them yet;
    without it, they must already exist."""
    exp = copy_example(tmp_path / "least_squares_tiny")
    cfg = str(exp / "configs" / "config_small.yaml")
    p = run_module(["autodiscols", "submit", "--config", cfg, "--prep", "--dry-run"], cwd=exp)
    assert p.returncode == 0, p.stderr
    assert p.stdout.count("sbatch --parsable") == 3
    assert f"AUTODISCOLS_CONFIG={exp / 'results' / 'example_tiny' / 'resolved_config_'}" in p.stdout
    assert not (exp / "results").exists()

    p = run_module(["autodiscols", "submit", "--config", cfg, "--dry-run"], cwd=exp)
    assert p.returncode != 0 and "not built" in (p.stdout + p.stderr)
