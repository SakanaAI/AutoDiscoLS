"""The `auto-disco-ls` command line.

    auto-disco-ls plan     --config <study>/configs/config.yaml   # check everything; no API calls
    auto-disco-ls discover --config ...                           # one evolution + champion harvest
    auto-disco-ls report   --config ... [--champion PATH]         # champion vs baselines, test bundle
    auto-disco-ls all      --config ...                           # discover, then report
    auto-disco-ls submit   --config ... [--prep] [--no-report] [--dry-run]   # the same chain as SLURM jobs

The study folder is the parent of the config's `configs/` folder (or the config's own folder);
`--experiment-dir` overrides it.
"""
import argparse
import datetime as dt
import shlex
import subprocess
import sys
from pathlib import Path

from . import config, env


def cmd_plan(study, args):
    """Print the resolved study. Exits 1 if a bundle is not built yet."""
    from .timing import check_module_contract
    s = study.report_settings()
    print(f"pipeline id      : {study.pipeline_id}")
    print(f"budget           : ${study.budget_usd:.2f} total")
    print(f"eval fingerprint : {study.eval_fingerprint}")
    print(f"task prompt      : {study.task_file or 'evolution.task_sys_msg in the config'}")
    for split in ("train", "test"):
        info = study.bundle_info.get(split)
        if split not in study.bundles:
            name, state = "-", "none configured: no report phase"
        elif info is None:
            name, state = study.bundles[split].name, "NOT BUILT -- run the study's prep script"
        else:
            name = Path(info["source"]).name
            state = (f"{info['num']} matrices imported from {info['source']}" if info["imported"] else
                     f"{info['num']} instances, seeds {info['seeds'][0]}..{info['seeds'][1]}"
                     if info["seeds"] else f"{info['num']} instances")
        print(f"{split + ' bundle':17s}: {name:30s} {state}")
    if len(study.bundle_info) == 2:
        print("                   training and test instances verified disjoint")
    roles = check_module_contract(study.modules, study.experiment_dir)
    print("modules          : " + "   ".join(f"{k}={v}" for k, v in roles.items()))
    warning = env.blas_pin_warning()
    if warning:
        print(f"WARNING          : {warning}")
    if study.has_test:
        print(f"report           : {s['n_matrices']} matrices x {s['repeats']} repeats  "
              f"(eps={s['eps']:g}, iter_budget={s['iter_budget']})")
        from .baselines import BASELINES
        unknown = [n for n in s["baselines"] if n != study.anchor_name and n not in BASELINES]
        if unknown:
            raise SystemExit(f"FATAL: unknown baseline(s) {unknown}; choose from {study.anchor_name!r} "
                             f"(the anchor) and {sorted(BASELINES)}.")
        print(f"report baselines : {', '.join(s['baselines'])}   (anchor = {study.anchor_name})")
    return 0 if set(study.bundle_info) == set(study.bundles) else 1


def cmd_discover(study, args):
    from .discover import harvest, run_discover
    run_discover(study)
    return 0 if harvest(study) else 1


def cmd_report(study, args):
    if not study.has_test:
        raise SystemExit("FATAL: no test bundle is configured (`pipeline.bundles.test`), so there is "
                         "nothing to report on.")
    from .report import report
    report(study, champion_path=args.champion)
    return 0


def cmd_all(study, args):
    rc = cmd_discover(study, args)
    if rc or not study.has_test:
        if not rc:
            print("  no test bundle configured: the champion is not reported")
        return rc
    return cmd_report(study, args)


# ── submit: prep --afterok--> discover --afterok--> report ───────────────────────────────────────
# Each job runs the same `auto-disco-ls` command a local run uses, from the interpreter that submitted
# it, against a config frozen at submission. The discover job's cores are derived from the config; the
# report job takes a whole node, since other jobs would bias the timing.

def sbatch_jobs(study, args, frozen):
    """[(name, sbatch args, dependency name)] in submission order."""
    exp, logs = study.experiment_dir, study.experiment_dir / "logs"
    export = (f"--export=ALL,AUTODISCOLS_PYTHON={sys.executable},AUTODISCOLS_CONFIG={frozen},"
              f"AUTODISCOLS_EXPERIMENT_DIR={exp}")
    common = ([f"--partition={args.partition}"] if args.partition else []) + \
             ([f"--account={args.account}"] if args.account else []) + list(args.sbatch_args)

    def job(name, *extra):
        return [f"--job-name={study.pipeline_id}-{name}", f"--output={logs}/{name}_%j.out",
                f"--error={logs}/{name}_%j.err", "--nodes=1", "--ntasks=1", *common, *extra]

    cores = (int(study.cfg["concurrency"].get("max_evaluation_jobs", 1))
             * int(study.cfg["evaluation"].get("num_workers", 1)))
    jobs = []
    if args.prep:
        script = exp / args.prep
        if not script.is_file():
            raise SystemExit(f"FATAL: prep script {script} does not exist.")
        jobs.append(("prep", job("prep", "--cpus-per-task=4", "--mem=16G", f"--time={args.prep_time}",
                                 f"{export},AUTODISCOLS_PREP={script}"), None))
    jobs.append(("discover", job("discover", f"--cpus-per-task={max(1, cores)}",
                                 f"--mem={args.discover_mem}", f"--time={args.discover_time}", export),
                 "prep" if args.prep else None))
    if study.has_test and not args.no_report:
        jobs.append(("report", job("report", "--exclusive", "--mem=0", f"--time={args.report_time}",
                                   export), "discover"))
    return jobs


def cmd_submit(study, args):
    frozen = study.results_dir / f"resolved_config_{dt.datetime.now():%Y%m%d_%H%M%S}.yaml"
    jobs = sbatch_jobs(study, args, frozen)
    if not args.dry_run:
        config.freeze(study, frozen)
        (study.experiment_dir / "logs").mkdir(parents=True, exist_ok=True)
    print(f"  frozen config -> {frozen}" + ("   (dry run: not written)" if args.dry_run else ""))
    templates = Path(__file__).parent / "slurm"
    ids = {}
    for name, sbatch_args, after in jobs:
        cmd = ["sbatch", "--parsable", *([f"--dependency=afterok:{ids[after]}"] if after else []),
               *sbatch_args, str(templates / f"{name}.sbatch")]
        if args.dry_run:
            ids[name] = f"<{name}>"
            print("  " + shlex.join(cmd))
            continue
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"FATAL: sbatch failed for {name}: {p.stderr.strip()}"
                             + (f"\n  already submitted: {ids}" if ids else ""))
        ids[name] = p.stdout.strip().split(";")[0]
        print(f"  {name:8s} job {ids[name]}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="auto-disco-ls", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {name: sub.add_parser(name, help=help_) for name, help_ in (
        ("plan", "check the study; no API calls (imports your own matrices on first use)"),
        ("discover", "run one evolution and harvest its champion"),
        ("report", "time the champion and baselines on the test bundle"),
        ("all", "discover, then report"),
        ("submit", "submit [prep ->] discover [-> report] as SLURM jobs"))}
    for p in parsers.values():
        p.add_argument("--config", required=True, help="the study's YAML config")
        p.add_argument("--experiment-dir", default=None, help="the study folder")
        p.add_argument("--set", action="append", default=[], dest="sets", metavar="KEY=VALUE",
                       help="override a config key, e.g. --set evolution.num_generations=5")
    for name in ("report", "all"):
        parsers[name].add_argument("--champion", default=None, metavar="PATH",
                                   help="program to report (default: champions/<id>/champion.py)")
    p = parsers["submit"]
    p.add_argument("--prep", nargs="?", const="prep.sh", default=None, metavar="SCRIPT",
                   help="run the study's prep script first (default: prep.sh)")
    p.add_argument("--partition", help="SLURM partition for every job")
    p.add_argument("--account", help="SLURM account for every job")
    p.add_argument("--sbatch-arg", action="append", default=[], dest="sbatch_args", metavar="ARG",
                   help="extra sbatch argument for every job (repeatable)")
    p.add_argument("--discover-mem", default="32G", help="discover job memory (default: %(default)s)")
    p.add_argument("--prep-time", default="01:00:00", help="prep job time limit (default: %(default)s)")
    p.add_argument("--discover-time", default="2-00:00:00",
                   help="discover job time limit (default: %(default)s)")
    p.add_argument("--report-time", default="12:00:00", help="report job time limit (default: %(default)s)")
    p.add_argument("--no-report", action="store_true",
                   help="submit no report job, even if a test bundle is configured")
    p.add_argument("--dry-run", action="store_true", help="print the sbatch calls, submit nothing")
    args = ap.parse_args(argv)

    cfg_dir = Path(args.config).resolve().parent
    exp_dir = Path(args.experiment_dir) if args.experiment_dir else (
        cfg_dir.parent if cfg_dir.name == "configs" else cfg_dir)
    exp_dir, project_root = env.experiment_paths(exp_dir)
    env.export_pythonpath(exp_dir)
    needs = {"plan": (), "discover": ("train",), "report": ("test",), "all": ("train", "test"),
             "submit": () if getattr(args, "prep", None) else
             ("train",) if getattr(args, "no_report", False) else ("train", "test")}[args.cmd]
    study = config.resolve(args.config, exp_dir, project_root, args.sets, require_bundles=needs,
                           check_search=args.cmd != "report")
    return {"plan": cmd_plan, "discover": cmd_discover, "report": cmd_report, "all": cmd_all,
            "submit": cmd_submit}[args.cmd](study, args)


if __name__ == "__main__":
    sys.exit(main())
