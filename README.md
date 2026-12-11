<h1 align="center">AutoDiscoLS</h1>

<p align="center">
  <b>LLM-guided discovery of practical algorithms for least-squares.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-%3E%3D3.11-blue" alt="Python >= 3.11" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="https://arxiv.org/abs/2611.40024"><img src="https://img.shields.io/badge/paper-arxiv.2611.40024-B31B1B.svg" alt="Paper: arXiv 2611.40024" /></a>
  <a href="https://pub.sakana.ai/auto-disco-ls/"><img src="https://img.shields.io/badge/Blog%20%7C%20Sakana-0A66C2.svg" alt="Blog: Sakana AI" /></a>
</p>

<p align="center">
  <img src="docs/media/auto-disco-ls.gif" width="960" alt="Animation: a least-squares task goes through LLM-guided discovery and comes out as a tailored algorithm. On an ill-conditioned synthetic task and on a kernel regression task with real data, the discovered algorithms are 1.6x and 2.0x faster than the best baseline." />
</p>

Standard least-squares solvers are designed for the worst case: to be stable on every possible input. AutoDiscoLS instead searches for the fastest algorithm for a specific family of problems, `min_x ||Ax - b||`, at a specific accuracy target `eps`. The search is LLM-guided program evolution with [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve): an LLM repeatedly edits a Python program, and each candidate is scored by its measured runtime relative to the initial program. The initial program is timed alongside every candidate, interleaved with it on the same instance, as a frozen copy called the *anchor*. The accuracy target bounds the relative residual: `||Ax - b|| <= (1 + eps) * r*`, where `r*` is the optimal residual. A candidate that misses it on any training instance, in any repeat, ranks below every candidate that reaches it.

A study runs in three phases:

1. **prep** (optional) builds two *bundles* of least-squares instances: a training bundle for the search and a test bundle of held-out test instances for the report. The two never share an instance, and each instance's `r*` is computed once here. Skip it if you bring your own matrices; see [Your own task](#your-own-task).
2. **discover** (the discovery phase) runs ShinkaEvolve on the training instances: the LLM proposes programs, each is timed against the anchor and checked against the accuracy target, and the best becomes the *champion*.
3. **report** (optional) times the champion against the baselines on the held-out test instances, which the search never saw, and writes runtimes and speedups with confidence intervals. You choose which baselines to include; see [Baselines](#baselines). Skip it by running `discover` instead of `all`, or by not configuring a test bundle.

The programs discovered for the paper's tasks, and the ShinkaEvolve configuration that found them, are in
[`discovered/`](discovered/).

We recommend running our discovery framework on a machine with no other processes running, since the evaluation function measures runtime. See [`docs/timing.md`](docs/timing.md) for more details on how programs are timed and scored.

## Install

This step requires [uv](https://docs.astral.sh/uv/), which also fetches Python ≥ 3.11 if you don't have it:

```bash
git clone https://github.com/SakanaAI/AutoDiscoLS
cd AutoDiscoLS
uv venv --python 3.14
source .venv/bin/activate
uv pip install -e .
```

Since the search makes paid API calls (capped by `pipeline.total_budget_usd`), an API key is required. Run the following command to create a `.env` file in the root folder of your local clone and copy your own API key. The example uses OpenRouter, see [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) for more details on supported models and providers.

```bash
echo 'OPENROUTER_API_KEY=<your key>' > .env      # or OPENAI_API_KEY, GEMINI_API_KEY, ...
```

## Quickstart

[`examples/least_squares_tiny/`](examples/least_squares_tiny/) is a complete study that runs on a laptop
in minutes:

```bash
EX=examples/least_squares_tiny
bash $EX/prep.sh
auto-disco-ls plan --config $EX/configs/config_small.yaml
auto-disco-ls report --config $EX/configs/config_small.yaml --champion $EX/initial_program.py
auto-disco-ls all --config $EX/configs/config_small.yaml
```

`prep.sh` builds the bundles, `plan` checks the study, and `report` times the initial program against the
baselines; these three are free. `all` runs discover and then report, and costs less than $0.50.

## On a SLURM cluster

```bash
auto-disco-ls submit --config examples/least_squares_tiny/configs/config_small.yaml \
    --prep --partition <partition> [--account <account>] [--no-report] [--dry-run]
```

This submits `prep -> discover -> report` as chained jobs; the report job takes a whole node. Leave out
`--prep` to skip prep, and add `--no-report` to skip the report. See `auto-disco-ls submit --help` for
time and memory limits.

## Writing a study

The simplest way to create your own experiment is to copy `examples/least_squares_tiny/` and edit it.
For a real search, start from [`configs/config_large.yaml`](examples/least_squares_tiny/configs/config_large.yaml)
rather than the Quickstart's small config:

| file | what it is |
|---|---|
| `initial_program.py` | the initial program; the LLM evolves `solve(A, b, eps, iter_budget)` inside its `EVOLVE-BLOCK` |
| `anchor.py` | the anchor: a frozen copy of the initial program; every score is relative to it. The default is sketch-and-precondition: an OSNAP sparse sketch followed by preconditioned LSQR |
| `program_run.py` | the hidden harness that times and grades each program |
| `evaluate.py` | turns the timings into the search's score |
| `configs/config_small.yaml` | the Quickstart's settings and the LLM's task prompt; every key is commented |
| `configs/config_large.yaml` | paper-scale search settings (five-model LLM ensemble, 201 generations, $20 budget); start from this for a real experiment |
| `prep.sh` | builds the training and test bundles |

Any config key can be overridden with `--set key=value`. Bundles are built with
`python -m autodiscols.data_generator` (see `--help`); give the training and test bundles different `--seed` ranges.

### Baselines

The report times the champion against the baselines listed in `pipeline.report.baselines`; include any
subset of the names below, plus the study's anchor under its `anchor_name` (`sketch_lsqr` in the example):

```yaml
pipeline:
  report:
    baselines: [sketch_lsqr, sparse_lsqr, qr_gels]
```

or for a single run: `--set 'pipeline.report.baselines=[qr_gels]'`. `plan` checks the names.

| name | in the paper | algorithm |
|---|---|---|
| `sparse_lsqr` | LSQRsparse | OSNAP sparse sketch (`d = 3n`, 8 nonzeros per column) + preconditioned LSQR |
| `blendenpik_warm` | Blendenpik | randomized DCT sketch (`d = 2n`) + preconditioned LSQR, warm-started |
| `normal_chol` | Cholesky | normal equations + Cholesky |
| `qr_gels` | QR | Householder QR (LAPACK `gels`); similar to the default `scipy.linalg.lstsq`, but that uses SVD, which is slower |

Including the anchor adds a `self-check` line to the report: the anchor timed against a copy of itself,
which should read close to 1.0.

## Your own task

To discover an algorithm for your own problems, point the config at your matrices and write your own prompt.
Prep is then not needed, and report is optional:

```yaml
pipeline:
  bundles:
    train: /path/to/my_matrices        # a folder of .npy, .npz or .mtx files, or a single file
    # test: /path/to/held_out          # optional; without it there is no report phase
  task_file: task.md                   # the LLM's prompt, replacing evolution.task_sys_msg
```

- An `.npz` file holds `A` and optionally `b`; an `.npy` or Matrix Market `.mtx` file holds `A` alone. A
  matrix without `b` gets a random one with a known optimal residual. Sparse matrices are stored dense.
- The first command that reads the matrices imports them into `data/imported/` and computes each `r*`.
- The test set must not share any matrix with the training set.

Then run `plan` and `discover` as usual; `all` and `submit` skip the report when there is no test set.

## Outputs

Everything is written inside the study folder:

| path | contents |
|---|---|
| `results/<id>/discover_<timestamp>/` | the ShinkaEvolve run |
| `champions/<id>/champion.py` | the best program found, with `discover.json` (score and API spend) |
| `champions/<id>/report_*.{json,csv,png}` | runtimes, accuracy and speedups with confidence intervals |

## License

Released under the [Apache License 2.0](LICENSE).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{pirazzini2026discovering,
  title   = {Discovering Practical Algorithms for Least Squares using Language Models},
  author  = {Pirazzini, Marco and Lange, Robert Tjarko},
  journal = {arXiv preprint arXiv:2611.40024},
  year    = {2026}
}
```
