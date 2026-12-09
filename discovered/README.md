# Discovered programs

The algorithms discovered by AutoDiscoLS for the tasks in the paper. Each file is the evolved block of
the best program from one discovery run, copied verbatim, including the comments the LLMs wrote. The
harness code that follows the block in a run is left out, as in the paper's listings. Every file
defines one function, `solve(A, b, eps, iter_budget)`, and needs only numpy and scipy.

## Tasks

All synthetic tasks use dense instances `A = U Σ Vᵀ` with `||A||₂ = ||b||₂ = 1`, singular values decaying
geometrically from 1 to `1/κ`, and optimal residual `r* = 0.01` (paper, Section 4). A program must reach
the accuracy target `||Ax - b|| <= (1 + ε) r*` on every training instance in each of 3 repeats. Every run
started from the same initial program: an OSNAP sketch (`d = 3n`, 8 nonzeros per column), a QR
preconditioner and LSQR (paper, Listing 2), with the task prompt of the paper's Listing 1. Neither is
shipped here; the example study's initial program follows the same OSNAP + QR + LSQR recipe, and its
prompt is a simpler variant.

| folder | paper | task |
|---|---|---|
| [`grid/`](grid/) | Fig. 3 | one task per size `m x n` ∈ {20000x1000, 20000x2000, 30000x2000} and condition number κ ∈ {1e2, 1e6, 1e10}, at ε = 1e-4 |
| [`accuracy/`](accuracy/) | Fig. 1 | 20000x2000, κ = 1e6, one task per accuracy target ε ∈ {1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10} |
| [`susy/`](susy/) | Table 1 | Gaussian-kernel least squares on the SUSY dataset with 2000 features, at ε = 1e-4 and ε = 1e-12; trained on blocks of 100,000 rows, tested on blocks of 1,000,000 rows, with `r*` from a QR solve |
| [`mixed/`](mixed/) | Fig. 5, App. J | `mixture.py`: training instances split evenly between (20000x1000, κ = 1e10) and (30000x2000, κ = 1e2), at ε = 1e-4. `mixture_high_coherence.py`: the 30000x2000, κ = 1e10 task with 2 of its training matrices replaced by high-coherence ones (App. J, Table 6) |

Files are named after their task, for example `grid/30000x2000_cond1e6.py` or
`accuracy/eps1e-6.py`. The programs analysed in the paper's appendix are:

| paper | file |
|---|---|
| Fig. 2, Fig. 14, Listing 6 | `grid/30000x2000_cond1e6.py` |
| Fig. 4, Fig. 11, Listing 3 | `grid/30000x2000_cond1e10.py` |
| Fig. 12, Listing 4 | `grid/20000x1000_cond1e6.py` |
| Fig. 13, Listing 5 | `grid/20000x2000_cond1e6.py` |
| Fig. 15 | `susy/eps1e-4.py`, `susy/eps1e-12.py` |

A discovered program is tuned to the instances and the machine it was discovered on (paper, App. A). It
carries no guarantee beyond the instances it was tested on, so inspect it before relying on it.

All programs were discovered and tested on x86-64 Linux with OpenBLAS. The two κ = 1e2 programs,
`grid/20000x2000_cond1e2.py` and `grid/30000x2000_cond1e2.py`, solve the normal equations in float32 and
skip iterative refinement when their condition-number estimate is low, so they depend on how accurately
the BLAS sums float32 products. With Apple's Accelerate (numpy's default BLAS on Apple Silicon) they miss
ε = 1e-4 on their own task (`||Ax - b|| / r* - 1` around 2e-3 to 4e-3), where OpenBLAS gives about 3e-5.

## ShinkaEvolve configuration

Every run used the paper's base configuration (Table 2), shown here as the blocks of an AutoDiscoLS
config. Keys not listed keep ShinkaEvolve's defaults.

```yaml
pipeline:
  total_budget_usd: 20.0                 # ShinkaEvolve's max_api_costs
evaluation:
  repeats: 3                             # R: runs per training instance
job:
  numeric_threads_per_job: 1
evolution:
  num_generations: 201                   # 200 proposals plus the initial program
  llm_models: ["gpt-5.3-codex", "gpt-5.6-terra", "gpt-5.6-sol", "gemini-3.5-flash", "gemini-3.1-pro-preview"]
  llm_kwargs: {"reasoning_efforts": ["low", "medium", "high"], "max_tokens": 64000}
  novelty_llm_models: ["gpt-5.6-luna"]
  code_embed_sim_threshold: 0.92
database:
  num_islands: 4
  enable_dynamic_islands: true
  stagnation_threshold: 50
  migration_rate: 0.1
  migration_interval: 40
  archive_size: 80
  archive_selection_strategy: crowding
  num_archive_inspirations: 4
  num_top_k_inspirations: 2
  parent_selection_lambda: 3.0
concurrency:
  max_proposal_jobs: 12
  max_evaluation_jobs: 6
  max_db_workers: 1
```

## Using a program

To time a discovered program against the baselines on your own study's test bundle:

```bash
auto-disco-ls report --config <study>/configs/config.yaml \
    --champion discovered/grid/30000x2000_cond1e6.py
```

To start a new discovery from one, use it as a study's initial program, followed by the fixed tail of
[`examples/least_squares_tiny/initial_program.py`](../examples/least_squares_tiny/initial_program.py)
(everything after `# EVOLVE-BLOCK-END`).
