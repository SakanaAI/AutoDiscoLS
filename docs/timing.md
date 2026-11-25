# Measurement protocol

How AutoDiscoLS turns "is this program fast?" into a number, and why.

## Two phases

| | discover | report |
|---|---|---|
| data | the training bundle | the test bundle, never seen by the search |
| machine | shared: several evaluations may run at once | idle: a whole node on SLURM, one program at a time |
| result | a score per candidate, relative to the anchor | runtimes and speedups with confidence intervals |

The champion is the best of many noisy scores, so its in-search score is optimistic. Re-timing it on
unseen instances gives an honest number.

## Timing a program

- **Paired with the anchor.** In the search, each candidate is timed right after the anchor on the same
  matrix, and scored by the ratio of the two. Anything slowing the machine down at that moment slows
  both, so it cancels.
- **Same starting state.** Each measurement starts with a short untimed run of the anchor, which puts
  the machine in the same state, so no program benefits from what ran before it.
- **Same randomness.** The random seed is reset before each timed call, so programs that sketch draw the
  same random numbers.
- **No peeking.** The optimal residual `r*` is used only to grade an answer after it is returned.
  Deciding when to stop iterating is part of what the search must learn.
- **One thread.** BLAS runs on a single thread in every timed process. Parallelism comes from running
  several processes, and the thread count would otherwise change which algorithm is fastest.

## Combining measurements

- **Median over repeats.** Repeats measure the same problem twice, so their spread is noise. The median
  removes it; the minimum would just pick the luckiest run.
- **Mean over matrices.** Different matrices are genuinely different problems. A median would hide a
  program that is fast on easy matrices and very slow on hard ones.
- **Geometric mean for speedups,** so that "twice as fast" and "twice as slow" balance out.

## The search's score

```
  f     = -(1/K) Σ_i log2( median_r t(i,r) / t_anchor(i,r) )    higher is faster; the anchor scores 0
  score = max(f, TAU)                                 if all K instances are solved      (TAU = -5)
        = TAU - (unsolved) + sigmoid(f on the solved ones)   otherwise
```

An instance is solved when every repeat is accurate enough, and a run more than 10× slower than its own
anchor counts as a failure. Programs that miss instances score below `TAU`, one step per missed
instance: solving one more instance always beats being faster, and programs with the same number of
misses are still ranked by speed.

## The report

The champion and the baselines are timed one after another on each test matrix, each matrix in a fresh
process. A program that fails the accuracy check is left out of the ranking rather than counted as slow.
An optional time limit (`pipeline.report.timeout_s`) stops a program that runs too long, and excludes it
from the rest of the report.

**The self-check.** When the anchor is listed among the baselines, it is timed against a copy of itself.
That ratio should be about 1.0; if not, something in the setup is off and the other numbers should not be
trusted.

## Reproducibility

Each report records the machine and software it ran on, and a fingerprint of the evaluation (the config
and the study's files). On a laptop, close other applications before a report: unlike a cluster node, it
cannot be reserved.
