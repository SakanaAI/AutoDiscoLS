"""AutoDiscoLS: LLM-guided discovery of practical least-squares algorithms, measured in real wall-clock time.

A study supplies four files (an initial program, a frozen anchor, a timing harness and an evaluator)
and a config. ShinkaEvolve evolves the initial program against a training bundle of instances, scoring
each candidate by its runtime paired against the co-timed anchor, gated on reaching the target accuracy.
The champion is then re-timed against reference baselines on a held-out test bundle. See the README.
"""
