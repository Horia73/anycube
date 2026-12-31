# Does the 43-move 4×4 result require AnyCube demonstrations?

[128 paired solves](direct444-synthetic.tsv) · [Earlier opening study](direct444-opening.md) · [5×5 follow-up](direct555.md)

A synthetic opening guide achieved **43.8203 OBTM** on 128 uniform
development positions. The original guide, trained with native examples,
reproduced its **43.8516** mean on the same positions. Each solver found
128 complete solutions. In this experiment a generated-only training set
was sufficient to reach the observed performance range.

| Opening training | Mean | Shortest | Longest | Mean s | p95 s |
|---|---:|---:|---:|---:|---:|
| Synthetic walks | 43.8203 | 39 | 49 | 1.049 | 1.151 |
| Walks and 3,528 real inputs | 43.8516 | 39 | 50 | 1.050 | 1.148 |

The guide with demonstrations won on 24 inputs, tied on 81 and lost on
23. Adding examples saved **−0.0313 moves** with a paired 95% bootstrap
interval of **−0.250 to +0.180**. Four moves separate the two sums across
all 128 positions. The interval quantifies input variation for these
checkpoints. It cannot establish equivalence across training seeds.
The native solver averaged 40.2813 and the earlier hybrid averaged
38.3594 on the same inputs.

## What was held constant

Both opening networks had 5,393,693 parameters and seed 713629. Each
ran 65,536 updates with batches of 8,192. The new guide used generated
walks for every training example and suffix. Known paths were used to
measure validation agreement at fixed intervals. The stopping step was
fixed. The original guide used native suffixes and replayed selected
decisions from the 3,528 real inputs. The guide with demonstrations
was reused from the original experiment. Both guides hand off to
the [same 11.1M full-state model](direct444-pair.md), trained on walks.

The solver searches the full state with a beam of 131,072. It uses
the guide for 15 turns and blends into the second model up to turn 25.
It allows three wide quarter turns after turn 18. An exact lookup can
complete up to eight moves. The search has no required reduction or
separate 3×3 solver. Its neural estimates, pruning and exact lookup all
contribute to the result. A single greedy neural rollout would be a
different algorithm.

We interleaved the two modes per cube on the same A100 PCIe. The 5 s
per-attempt and 76-turn limits were unchanged. Timings exclude startup.
We checked the checkpoint and input digests, the physical wide-turn
constraint and every solution in Python. The Rust verifier independently
replayed 512 words including the native and hybrid references.

## Reproduction

The local `Cube-Research.zip` contains the training and benchmark
inputs, weights, validation log and raw paired output in `control4/`
and `logs/`. The following commands run from the extracted `control4/`
with the repository's `ml/direct444` on `PYTHONPATH` and CUDA available.
Training writes to a new file to preserve the measured checkpoint.
The benchmark reads the archived weights.

```sh
python -m opening --synthetic --steps 65536 --batch 8192 --every 4096 --out replica.npz
python -m opening_bench --modes synthetic25 extended --width 131072 --limit 76 --out replica.jsonl
```

The audit is part of [five_report.py](../ml/direct444/five_report.py).
The data columns `synthetic25` and `extended` identify the two guides.
