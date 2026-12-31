# When should a 6×6 search commit to the second colour axis?

[The 64 original walks](palettes6.tsv) · [32 directly sampled cubes](palettes6-direct.tsv) · [Earlier joint model](neural-refine.md) · [How soon is too soon to stop wide turns?](obtm-deadlines.md)

An idea from a Claude Opus 5.6 code review was to give the first two
specialists just the three colour choices they can distinguish. This
saved **1.14 moves** on two existing sets of walks at the same beam
width. On a new set of 32 legal positions the estimated saving fell to
**0.59** and its confidence interval includes zero. Against normal AnyCube
the new variant saved **3.22** moves on the new sample.

## Experiment

For an even cube any opposite colour pair can play the role of R/L.
The first two models (`l` and `a`) observe only membership in that pair.
The original search gives each of six spatial frames six colour choices
at the root. Two of those six choices are equivalent to the models for
each choice of R/L. Before solving the innermost pieces at `t`, the
search also tries four proper rotations preserving all three colour axes.

We reran both 32-case sets at width 131,072 with up to 4,096 survivors
per boundary, the same specialist weights and four retries on failure.
All arms used the same GPU within each sample, an A100 SXM4 for original
and an A100 PCIe for fresh. Both sets were already used in development.
The ordinary arm was rerun for a hardware-matched comparison. Its first
mean changed by 0.094 from the earlier RTX 4090 result.

* **Observe** keeps those six colour choices at the root and records
  how many full states differ after identifying proper colour rotations
  preserving the R/L axis. Spatial coordinates remain fixed.
* **Expand** starts identically, then gives every survivor two choices
  before `u`, identity and a proper quarter turn around R/L. It tests
  adding another chance to choose the axis. Counts and shortest costs at
  the first boundary matched the ordinary arm on every case.
* **Factor** starts with three choices and makes that same two-way
  decision just before `u`. All three arms try the four final rotations.
  The product 3 × 2 × 4 covers every proper colour rotation. Recolouring
  preserves both wing signs. The goal recomputes paired-edge and corner
  parity from the actual stickers. We test every rotation and replay
  each completed answer on the original cube.

| Input | Observe | Expand | Factor | Factor shorter / tied / longer vs observe |
|---|---:|---:|---:|---:|
| Original 32 | 106.781 | 106.469 | 105.469 | 15 / 6 / 11 |
| Fresh 32 | 106.250 | 105.813 | 105.281 | 16 / 6 / 10 |
| Both sets | 106.516 | 106.141 | 105.375 | 31 / 12 / 21 |

After the first two stages the ordinary search retained 1,519.58
distinct colour classes on average. 1,514.31 already offered both
choices for U/D. Factoring increased the distinct count to 2,637.02
before the two-way split. The minimum cumulative cost **in the pool**
after the joint stage was 55.17 for observe and 54.33 for factor. A
winning complete path can come from another member of that pool.
Mean times including the diagnostic were 2.201, 2.224 and 2.225 seconds
per solve respectively after loading. The paired 95% bootstrap interval
for factor minus observe was [−1.95, −0.38]. Expand minus observe gave
[−0.97, +0.16]. These are exploratory comparisons on the same positions.

## Test on unseen positions

We selected factor for a new comparison with observe and AnyCube normal.
We uniformly sampled legal coloured pieces directly, with seed 979091849.
No test position matched any of the 64 walks or another test input up to
a spatial rotation and a proper colour rotation. The networks received
only the stickers. There was no selection between attempts or fallback.
The two neural searches ran on the same A100 PCIe.

| Method | Solved | Mean OBTM | Mean search seconds | Shorter / tied / longer vs AnyCube |
|---|---:|---:|---:|---:|
| AnyCube normal, CPU | 32/32 | 108.688 | 5.804 | — |
| Observe | 32/32 | 106.063 | 2.243 | 24 / 2 / 6 |
| Factor | 32/32 | **105.469** | 2.306 | 26 / 1 / 5 |

Factor beat observe on 14 cases, tied eight and lost ten.
Its mean difference was −0.594 [−1.78, +0.69] against observe
and −3.219 [−4.44, −2.00] against AnyCube. Intervals use seed 42
and 10,000 paired resamples of whole cubes. CPU and GPU timings exclude
setup. These times were obtained on different hardware.
Python and Rust each verified all 192 answers on walks and all 96 on
directly sampled states.

## Reproduction

From the extracted research archive, after verifying the file manifest,
run the following commands. The native binary comes from this repository.

```sh
python code/n_palette_report.py . palettes-replay.tsv --verify /path/to/anycube
python code/n_palette_uniform.py . palettes-direct-replay.tsv --verify /path/to/anycube
python code/n_uniform.py reproduction --size 6 --seed 979091849 --count 32
```

For inference the optional variant is `--variant axes,joint,factor`.
The original search remains available with `--variant axes,joint`.
The diagnostic variants support size six. They leave the trained
parameters unchanged.
