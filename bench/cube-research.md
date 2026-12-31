# Can learned subgoals generalize to larger permutation puzzles?

[Direct and staged experiments](direct555.md) · [Cross-size ranking](endpoint-transfer.md)

## A testable claim

A useful result would be a training procedure that learns from small
instances, then improves solution quality on systematically larger
instances under a fixed search budget. The important measurement is the
advantage over a strong classical solver **at the new sizes**, with
comparable clocks and memory. Shorter paths on one familiar benchmark
would establish a much narrower claim.

The [NeurIPS 2025 paper by Chervov and colleagues](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html)
already applies a learned distance and beam search to both 4×4 and 5×5.
Its [large-cube results](https://arxiv.org/pdf/2502.13266) use the
Santa challenge and a different move metric, UQTM. A ranking would
require matching the moves, scoring conventions, starting positions and
available computation. [DeepCubeA](https://www.nature.com/articles/s42256-019-0070-z)
is an earlier example of learning from reverse moves across puzzles,
published in *Nature Machine Intelligence*.

Our experiments support three limited observations.

* A 4×4 opening model trained on generated walks can match the observed
  performance of one trained with additional native trajectories.
* For 5×5, the first unrestricted search failed on the hard set. The staged
  method solves those inputs using generated walks and hand-designed
  subgoals. Several experimental factors change together between these
  methods. A causal estimate of the value of the subgoals requires more
  controls.
* Reusing a learned score for a shared terminal problem works technically on
  cubes up to size 20 in our tests. We have already observed a reversal in
  the effect of this score when moving to earlier wing decisions.

## A stronger experiment

1. **Represent pieces and legal actions explicitly.** Use shared parameters
   on centre orbits, edge orbits, corners and moves. An edge in the model
   connects a move to the pieces it permutes. Include orientation,
   compatibility with neighbouring orbits and the parity constraints
   needed to finish. Pool over equivalent colours and frames. Predict
   one score per legal action and the remaining number of moves.
2. **Train for the total length.** Generate backwards walks inside valid
   subproblems. Where tractable, replace the walk length with exact
   distances or bounds. For a sampled pair of partial solutions from the
   same input, complete each with the same budget. Learn which one has
   the lower total cost. Keep failed completions as censored observations
   and report their frequency. A short local decision can be expensive in
   the next orbit.
3. **Separate scales before training.** Fit on 4 and 5, tune on a fixed
   development set and evaluate frozen weights on newly generated 6–10.
   Keep the pilot positions out of the confirmation set. Use uniform legal
   positions where a validated sampler exists, plus separate long-walk
   sets. Report the generator and test for dependence on walk length.
   Hold out whole roots, inverses when defined, rotations and derived
   trajectories. Use at least three independent training seeds. Choose
   sample size from paired pilot variability and a declared minimum effect.
4. **Account for all search costs.** Compare native fast, normal and full
   where available, a length-only beam, exact intermediate distances,
   a network trained per size and the transferred network. Match time
   budgets on the same host, then match expanded nodes separately. Include
   initialization, memory, throughput, single-cube latency and the cost of
   producing training labels. Preserve both lossless move traces and
   independent replay. Publish solve rate before any conditional length.
5. **Test generality.** Apply the same training procedure and shared
   action representation to a second family such as sliding tiles or
   token swapping. Vary only the declared state and move interface. An
   instructive negative result would identify when interactions across
   orbits defeat local predictions.

## Publication threshold

[Nature's editorial criteria](https://www.nature.com/nature/for-authors/editorial-criteria-and-processes)
emphasize scientific importance and interest beyond the immediate field.
The current results are a reproducible pilot. A broad claim would need
independent replication, strong matched baselines, convincing transfer
beyond the specific puzzle and a mechanism explaining when it works.
No optimality claim follows from solving all sampled inputs. No manuscript
has been submitted.
