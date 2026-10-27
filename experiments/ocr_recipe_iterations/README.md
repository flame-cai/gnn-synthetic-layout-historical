# OCR fine-tuning recipe iterations (LLM + verifier)

Each iteration starts from the newest accepted recipe, has an LLM (Claude Code) diagnose
where error remains and propose changes, and lets a fixed verifier, the experiment
harness's own evaluator on fixed folds, decide. An accepted recipe becomes a named
revision in `app/recognition/active_learning_recipe.py` (`OCR_RECIPE_REVISIONS`), is
rerun through the experiment harness, and is appended to Figure 3 of the October 2026
paper outputs (`experiments/downstream_ocr/OCTOBER_2026_RUN.md`, "Improved recipe").

| Iteration | Recipe | Change | Write-up |
| --- | --- | --- | --- |
| 0 | `current_recipe` | the October run's recipe | `OCTOBER_2026_RUN.md` |
| 1 | `improved_recipe_1` | BatchNorm frozen; 75% of each update kept | `iteration_1/README.md` |
| 2 | `improved_recipe_2` | 180 training iterations per page step instead of 60 | `iteration_2/README.md` |
| 3 | `improved_recipe_3` | learning rate 0.4 instead of 0.2 | `iteration_3/README.md` |

## Shared tools

- `run.py`: replays the harness's OCR fine-tuning ladder (human test layout) for one
  variant and manuscript; `--base-recipe` picks the named revision the variant changes.
- `worker.sh`: queue worker. `summarize.py`, `significance.py`: tables and statistics.
- Outputs: iteration 1 in `app/tests/logs/ft1_investigation/`; later iterations in
  `app/tests/logs/recipe_iterations/iteration_<n>/`.

## Protocol for iteration 2 (fixed 2026-10-26, before any iteration-2 result)

Decisions by the user (2026-10-26): anything in the image-to-PAGE-XML pipeline may
change; the goal is better data efficiency, i.e. a lower Figure 3 curve; the verifier is
the paper's own five manuscripts' folds; Figures 1-2 will show the newest recipe; finalists
are verified with 3 training seeds. One recipe for all manuscripts: no rule may depend on
manuscript identity or manuscript-specific measurements.

**Search target and proxy.** Figure 3 plots `dvadasha_mahavakyartha_vicara` on Experiment
B's 24-page folds, layout GNN and OCR fine-tuned, predicted layout. On that manuscript
predicted layout costs 0.002-0.004 Page CER over human layout at every depth (improved
recipe 1), so the curve is set by the recogniser. The search therefore varies the OCR
side and scores OCR fine-tuning with human test layout (`run.py`), which is the joint
curve to within that margin. GNN fine-tuning is not searched: it cannot move Figure 3
visibly.

**Screening** (one seed each): Experiment B folds of `dvadasha`, depths 1, 2, 3, 4, 8.
Score: change in micro Page CER from `improved_recipe_1`, pooled over the 35 test-page
slots, averaged over the five depths. Candidates that beat the reference at every depth
go on.

**Guard** (one seed): Experiment A folds of all five manuscripts, depths 1-3. Pooled
over the five, not worse than `improved_recipe_1` by more than 0.002 Page CER at any
depth; no manuscript worse than its untuned model at any depth.

**Finalists** (3 seeds: `manualSeed` 1111, 2222, 3333, and the matching history-sampling
seed, for both the candidate and `improved_recipe_1`): Experiment B folds, depths 1, 2,
3, 4, 8.

**Acceptance gate** (all must hold):

1. Averaged over the 3 seeds, the candidate's pooled Page CER is lower than
   `improved_recipe_1`'s at every screened depth.
2. Paired page-clustered bootstrap of the seed-averaged difference, averaged over the
   five depths: the 95% interval lies below 0.
3. The guard above holds.
4. Training time per page step at most 3x `improved_recipe_1`'s (the GUI fine-tunes on
   every save).

If no candidate passes, there is no `improved_recipe_2`, the paper runs are not
repeated, and the write-up says so.

**Iteration 3 and later** use the same protocol with the newest accepted recipe as the
base and reference (`control`); the 3x time limit is relative to that base.

**Then**, for an accepted recipe: production implementation with unit tests, an
equivalence smoke against `run.py`, and the Experiment A and B joint runs through the
harness (`scripts/run_improved_recipe_october.sh`), collected into
`results/oct2026_improved_recipe_2/` and rendered (Figures 1-2 from it, Figure 3 gaining
its curve).
