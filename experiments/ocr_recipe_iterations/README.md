# OCR fine-tuning recipe iterations (LLM + verifier)

> **Outdated harness (2026-12-02, user decision).** New experiments, recipe screens and
> acceptance decisions run on the method-agnostic benchmark `/mnt/ssd/kartik/manuscript_benchmark`
> (see "Evaluation: manuscript_benchmark" in `AGENTS.md`). This document and its results are
> kept as the historical record (the accepted recipes stay in `OCR_RECIPE_REVISIONS`; the GUI runs `improved_recipe_6`); do not start new iterations on this harness.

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
| 4 | `improved_recipe_4` | 360 iterations, the step's result is the mean of the second half's iterates; predictions use half of the newest update | `iteration_4/README.md` |
| 5 | `improved_recipe_5` | random geometric variants of most training draws; every corrected line replayed (newest page half the draws); predictions decoded with a character language model of the corrected text | `iteration_5/README.md` |
| 6 | `improved_recipe_6` | each augmented draw also gets a small random grid distortion; a step trains 10 iterations per previously corrected line (360 to 2880) | `iteration_6/README.md` |
| 7 | `improved_recipe_7` (accepted; not yet applied or rerun for the paper: `iteration_7/recipe_7.patch`) | each step also trains on the 26 most confident long lines of the next 10 not-yet-corrected pages, labelled with the tool's own transcription; the decoder's LM no longer repeats the character prior (PMI fusion); training labels keep their case | `iteration_7/README.md` |

What each recipe changed, why, what it costs and what it gained, in plain words and with
every setting: `RECIPES.md`.

The iterations were concluded at 09:30 on 2026-10-28 (user decision): iteration 8 was
started and stopped before any result, and its files were removed; recipe 7 was then left
for later. Figure 3 ends with recipe 6, which the
user also made the GUI's OCR recipe (`PRODUCTION.md`, "OCR runtime recipe").

**Spaces (2026-11-13).** Iterations 1-7 and every frozen bundle were run with decoders
that dropped every space: greedy decoding, `char_lm_beam`, and this harness's `char_lm`
knob (`iteration_5/char_lm.py`). All three now keep spaces (`PRODUCTION.md`, "Both
decoders keep spaces"), so new manuscripts that divide words are read with spaces. The
metrics are unchanged. The five paper manuscripts' ground truth has few spaces inside
lines (0.03-0.2% of characters; `dense_layout` 1.4%, `circular_layout` 3.1%). On the
untuned model, keeping spaces moved line CER by at most 0.0006 on the other three and
lowered it on dense (greedy 0.250 -> 0.248, LM 0.240 -> 0.236) and circular (0.411 ->
0.407, 0.377 -> 0.369). Reruns will therefore not reproduce the frozen numbers exactly.
`iteration_7/recipe_7.patch` was rebased onto the change (context lines only).
The latest recipe (CRAFT + GNN + OCR recipe 6) was rerun with the new decoders. On the same
fine-tuned models, keeping spaces lowered pooled Page CER by 0.0015-0.0029 and TextEdit by up
to 0.0010; the gain is all on circular and dense. Details:
`../craft_recipe_iterations/expA/SPACES_RERUN.md`.

Full settings of each recipe (cumulative):

| Recipe | `freeze_batchnorm` | `update_retention` | `num_iter` | `lr` | step result (`sibling_checkpoint_strategy`) | `serve_retention` | history replayed | `augmentation_policy` | `decoder` |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| `current_recipe` | False | 1.0 | 60 | 0.2 | `best_norm_ed` | None | 10 lines | none | greedy |
| `improved_recipe_1` | **True** | **0.75** | 60 | 0.2 | `best_norm_ed` | None | 10 lines | none | greedy |
| `improved_recipe_2` | True | 0.75 | **180** | 0.2 | `best_norm_ed` | None | 10 lines | none | greedy |
| `improved_recipe_3` | True | 0.75 | 180 | **0.4** | `best_norm_ed` | None | 10 lines | none | greedy |
| `improved_recipe_4` | True | 0.75 | **360** | 0.4 | **`iterate_average`** (from 50%) | **0.5** | 10 lines | none | greedy |
| `improved_recipe_5` | True | 0.75 | 360 | 0.4 | `iterate_average` (from 50%) | 0.5 | **all** (`replay_all_history`; newest page `newest_page_share` 0.5) | **`random_affine`** | **`char_lm_beam`** |
| `improved_recipe_6` | True | 0.75 | **360, or 10 per history line up to 2880** (`num_iter_per_history_line`, `max_num_iter`) | 0.4 | `iterate_average` (from 50%) | 0.5 | all (newest page 0.5) | **`random_affine_warp`** | `char_lm_beam` |

Bold marks what each recipe changed (recipe 5 also skips the validation pass,
`validate_at_checks: False`, which only its iterate average used). Everything else is the
same in all seven (the GUI runtime recipe: Adadelta, batch size 1, `batch_max_pad` width
policy); the code is the source of
truth (`app/recognition/active_learning_recipe.py`, `OCR_RECIPE_REVISIONS`, applied on top
of `app/ocr_active_learning_runtime._runtime_recipe()`).

## Shared tools

- `run.py --iteration N --variant V --manuscript M [--tag ext24|ladder3] [--depths ...]
  [--seed S]`: replays the harness's OCR fine-tuning ladder (human test layout) for one
  variant of iteration N's base recipe (`BASE_RECIPE_BY_ITERATION`, variants in
  `ITERATION_<N>_VARIANTS`), through the production fine-tuning code. `--variant base`
  scores the untuned model.
- `folds/`: the paper's folds, tracked (`<manuscript>.json`: Experiment A;
  `<manuscript>__ext24.json`: Experiment B). `run.py` uses `__<tag>` when it exists.
- `worker.sh <queue dir> <gpu> <name>`: pops `variant manuscript [args]` lines from
  `<queue dir>/queue.txt` under a lock, logs to `events.log`, retries a failed job once.
- `compare.py --iteration N --tag ext24|ladder3`: every variant against `control`
  (seed-averaged), plus `gate()` for acceptance criterion 2. `summarize.py`,
  `significance.py`: iteration 1's tables and statistics (`significance.paired()` is the
  paired page-clustered bootstrap used throughout).
- Outputs: iteration 1 in `app/tests/logs/ft1_investigation/`; later iterations in
  `app/tests/logs/recipe_iterations/iteration_<n>/` (untracked run outputs; the
  write-ups here carry the numbers).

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

### Acceptance gate from iteration 8 on: TextEdit and Page CER (user decision, 2026-11-13)

Iterations 1-7 were screened and accepted on Page CER alone (`run.py` computed no
TextEdit). From iteration 8 on, both acceptance metrics are part of every step: screening,
guard and gate. This supersedes the Page-CER-only wording above. Write it into each
iteration's README before any result.

- **Metrics.** `run.py` writes both to `per_page.csv` and `summary.json`:
  - Page CER (`micro_page_cer`);
  - TextEdit (`textedit_all_page_avg`, the harness's headline: mean of per-page ratios over
    the test-page slots);
  - Devanagari-relaxed TextEdit, as a diagnostic.
- **Why both.** Upstream TextEdit's `clean_string` deletes vowel signs, virama, anusvara,
  visarga and danda (`METRICS.md`), which are 41-43% of the ground-truth characters on
  `mahavakyartha` and `dvadasha`. A change that only fixes or breaks those marks is
  invisible to TextEdit. Page CER sees every character, in reading order.
- **Screening.** Report the change in both metrics from `control`. A candidate goes on only
  if it is lower on both at every screened depth.
- **Guard.** For each metric: pooled, not worse than `control` by more than 0.002 at any
  depth, and no manuscript worse than its untuned model at any depth.
- **Gate.** All of the following must hold:
  - **Criterion 1:** lower on both metrics at every screened depth, averaged over the 3
    seeds. `compare.py` prints both tables and the variants that pass.
  - **Criterion 2:** the paired page-clustered bootstrap interval lies below 0 for both
    metrics. Run `compare.gate_both(root, "<variant>", "control", "ext24", (1, 2, 3, 4, 8))`;
    its `passes` must be true.
  - **Criteria 3 and 4** as above.
- **References from before 2026-11-13** have no TextEdit. The `control` of iteration 8 must
  be rerun with the current `run.py`, not linked to iteration 7's outputs (step 3 of the
  runbook). Their app/tests/logs outputs were removed on 2026-11-11 anyway.
- **Retroactive check.** The paper runs give no reason to doubt the recipes accepted on
  Page CER alone. Figure 3's runs (Experiment B, `joint`) lowered TextEdit at every depth
  from 1 to 24 pages for recipes 1-6. The one exception is recipe 6 at 8 pages, a tie
  (+0.0001).

**Then**, for an accepted recipe: production implementation with unit tests, an
equivalence smoke against `run.py`, and the Experiment A and B joint runs through the
harness (`scripts/run_improved_recipe_october.sh`), collected into
`results/oct2026_improved_recipe_2/` and rendered (Figures 1-2 from it, Figure 3 gaining
its curve).

## Runbook: running iteration N (written 2026-10-27, after iteration 3)

State after iteration 3: newest accepted recipe `improved_recipe_3`; its paper bundle is
`experiments/downstream_ocr/results/oct2026_improved_recipe_3/`. The GUI's default OCR
recipe is still the original one (adopting a recipe in production is the user's decision).

1. **Write the iteration's README first**: `iteration_<N>/README.md` with the diagnosis
   and the candidate table (variant, change, why), before any result.
2. **Define the variants** in `run.py`: `ITERATION_<N>_BASE = "improved_recipe_<N-1>"`,
   `ITERATION_<N>_VARIANTS = {"control": {}, ...}` (knobs: `history_lines`, `epochs` +
   `max_iter`, `num_iter`, `batch_size`, `augmentation`, `retention`, `lr`; add a knob in
   `recipe_kwargs` if a new recipe field is needed), and register both in
   `VARIANTS_BY_ITERATION` and `BASE_RECIPE_BY_ITERATION`. Write `run.py` atomically
   (temp file + `os.replace`) if workers are running: every job re-reads it.
3. **Reuse the reference.** `control` of iteration N is the accepted variant of iteration
   N-1, so link instead of rerunning (iteration 3 example; for N = 4 the accepted variant is
   `iteration_3/lr04`):

       I=app/tests/logs/recipe_iterations; mkdir -p $I/iteration_4/_queue
       ln -sfn ../iteration_2/base $I/iteration_4/base
       for s in "" __s2222 __s3333; do ln -sfn ../iteration_3/lr04$s $I/iteration_4/control$s; done

   (Only valid if the new base recipe equals that variant exactly; check the knobs.)
4. **Screen** (Experiment B folds, one seed), one queue line per variant, then start
   workers, at most 3 per free GPU:

       Q=app/tests/logs/recipe_iterations/iteration_4/_queue
       echo "<variant> dvadasha_mahavakyartha_vicara --iteration 4 --depths 1 2 3 4 8 --tag ext24" >> $Q/queue.txt
       tmux new-session -d -s it4_g0a "bash experiments/ocr_recipe_iterations/worker.sh $Q 0 g0a; exec bash"
       python experiments/ocr_recipe_iterations/compare.py --iteration 4 --tag ext24

5. **Finalists** (better at every depth): add `--seed 2222` and `--seed 3333` runs on ext24,
   and the guard (`<variant> <manuscript> --iteration 4 --depths 1 2 3 --tag ladder3` for
   all five manuscripts). Gate: `compare.gate_both(root, "<variant>", "control", "ext24",
   (1, 2, 3, 4, 8))` (Page CER and TextEdit; before 2026-11-13 `compare.gate`, Page CER
   only); guard: `compare.py --tag ladder3` (pooled change, and worst-vs-untuned < 0, for
   both metrics).
6. **Accept** (all four criteria above; the largest seed-averaged gain wins ties), then edit:
   - `app/recognition/active_learning_recipe.py`: `OCR_RECIPE_REVISIONS["improved_recipe_<N>"]`,
     cumulative (every field changed from the runtime recipe), with a comment;
   - `app/tests/test_ocr_recipe_revisions_unit.py`: a test that it differs from
     recipe N-1 in exactly the intended fields;
   - `experiments/downstream_ocr/scripts/collect_oct2026_results.py`: add N to the
     `for _n in (2, 3)` loop;
   - `experiments/downstream_ocr/scripts/oct2026_outputs.py`: append to `RECIPE_BUNDLES`
     and add the caption text to `RECIPE_CHANGES` (extend `_WORDS_ITER` past 4);
   - `.gitignore`: `!experiments/downstream_ocr/results/oct2026_improved_recipe_<N>/`.
   Run the unit tests (`python -m unittest app/tests/test_ocr_recipe_revisions_unit.py`;
   `python -m unittest discover -s experiments/downstream_ocr/tests -t .`).
7. **Equivalence smoke** through the harness (one fold, one page; compare with the
   finalist's three seeds on fold 1, depth 1):

       python -m experiments.downstream_ocr.cli run-methods \
         --manuscript-root app/input_manuscripts/dvadasha_mahavakyartha_vicara \
         --output-root app/tests/logs/_smoke_improved<N>_dvadasha_ext24_fold1 --train-size 24 \
         --fold-id fold_1 --method-id annotation_tool_gt_layout --method-id annotation_tool_gt_layout_ft_1 \
         --no-gnn-finetuning --ocr-recipe improved_recipe_<N> \
         --gnn-finetuning-config experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml

8. **Paper runs** (about 3.5-5 h each, one per GPU, nothing else on those GPUs), and the
   orchestrator, run from a read-only copy so edits cannot derail it:

       RECIPE=improved_recipe_<N> GPU_A=0 GPU_B=1 bash experiments/downstream_ocr/scripts/run_improved_recipe_october.sh
       F=app/tests/logs/_launch/improved_recipe_<N>_orchestrate.running.sh
       cp experiments/downstream_ocr/scripts/improved_recipe_orchestrate.sh $F; chmod a-w $F
       tmux new-session -d -s oct2026_improved<N>_orchestrate "RECIPE=improved_recipe_<N> GPU=0 bash $F 2>&1 | tee -a app/tests/logs/_launch/improved_recipe_<N>_orchestrate.log; exec bash"

   It collects `results/oct2026_improved_recipe_<N>/` and re-renders Figures 1-3 and
   Tables 1-4 (the renderer uses only collected bundles, newest last).
9. **Record**: results in `iteration_<N>/README.md` and the table at the top of this file;
   run-record rows in `experiments/downstream_ocr/OCTOBER_2026_RUN.md`; check Figure 3
   visually (compile the outputs, e.g. with `pgfplots, subcaption, multirow, booktabs,
   graphicx, makecell`). The `claude` account has no git identity: the user commits.

**Operating rules learned so far**

- Run every long job (search workers, paper runs, orchestrators, VLM acquisition) in its
  own detached tmux session, logging to a file, so nothing depends on the interactive
  session staying open. Close a session once its job has finished and its log is written.
- Use the GPUs that are free, as many as possible. The machine's three cards are shared
  with other users and projects, so check `nvidia-smi` (utilisation, memory, and the owners
  of `--query-compute-apps` processes) immediately before launching. Treat a card as free
  only when it has near-zero use and no one else's process. Use every free card, but never
  take one someone else is using.
- Never edit `app/recognition` while sweep workers run (each job imports it at start);
  develop in a scratch copy and apply after the sweep.
- Keep search jobs off GPUs that run paper runs: a search job's inference once peaked at
  33 GB and crashed a neighbour with CUDA out-of-memory.
- Three workers on one GPU roughly triple each job's wall time; 180-iteration screening of
  six variants on one GPU took 3 h.
- Single-run, single-manuscript differences under ~0.005 Page CER are within run-to-run
  noise; decide on seed-averaged and pooled numbers.

**Evidence for iteration 4** (where to look next; none of this is a result of iteration 4)

- Done and no longer helping on top of recipe 3's predecessors: more iterations
  (`iter240` on recipe 2: no gain), batch size 4 (worse), 30 history lines (mixed),
  augmentation (worse on recipe 1).
- Partially promising: replaying all history (`histall`) helped at 8 pages in iterations
  2 and 3 but costs 5-7x the time; a budget-matched version (e.g. all history, fewer
  iterations per line) is untested. `ret060` helped early depths in iterations 2 and 3.
- Recipe 3's weak spot: on `mahavakyartha`, the lowest-error manuscript, it is slightly
  behind recipe 2 at 1-2 pages (larger learning rate). A rule that does not depend on the
  manuscript (e.g. a learning-rate warm-up over the first pages, or retention that grows
  with the number of corrected pages) could address it.
- Untried: re-estimating BatchNorm statistics on the corrected lines before freezing
  (freezing helped low-error manuscripts but cost `dense_layout` at 1 page in iteration 1);
  learning-rate schedules within a step; the line-crop and width policies at inference.
- GNN changes do not show in Figure 3 (`dvadasha`'s layout gap is 0.002 Page CER) but would
  help `dense_layout` and `circular_layout` (layout gaps 0.06 and 0.13 at 3 pages); the
  user allowed any part of the image-to-PAGE-XML pipeline to change.
