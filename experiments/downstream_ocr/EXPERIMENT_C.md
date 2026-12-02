# Experiment C: CRAFT, GNN and OCR fine-tuned in step

> **Outdated harness (2026-12-02, user decision).** New experiments, recipe screens and
> acceptance decisions run on the method-agnostic benchmark `/mnt/ssd/kartik/manuscript_benchmark`
> (see "Evaluation: manuscript_benchmark" in `AGENTS.md`). This document and its results are
> kept as the historical record; do not start new iterations on this harness.

**Status (2026-11-16).** Revision 2 is finished (75/75 folds) and is the **incumbent baseline**
for recipe iterations: CRAFT `craft_recipe_2`, the canonical GNN recipe, OCR
`improved_recipe_6` and production cropping, `local_polygons_stable_unwrap_v1`, which the
harness keeps (`app/tests/logs/expC_r2/`). Experiment C is to
become the verifier of the LLM + verifier harness (`RESEARCH_HARNESS.md`).
The [autonomous recipe search](#autonomous-recipe-search) runs rounds of candidates on its
own. It picks winners by fixed rules, combines them, and its tools are built.

Code (under `experiments/downstream_ocr/`): `experiment_c.py` (one job = one manuscript, seed
and fold); `scripts/expc_gpu_queue.py` (GPU queue); `scripts/expc_snapshot.py` (frozen code
snapshot); `scripts/expc_checks.py` (checks); `scripts/expc_aggregate.py` (tables and
contrasts); `scripts/expc_figures.py` (figures). Unit tests: `tests/test_experiment_c.py` and
`app/tests/test_text_alphabet_unit.py`. Outputs: `app/tests/logs/<root>/<manuscript>/seed_<s>/<fold>/`.

Contents:
1. [What Experiment C measures](#what-experiment-c-measures)
2. [Autonomous recipe search](#autonomous-recipe-search): the rules, the rounds, the
   compounding questions, the decision log and the prompt
3. [Current baseline: results of revision 2](#current-baseline-results-of-revision-2)
4. [Caveats, open decisions and verifier readiness](#caveats-open-decisions-and-verifier-readiness)
5. [Specification](#specification), fixed 2026-11-14, before any result
6. [Record](#record): the revision-2 audit and run, the coupling 2×2, and revision 1's results
   and run

## What Experiment C measures

The GUI fine-tunes three models while an annotator corrects a manuscript page by page: CRAFT
(characters), the GNN (text lines) and the OCR. Experiment C replays this. After k = 1, 2 or 3
corrected pages (depth k; depth 3 is primary), it reads held-out test pages and scores them
against the ground-truth transcriptions, on TextEdit and Page CER only. It covers 5
manuscripts × 5 folds × 3 seeds.

Per fold and seed it trains:
- **CRAFT_k**, gated as in the GUI: it trains only after a page with node edits;
- two **GNN** ladders:
  - *unsynced*: trained on the human-corrected graphs;
  - *synced*: trained on the human line labels moved onto CRAFT_k's detection of the
    training pages;
- two **OCR** ladders:
  - *base-crop*: trained on the human baselines cut on the base CRAFT heatmap;
  - *re-cut*: trained on the same baselines cut on CRAFT_k's heatmap.

A cell picks one detection, one GNN and one OCR. These are the cells an iteration reads most:

| Cell | Test-page detection | GNN | OCR | Stands for |
| --- | --- | --- | --- | --- |
| GO | base CRAFT | unsynced | base-crop | CRAFT not fine-tuned |
| CGO | CRAFT_k | synced | re-cut | all three fine-tuned with **C's training**: GNN and OCR trained on CRAFT_k's outputs |
| CGO_indep | CRAFT_k | unsynced | base-crop | all three fine-tuned with **A's training**: the same GNN and OCR checkpoints as GO |
| CGO_indep_basecut | CRAFT_k's nodes, crops cut on the base heatmap | unsynced | base-crop | CGO_indep with the test crops cut on the base map |
| perfect GNN CO, human CO | CRAFT_k | ground-truth lines | re-cut | upper bounds for the layout |

The full design has 66 cells per fold ([Design](#design)).

**The GUI sits between A's and C's training.** Each corrected page keeps the detection it was
corrected on, frozen at its first Layout save. Its training inputs therefore come from an
older CRAFT and are never re-derived. While CGO and CGO_indep tie, the GUI ties with both, and
CGO can stand for it. If they come apart, the GUI's own result lies somewhere between them,
unmeasured (decision 1).

## Autonomous recipe search

The search runs on its own, in rounds (user decision 2026-11-16). The session proposes
candidates, runs them, picks winners by the fixed rules below, combines the winners' ideas and
tries again. It does not ask the user to choose winners. It asks only before a production
change, or before deviating from this runbook. AGENTS.md's GPU rules and the cleanup rules
always apply.

A **candidate** changes the CRAFT, GNN or OCR recipe, or cropping and unwrapping. It changes
its part the same way for every manuscript. A combined candidate may change several parts. The
**incumbent** is revision 2 (`app/tests/logs/expC_r2/`) until a round produces a winner.

### Rules (fixed; decided 2026-11-16)

| Rule | Definition |
| --- | --- |
| **Screen pass** | With seed 1111 only, the candidate's CGO is lower than the incumbent's seed-1111 CGO on **both** Page CER and TextEdit, pooled at depth 3 |
| **Winner** | After all three seeds, the candidate's CGO is lower than the incumbent's on **both** metrics, pooled at depth 3 (3-seed means). There is no minimum effect and no interval requirement: anything better counts. Record whether the gain is also established (page interval excludes 0 and all seeds agree) as the strength of the evidence |
| **Compounding spotted** on a manuscript | C − A (= CGO − CGO_indep) is below 0 there on both metrics (3-seed means), with all three seeds below 0 on Page CER. Mark it established if the page interval also excludes 0. Watched on **circular and dense**, also reported pooled and for the other manuscripts |
| **Compounding carrier** | A confirmed candidate with compounding spotted on circular or dense. It goes into the next round's idea pool even if it is not a winner |
| **Best winner** | The winner with the lowest mean of its pooled depth-3 Page CER and TextEdit |
| **Disqualified** | Any hard check failure, or a control cell that moves beyond rerun noise (step 4) |

These replace the earlier rule (established, ≥ 0.002 on each metric, manuscript guard) and
make C − A a search target on circular and dense instead of a pure diagnostic. Accepting noise
winners is deliberate. The next round's combinations test every winner again, and same-seed
reruns alone move pooled CGO by up to about 0.001.

### Tools (built 2026-11-16)

| Tool | What it does |
| --- | --- |
| **Recipe switches** (`experiment_c.py`) | `--craft-recipe NAME` (a `craft_finetuning.recipes` name; it must detect anchored), `--gnn-config YAML` (shaped like `configs/gnn_finetuning_no_deleted_nodes.yaml`, with relative paths resolved against the repository; deleted-node supervision must stay off), `--ocr-recipe NAME` (an `OCR_RECIPE_REVISIONS` name), and `--crop-overrides JSON-or-file` (keys of the harness's line-segmentation strategy's runtime config, pinned to
`local_polygons_stable_unwrap_v1` by `runners.HARNESS_TEXT_LINE_STRATEGY` while the app runs v2
since 2026-11-18, and its research opt-in keys, such as `BINARIZE_THRESHOLD`, `final_mask_normal_pad_px` or `minimum_half_width_px`; unknown keys are refused). The overrides apply wherever the harness cuts lines: training crops and the predicted, perfect-GNN and human layouts. Every switch left out is revision 2. Each fold's `manifest.json` records `recipes`, with the content hash of the GNN config. A root holds one recipe set (`_recipes.json`): `expC_r2` and the fixed roots take only the defaults |
| **Comparison** (`scripts/expc_compare.py <candidate root> <incumbent root> [--seeds 1111]`) | Pairs the two roots slot by slot (manuscript, fold, page, seed). It writes, under `<candidate>/_compare_vs_<incumbent>[_s1111]/`: `report.md`; `compare.json` with the verdicts (`screen_pass`, `winner`, `best_winner_score`, `compounding_spotted` per manuscript, `compounding_carrier`, the controls' largest untuned Δ); `decision.csv` (table a); `compounding.csv` (table c for both roots and its change); `delta_cells.csv` (every cell's Δ, where the controls are read). It takes 5 s. It was checked on `expC_r2` against itself: every Δ is 0, and C − A matches the aggregate exactly |
| **Search contrasts** (`expc_aggregate.py`, full design only) | G − none, O − none, GO − G and human O − human none (each against the same-depth untuned cell) |
| **Checks** (`expc_checks.py`) | Prints a candidate's recipes. When the crop overrides differ between the two roots, it does not flag untuned differences |

Code stays in research code, or adds opt-in parameters whose default leaves production
behaviour unchanged (unit-tested). A candidate that needs a production behaviour change is not
run; it is listed for the user in the round report. That includes a new CRAFT, OCR or GNN
*definition* in `src/craft_finetuning/recipes.py` or `app/recognition/active_learning_recipe.py`.
A new named entry there is allowed, because those registries are opt-in by name, as long as
the runtime defaults (`RUNTIME_CRAFT_RECIPE`, the GUI's OCR revision) stay untouched.

### A round

1. **Propose** 3-6 candidates for round 1, from different parts, with one idea each. In later
   rounds, see step 9.
   - Read the rejected-idea lists first (`experiments/craft_recipe_iterations/README.md`,
     `experiments/ocr_recipe_iterations/RECIPES.md`) and do not repeat them.
   - Aim at the measured headroom: the GNN gap (+0.018 Page CER to a perfect GNN), crop
     recall, circles that do not close, the node gap (+0.0055).
   - Include at least one candidate built to make C − A move on circular or dense
     ([where C − A might grow](#compounding)).
2. **Pre-register** each candidate in the [decision log](#decision-log) before any run:
   - what it changes and why;
   - its parent(s);
   - the cells it can move and its controls ([table](#what-each-kind-of-candidate-can-move));
   - the expected sign of Δ CGO and of C − A on circular and dense;
   - whether it changes what C's training re-derives: CRAFT_k's heatmap under the training
     crops, or CRAFT_k's nodes on the training pages. If it changes neither, C − A cannot move.
3. **Smoke** each candidate.
   - Unit tests: `python -m unittest experiments.downstream_ocr.tests.test_experiment_c`.
   - One GPU job: `circular_layout 1111 fold_1` with `--design full --smoke --max-test-pages 2`,
     in a root of its own (`expC_<candidate>_smoke`).
4. **Screen** all candidates: the 25 seed-1111 jobs each, the full design, one root and one
   queue per candidate, run side by side.
   - The queues cap all of our jobs on a card together (8 per card), and use free GPUs only.
   - Check `nvidia-smi` first.
   - Check `df -h /mnt/ssd` before each launch: keep at least 300 GB free (a screen leaves
     about 45 GB, a full run about 130 GB).
   - A screen takes about 2.6 h per candidate on one GPU.

   ```bash
   R=/mnt/ssd/kartik/gnn_layout_ECCV/app/tests/logs/expC_<candidate>
   mkdir -p $R/_queue
   grep -E '^#| 1111 ' /mnt/ssd/kartik/gnn_layout_ECCV/app/tests/logs/expC_r2/_queue/jobs.txt > $R/_queue/jobs.txt
   tmux new-session -d -s expc_<candidate> "cd /mnt/ssd/kartik/gnn_layout_ECCV && \
     EXPC_OUTPUT_ROOT=$R EXPC_EXTRA_ARGS='--design full <candidate flags, e.g. --crop-overrides $R/crop.json>' \
     /home/kartik/.conda/envs/gnn_layout/bin/python -u experiments/downstream_ocr/scripts/expc_gpu_queue.py \
     $R/_queue >> $R/_queue/tmux.log 2>&1"
   ```

   Then check it:
   - Run `scripts/expc_checks.py $R --compare-root <incumbent root>`.
   - A hard failure disqualifies the candidate.
   - Its controls must not move. Untuned and base-OCR cells reproduce the incumbent exactly,
     unless the candidate changes cropping. Cells with OCR fine-tuning move only by rerun
     noise: −0.0004 to +0.0011 pooled, up to 0.05 Page CER on one circular fold.
   - Look at every flag, and write down its explanation.
   - Aggregate with `scripts/expc_aggregate.py $R --design full --seeds 1111 --allow-partial --out $R/_aggregate_s1111`.
   - Run `scripts/expc_compare.py $R <incumbent root> --seeds 1111`. Its `screen_pass` applies
     the screen rule.
5. **Confirm** every screen pass. Append the seed-2222 and seed-3333 lines of `expC_r2`'s
   `jobs.txt` to the candidate's `jobs.txt`, and start its queue again. The queue reuses its
   code snapshot. Then check again, run `expc_aggregate.py $R --design full` and
   `expc_figures.py $R/_aggregate --design full`, and `scripts/expc_compare.py $R <incumbent root>`.
6. **Judge** by the rules. `compare.json` holds the verdicts: `winner`, `compounding_spotted`,
   `compounding_carrier` and `best_winner_score`. Read them; do not recompute them by hand.
7. **Record.**
   - Add one decision-log row per candidate, including the screen-rejected and disqualified
     ones.
   - Add the run to the part's own recipe log.
   - If disk runs short, delete the per-fold folders of screen-rejected candidates. Keep their
     `_aggregate_s1111/`, `_queue/` logs and each fold's `checks.json` and `manifest.json`.
8. **Write the round report** at the end of the decision log, under "Round reports". It holds:
   - the winners and the new incumbent;
   - tables a (Δ CGO), b (the parts' own contrasts) and c ([compounding](#compounding), with
     circular and dense first) for every confirmed candidate;
   - where compounding was spotted;
   - the candidates that were skipped because they need a production change.
9. **Next round.**
   - The best winner becomes the incumbent. Later rounds compare against its root at all three
     seeds.
   - Propose 2-6 candidates:
     - **combinations**: all winners together; pairs of winners; each winner with each
       compounding carrier. Winners from different parts combine by setting both switches.
       Winners from the same part are merged into one coherent recipe;
     - at most two **refinements** of the best winner (a stronger or weaker setting of its
       idea);
     - nothing that was already run with the same settings.
   - Then go to step 2.
10. **Stop** when any of these holds:
    - a round has no winner and no compounding carrier;
    - the prompt's round or GPU-hour budget is spent;
    - disk falls below 300 GB with nothing left to delete.

    Then write the **final report** for the user:
    - the lineage from revision 2 to the final incumbent, with Δ CGO at each round;
    - everything spotted about compounding on circular and dense;
    - the caveats: winners were picked on the same 25 folds with no held-out set (decision 2),
      and OCR training is not repeatable (decision 4);
    - a proposal for production adoption. That step needs the user's go-ahead, and so does the
      24-page re-check.

### What each kind of candidate can move

| Candidate | Can move | Controls (must not move) | Its own contrasts (table b) |
| --- | --- | --- | --- |
| CRAFT recipe | every cell with C | none, G, O, GO; perfect-GNN and human none and O | C − none, CO − O, CG − G, CGO − GO; node gap (perfect GNN CO − human CO); crop side (CGO_indep − CGO_indep_basecut) |
| GNN recipe | every cell with G | none, C, O, CO; the perfect-GNN and human arms | GO − O, CGO − CO; GNN gap (CGO − perfect GNN CO); G − none† |
| OCR recipe | every cell with O | none, C, G, CG (unless it changes the decoder) | O − none†, human O − human none† |
| Cropping or unwrapping | every score, training crops too | detections and baselines (`checks.json`) | human O and human none†, CGO − GO, the basecut contrasts, the orientation-check counts |
| Combination | the union of its parts' cells | the intersection of its parts' controls | its parts' contrasts |

† Added to `expc_aggregate.py` 2026-11-16 (full design).

### Compounding

"Compounding" covers several separate questions. Report this table for every confirmed
candidate, with circular and dense first:

| Question | Contrast | Incumbent, pooled d3 | Incumbent, circular d3 | Incumbent, dense d3 |
| --- | --- | --- | --- | --- |
| What does CRAFT fine-tuning deliver with C's training? | CGO − GO | −0.0015 / −0.0014 | −0.0097 / −0.0138 | −0.0045 / −0.0013 |
| What does it deliver with A's training? | CGO_indep − GO | −0.0011 / −0.0014 | −0.0131 / −0.0151 | −0.0030 / −0.0019 |
| **Does CRAFT fine-tuning gain more with C's training than with A's?** | C − A = (CGO − GO) − (CGO_indep − GO) = CGO − CGO_indep | −0.0004 / +0.0000 | +0.0034 / +0.0013 | −0.0014 / +0.0007 |
| Does CRAFT help more when the GNN is fine-tuned too? | (CGO − GO) − (CO − O) | −0.0002 / +0.0012 | +0.0027 / +0.0081 | +0.0018 / +0.0060 |
| Does the CRAFT gain grow with more pages? | CGO − GO at depths 1, 2, 3 (Page CER) | −0.0025*, −0.0004, −0.0015 | −0.0222*, −0.0064, −0.0097 | −0.0090, +0.0022, −0.0045 |
| Do CRAFT_k's heatmaps make worse test crops? | CGO_indep − CGO_indep_basecut | +0.0002 / +0.0002 | +0.0032* / +0.0021 | −0.0002 / +0.0001 |
| How far did C's training inputs move from A's? | `checks.json`, `recut_crops` and `gnn_sync` at step 3 | see below | 28% of training crops re-cut | 10% re-cut |

\* = established. The incumbent spots no compounding. On circular C − A is positive. On dense
it is negative on Page CER but positive on TextEdit, and its seeds disagree (−0.0046 to
+0.0035).

How to read it:
- **CGO_indep − GO** uses the same GNN and OCR checkpoints on both sides; only the test
  detection differs. It is what CRAFT fine-tuning delivers through fixed downstream models.
- **C − A** is the difference between the two CRAFT gains above.
  - GO is the same cell in both: without CRAFT fine-tuning there is nothing to re-cut or sync,
    so its GNN and OCR checkpoints are shared. GO therefore cancels, and C − A = CGO −
    CGO_indep exactly.
  - It is computed directly on the paired slots, so its interval and seed range are its own.
    They do not follow from the two gains' intervals.
  - It measures what the couplings add: training the GNN and OCR on CRAFT_k's outputs.
  - Its two sides come from separately trained ladders, so it also carries OCR training
    noise. On dvadasha, where both sides train on identical data, that noise alone is −0.0010
    to +0.0003 per seed at depth 3. That is why the compounding rule asks all three seeds to
    agree.
- **C − A can move only where the inputs differ.** In revision 2, at step 3 over all folds:
  - the re-cut changed 28% of the training crops on circular, 10% on dense, 9% on
    mahavakyartha, 4% on moderate and 1% on dvadasha;
  - sync barely changes the GNN's training graphs. Every corrected node stays: 97-100% are
    matched to a CRAFT_k peak, and the rest are kept as human-added. Only 0-19 nodes are
    added per manuscript over all 45 step-3 training graphs.
  - Sync drops CRAFT_k's strays by design, and anchored detection keeps the base peak
    positions.
  - So with today's design, C − A runs almost entirely through the OCR re-cut.
- **Where C − A might grow** (ideas for compounding-oriented candidates):
  - a CRAFT recipe that changes the heatmap over the ink, together with crops that follow the
    heatmap. Examples: a recipe trained to cover matras and diacritics, or a fusion other than
    `map_mode: orig`;
  - a sync that keeps CRAFT_k's strays for the GNN to learn to drop (deleted-node
    supervision, off today), or detection that is not anchored. These change the coupling
    design; pre-register them as such;
  - more pages: in the 24-page check, CRAFT drifts further.
- **Where it probably will not grow: more generous crops** (higher recall, lower precision).
  - They depend less on the exact heatmap, so base-cut and CRAFT_k-cut crops converge and the
    re-cut has less to act on.
  - Their gain should show in Δ CGO and in the CRAFT gain under *both* trainings, for example
    by removing the crop penalty on circular (+0.0032).
- **A C − A gain would not reach the GUI by itself.**
  - C's training is optimistic: CRAFT_k re-detects pages it was trained on.
  - The GUI keeps frozen detections, so it would have to re-derive history pages to get the
    gain (decision 1, a production change). The final report says so whenever compounding is
    spotted.

### Decision log

| Round | Candidate | Part | Parents | Root | Screen Δ CGO s1111 (PCER / TE) | Confirmed Δ CGO pooled d3 (PCER / TE) | C − A circular / dense d3 (PCER / TE) | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | revision 2: `craft_recipe_2`, canonical GNN, `improved_recipe_6`, production crops | all | — | `expC_r2/` | — | (incumbent) | +0.0034 / +0.0013; −0.0014 / +0.0007 | incumbent; no compounding spotted |
| 1 | `craft_union` (`--craft-recipe expc_craft_union`) | CRAFT (detection-time crop map) | r2 | `expC_craft_union/` | +0.0002 / −0.0006 | — | s1111: +0.0102 / +0.0027; +0.0038 / +0.0029 | **screen-rejected** (23:29; Page CER not lower). The circular crop penalty went as hypothesised (crop side CGO_indep − CGO_indep_basecut −0.0013 / −0.0073, incumbent +0.0024 / +0.0025; circular CGO −0.0015 / −0.0061, TextEdit established), but the broader map cost dense (+0.0026 / +0.0029; crop side +0.0038 / +0.0049). The smoke had shown that the union picks up every pixel where the fine-tuned map runs higher, not only deleted basins, so it changes crops broadly. No HARD failure (CRAFT_k checkpoints and node statistics equal revision 2's fold by fold); 9 soft flags (depth-0 arm ordering). Fine-tuned checkpoints deleted |
| 1 | `craft_rot` (`--craft-recipe expc_craft_rot`) | CRAFT (training) | r2 | `expC_craft_rot/` | −0.0016 / −0.0013 | **−0.0010 / −0.0010** (score 0.1240; not established) | −0.0012 / −0.0023; +0.0027 / +0.0025 (seeds disagree: not spotted) | **WINNER** (03:03). Carried by circular: −0.0207 Page CER, established (interval [−0.0376, −0.0079], all three seeds below 0), −0.0143 TextEdit (one seed +0.0014); dense +0.0026 / +0.0005, moderate +0.0007 / +0.0009, mahavakyartha +0.0001 / +0.0010, dvadasha −0.0001 / +0.0001 (all within noise). C − A on circular moved from +0.0034 / +0.0013 to −0.0012 / −0.0023 but the seeds disagree (−0.0091 to +0.0094), so no compounding is spotted and it is not a carrier. No HARD failure; 27 soft flags (depth-0 arm ordering, 9 per seed as in revision 2). Its combination `ink_rot` was pre-registered conditional on this |
| 1 | `craft_inkcov` (`--craft-recipe expc_craft_inkcov`) | CRAFT (training targets) | `craft_union` | `expC_craft_inkcov/` | +0.0242 / +0.0152 | — | s1111: −0.0040 / −0.0110; −0.0343 / −0.0255 | **screen-rejected** (23:13): worse everywhere CRAFT trains (dense +0.085 / +0.051, moderate +0.050 / +0.039, circular +0.024 / +0.032, mahavakyartha +0.017 / +0.004). Cause, read from the cells: the nodes are harmless (CGO_indep_basecut, its nodes with base-map crops, +0.0006 / +0.0012 pooled; dense −0.0002) but its crop map is not (human baselines cut on it: dense human:C +0.154, while human:O ≈ 0): the coverage-trained CRAFT generalises into broad maps that, unioned with the base, let crops swallow neighbouring lines. C − A strongly negative (dense established) only because C's re-cut OCR adapts to those crops: not compounding, since CGO itself is far worse. Lesson: recall belongs in crop-time ink logic, not in a learned heatmap. Fine-tuned checkpoints deleted |
| 1 | `crop_notrim` (`--crop-overrides {"CC_SIZE_THRESHOLD_RATIO": 0.0}`) | cropping | r2 | `expC_crop_notrim/` | +0.0008 / +0.0009 | — | — | **screen-rejected** (20:27): worse on moderate (+0.006 to +0.008 Page CER at every depth), dense (d1-d2) and dvadasha (d1); better only on mahavakyartha (−0.005 d3); circular flat. Neighbour ink comes in (dvadasha proxy 2.7% → 15.6%); the fine-tuned OCR only partly adapts with depth. No HARD failure; 9 soft flags, all depth-0 arm-ordering cases as in revision 2. Fine-tuned checkpoints deleted |
| 1 | `crop_curvepad` (`--crop-overrides {"non_horizontal_final_mask_normal_pad_px": 10.0}`) | cropping and unwrapping | r2 | `expC_crop_curvepad/` | +0.0003 / +0.0002 | — | — | **screen-rejected** (23:11): circular worse (+0.0022 / +0.0022), dense +0.0017 / +0.0012, others within ±0.001. The blanket 10 px pad raises own-ink recall on circular (proxy 0.961 → 0.974) but brings 3% neighbour ink and taller crops (smaller glyphs at the 50 px OCR input). No HARD failure; 4 soft flags (depth-0 arm ordering). Fine-tuned checkpoints deleted |
| 1 | `crop_ink` (`--crop-overrides {"ink_completion_px": 10.0}`) | cropping | r2 | `expC_crop_ink/` | −0.0036 / −0.0011 | **−0.0032 / −0.0014, established on both** (score 0.1227) | −0.0010 / −0.0002; +0.0010 / +0.0010 (not spotted) | **WINNER, best winner → incumbent of round 2** (05:03). Established pooled at depths 1-3; dvadasha established at every depth on both metrics (d3 −0.0032 / −0.0015), dense Page CER at every depth (d3 −0.0059 / −0.0015), mahavakyartha Page CER at every depth (d3 −0.0059 / −0.0016); circular −0.0034 / −0.0023, moderate −0.0003 / −0.0004. Deterministic evidence: the base OCR on human layouts gains too (human:none pooled −0.0050 / −0.0022). No HARD failure; 12 soft flags (depth-0 arm ordering) |
| 2 | `ink_gate` (`--crop-overrides {"ink_completion_px": 10.0, "cleanup_ownership_gate": true}`) | cropping | `crop_ink` | `expC_ink_gate/` | +0.0009 / +0.0004 (vs `crop_ink`) | — | — | **screen-rejected** (06:38): dense +0.0080 / +0.0031, mahavakyartha +0.0013 / +0.0025; circular −0.0033 / −0.0017, moderate +0.0004 / −0.0016, dvadasha −0.0000 / +0.0004. On tightly set dense lines a neighbour's descender can lie nearer this line's node polyline, so the gate keeps it: ownership by nearest baseline is too coarse where lines nearly touch, and the plain trim protected dense better. No HARD failure (CRAFT_k checkpoints and node statistics equal `crop_ink`'s fold by fold); 3 soft flags. Checkpoints deleted |
| 2 | `ink_colfix` (`--crop-overrides {"ink_completion_px": 10.0, "column_envelope": true, "max_polygon_points": 2000}`) | cropping and unwrapping | `crop_ink`, user's idea | `expC_ink_colfix/` | +0.0037 / −0.0020 (vs `crop_ink`) | — | — | **screen-rejected** (07:47; Page CER worse, TextEdit better: pooled −0.0026 at d2, established). dvadasha +0.0052 / −0.0006 (Page CER established at every depth), dense +0.0090 / −0.0042, circular −0.0064 / −0.0043 (TextEdit established at d1-d2), mahavakyartha +0.0016 / −0.0033, moderate +0.0006 / −0.0021. The deterministic cells show why: the untuned base OCR reads the envelope's crops much worse (pred:none@0 pooled +0.0128 / +0.0036, human:none +0.0152 / +0.0022): per-column boundaries, thin margins and page-median fill are a large style shift from the padded masks the OCR was pretrained on; three pages of fine-tuning recover the consonants (TextEdit) but not the vowel signs and dandas (Page CER). Same pattern as `crop_notrim` and `crop_curvepad`; ink completion, which only adds whole own components to the usual mask, is the change that respects the OCR's prior. No HARD failure; 7 soft flags. Checkpoints deleted |
| 2 | `ink_rot` (`--craft-recipe expc_craft_rot --crop-overrides {"ink_completion_px": 10.0}`) | CRAFT + cropping | `crop_ink`, `craft_rot` | `expC_ink_rot/` | −0.0010 / −0.0005 (vs `crop_ink`) | **−0.0015 / −0.0012** (Page CER established; score 0.1214) | −0.0039 / −0.0026; −0.0064 / −0.0031 (dense seeds −0.0173 to +0.0001: not spotted) | **WINNER, best winner → incumbent of round 3** (12:22). Circular −0.0168 / −0.0103 (Page CER established), dense −0.0022 / −0.0016, mahavakyartha −0.0001 / −0.0010, dvadasha −0.0001 / −0.0000, moderate +0.0001 / +0.0005. The two round-1 winners add: rotation acts through the nodes on circular, ink completion through the crops elsewhere. One confirm fold (dvadasha 3333 fold 5) was stopped on GPU 1 at the user's request and rerun on GPU 2 from the same code snapshot. No HARD failure; 12 soft flags |
| 3 | `rot_end` (`--craft-recipe expc_craft_rot --crop-overrides {"ink_completion_px": 10.0, "ink_end_pitch": 1.5}`) | cropping | `ink_rot` | `expC_rot_end/` | −0.0004 / +0.0002 (vs `ink_rot`) | — | — | **screen-rejected** (15:49; TextEdit not lower). Mahavakyartha −0.0027 / −0.0012, circular −0.0028 / −0.0044, dvadasha −0.0006 / −0.0002; moderate +0.0011 / +0.0042, dense +0.0011 / +0.0019. Deterministic base-OCR cells about flat pooled (pred:none +0.0001 / +0.0004; dense −0.0007 / −0.0009, moderate +0.0006 / −0.0001): what it appends at line ends is as often noise (marginal marks, frame strokes) as a missed character. On circular, the perfect-GNN `none` cell moved +0.0185 Page CER against −0.0129 TextEdit: lengthened polygons move their centroids, and Page CER orders lines by centroid. No HARD failure; 3 soft flags. Checkpoints deleted |
| 3 | `rot_clip` (`--craft-recipe expc_craft_rot --crop-overrides {"ink_completion_px": 10.0, "ink_completion_clip": true}`) | cropping | `ink_rot` | `expC_rot_clip/` | −0.0001 / −0.0000 (vs `ink_rot`) | +0.0003 / −0.0003 (not a winner; d1 +0.0001 / +0.0005, d2 +0.0003 / +0.0007) | **−0.0103 / −0.0052 (seeds −0.0218 to −0.0031; established)**; +0.0010 / +0.0041 | **not a winner; COMPOUNDING CARRIER, compounding spotted and established on circular** (10:50, 2026-11-18). On circular, CRAFT fine-tuning gains −0.0333 / −0.0256 with C's training against −0.0230 / −0.0204 with A's; the incumbent's C − A there was −0.0039 / −0.0026 with disagreeing seeds. The clip changes how much ink joins a line's crop, and C's re-cut OCR learns on crops cut from CRAFT_k's heatmap, so the couplings act on different ink. Per manuscript: mahavakyartha −0.0016 / −0.0016, dvadasha −0.0004 / −0.0001, circular −0.0012 / +0.0007; moderate +0.0012 / −0.0005, dense +0.0041 / +0.0018. The runbook's next step (best winner with the carrier) is `rot_topoclip`, screened in round 5. No HARD failure; 3 soft flags. Checkpoints deleted |
| 3 | `rot_p75` (`--craft-recipe expc_craft_rot_p75 --crop-overrides {"ink_completion_px": 10.0}`) | CRAFT (training) | `ink_rot` | `expC_rot_p75/` | +0.0006 / +0.0003 (vs `ink_rot`) | — | — | **screen-rejected** (18:53). Dense +0.0054 / +0.0050, circular +0.0075 / +0.0016, mahavakyartha +0.0007 / +0.0031; dvadasha −0.0008 / −0.0006 and moderate −0.0012 / −0.0027 (both outside CRAFT's reach or within OCR noise). The deterministic CRAFT-only cell (C) is worse on circular (+0.0036 / +0.0071) and dense (+0.0023 / +0.0102): a three-quarter rotated share overshoots; half is nearer the optimum. No HARD failure; 4 soft flags. Checkpoints deleted |
| 4 | `rot_topo` (`--craft-recipe expc_craft_rot --crop-overrides {"ink_completion_px": 10.0, "baseline_single_pass": true, "ring_close_min_turns": 0.875, "ring_check_closed": true}`) | cropping and unwrapping (baseline topology) | `ink_rot`; cross-stage ideation | `expC_rot_topo/` | −0.0022 / −0.0021 (vs `ink_rot`) | **−0.0004 / −0.0013** (score 0.1206; d1 −0.0013 / −0.0024, d2 −0.0014 / −0.0021, established at d2) | +0.0002 / +0.0001; −0.0004 / +0.0021 (not spotted) | **WINNER, best winner → new incumbent** (04:56, 2026-11-18). Circular −0.0047 / −0.0114 (seeds −0.0233 to +0.0163 on Page CER), moderate −0.0021 / −0.0020 (Page CER established), dvadasha −0.0003 / −0.0000, mahavakyartha +0.0001 / +0.0000, dense +0.0044 / +0.0032. Rules fired in the CGO layouts (all folds, 3 seeds): circular 68 ring closures, 57 spines, 12 ring checks; moderate 52 ring checks; dvadasha 30 ring checks and 14 spines; dense 6; mahavakyartha 4 (the pre-registration's "none on dense" came from fold 1 only). Dense's loss is mostly GNN noise (pred:G +0.0027 / +0.0029 with identical GNN inputs), with a small deterministic part (pred:none +0.0010 / −0.0006). Deterministic gains: circular pred:none −0.0064 / −0.0157, CRAFT-only −0.0025 / −0.0105 (all seeds). No HARD failure; 12 soft flags |
| 4 | `rot_scale` (`--craft-recipe expc_craft_rot --crop-overrides {"ink_completion_px": 10.0, "native_scale_ink_core_ratio": 3.79}`) | unwrapping (strip framing) | `ink_rot`; crop ideation | `expC_rot_scale/` | +0.0024 / +0.0019 (vs `ink_rot`) | — | — | **screen-rejected** (22:56; worse at every depth: d1 +0.0027 / +0.0046, d2 +0.0026 / +0.0035). Dense +0.0068 / +0.0079 and dvadasha +0.0018 / +0.0013 (both established worse), mahavakyartha +0.0024 / +0.0043, circular +0.0072 / +0.0037; moderate −0.0003 / −0.0020. The deterministic base-OCR cells refute the mechanism: padding to the "native" band ratio made the untuned OCR read dvadasha (pred:none +0.0036 / +0.0037) and mahavakyartha (+0.0196 / +0.0181) much worse. The ideation agent's OCR-confidence proxy (entropy per character) pointed the other way. Only moderate, mostly trimmed, improved (pred:none −0.0019 / −0.0033, human:none −0.0069 / −0.0062): trimming ink-free rows of tall strips may help where padding hurts (idea, not run). No HARD failure; 2 soft flags. Checkpoints deleted |
| 4 | `rot_decbal` (`--craft-recipe expc_craft_rot_decbal --crop-overrides {"ink_completion_px": 10.0}`) | CRAFT (training loss) | `ink_rot`; CRAFT ideation | `expC_rot_decbal/` | +0.0023 / +0.0029 (vs `ink_rot`) | — | — | **screen-rejected** (01:33, 2026-11-18). The pre-registered risk: circular gave back its CRAFT gain (+0.0185 / +0.0217); dense +0.0104 / +0.0154, moderate +0.0016 / +0.0006; dvadasha −0.0007 / −0.0008 (CRAFT trains there in fold 5 only) and mahavakyartha −0.0014 / +0.0002. The deterministic CRAFT-only cell (C) is worse on circular (+0.0045 / +0.0036) and on dense (+0.0019 / +0.0041): counting each decision once did not make the editor's edits more precise in practice. No HARD failure; 4 soft flags. Checkpoints deleted |
| 5 | `rot_topoclip` (`--craft-recipe expc_craft_rot --crop-overrides {"ink_completion_px": 10.0, "ink_completion_clip": true, "baseline_single_pass": true, "ring_close_min_turns": 0.875, "ring_check_closed": true}`) | cropping and unwrapping | `rot_topo`, `rot_clip` | `expC_rot_topoclip/` | −0.0008 / −0.0006 (vs `ink_rot`, as pre-registered); +0.0014 / +0.0015 (vs the new incumbent `rot_topo`) | not run (budget) | — | **screen pass against `ink_rot`, worse than `rot_topo` alone at seed 1111** (09:13, 2026-11-18). The parts add as expected per manuscript (against `rot_topo`): the clip's gains on mahavakyartha (−0.0031 / −0.0015) and dvadasha (−0.0006 / −0.0005), and its cost on moderate (+0.0029 / +0.0037). Circular moves +0.0159 / +0.0144, mostly because `rot_topo`'s own seed 1111 was unusually good there (−0.0233 against its 3-seed −0.0047). No confirm: it could not finish within the budget. No HARD failure; 1 soft flag. Checkpoints deleted |

**Round 1 pre-registration** (session of 2026-11-16, budget 48 GPU-hours on GPU 2 plus GPU 1
when free; parts in scope: CRAFT, cropping and unwrapping; written before any run of these
candidates). The user's brief for this search: augmentation for CRAFT (it fails on rotated
characters it had learnt; it is not translation equivariant); domain adaptation from the
correctly detected nodes of lines with no user edit, mixed with the corrected ones (no weak
supervision); the Gaussian labels' mean, covariance and spacing; and crops with higher recall
(all of the line's ink, some of the neighbours' allowed), especially for unwrapped circular
lines, in the hope that C − A grows on circular. Iteration 6 already tried the first three
directions in Experiment A, with node-only anchored detection (`map_mode: orig`), and found
them within noise; under `orig` a CRAFT change can reach the crops only inside edited basins.
The candidates below therefore also act on the crop map. New code is opt-in by recipe name
(`src/craft_finetuning/`: fusion `map_mode: "union"`, `TargetConfig.cover_*`,
`RecipeConfig.cover_weight`); the production recipes give bit-identical maps, nodes, targets
and trained weights against HEAD (checked on CPU with a tiny stand-in model; the only
difference is new default-valued keys in the training report's config).

- **`craft_union`.** *Change:* the crop map handed to the polygon code is max(base, CRAFT_k)
  everywhere, instead of the base map with min(base, CRAFT_k) in deleted basins and
  max in added ones. Training and nodes are `craft_recipe_2`'s, unchanged.
  *Why:* the crop side is the one place revision 2 found CRAFT fine-tuning hurting
  (CGO_indep − CGO_indep_basecut +0.0032 Page CER on circular, established; human CO worse
  than human O by +0.008 there): a deletion removes its basin's ink from the crop. A union map
  never loses ink (open decision 6). *Moves:* every cell with C, through its crops only.
  *Controls:* none, G, O, GO and the untuned/base-OCR cells of every arm exactly; CRAFT_k's
  nodes and checkpoints equal revision 2's (CRAFT is deterministic) so `checks.json`
  `craft_fusion` node counts must match `expC_r2` fold by fold. *Expected:* Δ CGO < 0 on
  circular (about −0.003), about 0 elsewhere, pooled about −0.0002 (inside rerun noise).
  C − A on circular and dense: toward 0 (the re-cut changes fewer training crops: deleted
  basins no longer change them). *C's training:* re-derives a different heatmap under the
  training crops (re-cut), same nodes (sync unchanged).
- **`craft_rot`.** *Change:* equivariance augmentation in CRAFT training on half of each
  batch: rotation uniform in ±180°, shift ±8 px; the student must output the equally
  transformed target of the un-augmented crop (`train.py` `aug_*`, existing code).
  Detection as `craft_recipe_2`. *Why:* the user saw fine-tuned CRAFT miss rotated characters
  it had learnt, and circular text runs at every angle; iteration 6 tried only ±15°
  (`c6_equiv`, `fuse_move_equiv`, Experiment A, within noise), never the full circle and
  never with the couplings. *Moves:* every cell with C (nodes, and the map inside edited
  basins). *Controls:* as for any CRAFT recipe. *Expected:* Δ CGO ≤ 0 on circular, about 0
  elsewhere; risk on dense, whose peaks are fragile (anchored detection keeps positions).
  C − A: about 0 (the re-cut acts only near edits). *C's training:* CRAFT_k's nodes (sync)
  and edited-basin heatmap (re-cut) on the training pages change.
- **`craft_inkcov`** (compounding-oriented). *Change:* `craft_union` plus ink-coverage labels
  in CRAFT training: every kept node of a line with no node edit (no added node, no deleted
  peak within one pitch) and every added node gets a Gaussian label fitted to its own ink
  (dark-in-every-channel Sauvola pixels in its Voronoi cell within one pitch, cells shared
  with the deleted peaks so their ink never counts; covariance 1.75² × the ink covariance,
  mean half-way from the node to the ink centroid, peak max(teacher, the line's median kept
  peak), or the edit target's own peak for an added node), kept 0.25 pitch inside the
  boundary with any other line, raising the target only (max), with its own MSE term (weight
  1). *Amended before its screen (15:35), after an independent code review:* the first
  version's Sauvola call used the float dtype's range, so every pixel counted as ink and the
  labels filled whole Voronoi cells (only its smoke ran, discarded as
  `expC_craft_inkcov_smoke_bug_sauvola/`). Fixed (`r=128`), with three more review fixes:
  the line margin is 0.5 pitch and applies to the ink assignment too, a cover component that
  joins two lines the teacher kept apart is reverted, cover pixels start at 0.2 (no low
  tails), never touch suppressed or merged basins, and leave the keep term. With the fix the
  area above the crop threshold 0.45 grows ×1.47 on circular page 14 (2.1% → 3.1%), ×1.36
  on dense page 10, ×1.5 on moderate and mahavakyartha, ×1.1 on dvadasha, one ellipse per
  character covering its body and most of its matras, no line pair glued. *Why:* the user's domain-adaptation and Gaussian-label ideas,
  aimed at the crops: the base map covers only each character's core, so the line crops rely
  on padding for matras and vowel signs. *Moves:* every cell with C, crops most. *Controls:*
  as `craft_union`, except that CRAFT_k now differs from revision 2's. *Expected:* Δ CGO < 0
  on circular; uncertain on dense and moderate (bands also bring in neighbours' ink, and the
  OCR input is 50 px high, so taller crops shrink the characters). **C − A < 0 on circular
  and dense**: the re-cut now changes most training crops where CRAFT trains, so C's OCR
  trains on band-shaped crops like its test crops while A's does not. *Risk:* the band may
  create editor peaks that anchored detection adds as nodes; the smoke compares added nodes
  per test page with `craft_union`'s. *C's training:* re-derives a very different heatmap
  under the training crops (re-cut), and CRAFT_k's nodes (sync). dvadasha folds 1-4 never
  train CRAFT, so they stay exact natural nulls for all three.
- **`crop_notrim`.** *Change:* `CC_SIZE_THRESHOLD_RATIO` 0.4 → 0.0, which switches off the
  boundary trim of `_clean_local_remap_crop` (`local_polygons_stable_unwrap.py`): each heatmap
  component's local rectangle is Otsu-binarized, and any ink component touching its top or
  bottom edge and no taller than 0.4 of it is taken for an intruder from a neighbouring line,
  so the rectangle is cut back past it. That also cuts away the line's own matras and vowel
  signs that stick out of the rectangle: the "heuristic that crops away diacritics from above
  and below" the user described. A polygon-level key, so it reaches training and test crops
  alike. *Why:* the user's high-recall request; the trim fires on most lines (fold-1
  training lines of revision 2: 308 edge components cut on circular's 80 lines, 2,970 on
  dense's 156, 3,317 on dvadasha's 44). *Moves:* every score, training crops too.
  *Controls:* detections and baselines (`checks.json` CRAFT, sync and perfect-GNN statistics
  and CRAFT_k checkpoints equal revision 2's); untuned cells may move. *Expected:* the sign is
  open: more of each line's own ink, more neighbour intrusions, and taller crops at the 50 px
  OCR input height. If it helps, most on circular and dense. C − A: toward 0 (the crops
  depend less on the exact heatmap). *C's training:* unchanged inputs from CRAFT; only the
  cut changes, on both ladders.
- **`crop_curvepad`.** *Change:* every open line that is not horizontal-straight (curved
  open arcs, vertical lines, single-node "point" lines) gets the final normal dilation that
  closed rings already get, 10 px (`closed_circular_final_mask_normal_pad_px`), instead of
  0. Horizontal lines and closed rings are untouched. New research key
  `non_horizontal_final_mask_normal_pad_px` in `local_polygons_stable_unwrap.py`, absent from
  every production config (re-cutting circular page 14 with it unset reproduces revision 2's
  72 crop and XML files byte for byte); polygon-level, so training and test crops alike.
  *Why:* the user's observation that unwrapped circular crops lose their own ink. An ink
  proxy over circular's human layouts (dark pixels given to the nearest baseline within 70 px;
  a diagnostic, not gold) keeps 86% of an open arc's ink inside its polygon, against 99% for
  closed rings and 97% for straight lines; the final dilation is the main difference
  between arcs and rings. The value 10 is production's own setting for rings, not tuned.
  *Moves:* every score, mostly circular (on fold 1's page 14, 6 arcs and 22 point lines
  change, 5 straight lines and 2 rings do not). *Controls:* as `crop_notrim`. *Expected:*
  Δ CGO < 0 on circular, about 0 elsewhere (few non-horizontal lines). C − A: about 0.
  *C's training:* only the cut changes, on both ladders.
- **`crop_ink`** (added 16:28, before any round-1 screen finished; round 1 allows up to six,
  and later rounds admit only combinations and refinements). *Change:* after the final
  padding, every dark-ink component (dark in all three colour channels, so the red rules and
  stains do not count) that touches the line's mask, ends within 10 px of it in the normal
  direction (it must not reach the canvas enlarged by 10 px) and does not lie nearer another
  line's baseline is added to the mask whole. New research key `ink_completion_px` (absent
  from production configs; re-cutting circular page 14, dense page 10 and a dvadasha page
  with it unset reproduces revision 2's crop and XML files byte for byte); polygon-level.
  10 px is production's own closed-ring pad, not tuned. *Why:* the user's high-recall
  request done with ink instead of blanket padding: whole matras, vowel signs and anusvara of
  the line come in, a neighbour's ink only when it is nearer this line. It also re-adds own
  marks that the edge trim cut off. On page 14 it adds 49 components (3,226 px), on dense page
  10 268 (25,552 px). *Moves:* every score. *Controls:* as `crop_notrim`. *Expected:* Δ CGO
  < 0 on circular and dense (Page CER more than TextEdit, which strips vowel signs); about 0
  elsewhere. C − A: about 0 (ink, not heatmap, completes the crop). *C's training:* only the
  cut changes, on both ladders.

**Round 2 pre-registration** (2026-11-17 00:01, before round 1's confirms finished; written
after reading round 1's screens and an independent juxtaposition review). Round 1 screens:
`craft_rot` and `crop_ink` passed (confirms running); `craft_union`, `craft_inkcov`,
`crop_notrim`, `crop_curvepad` were rejected. The candidates below assume `crop_ink` becomes
the incumbent (the likelier best winner: seed-1111 score 0.1230 against `craft_rot`'s 0.1238,
and its gain shows in the deterministic base-OCR cells too: pooled `none` −0.0044, dvadasha
and dense in all five folds). Each keeps `ink_completion_px` 10. If the confirms say
otherwise, the candidates are compared against the actual incumbent and that is recorded.
Insights they build on: whole own-ink components matter more than raw recall (ink completion
helped where blanket pads and no-trim hurt); crop height costs at the 50 px OCR input
(`crop_curvepad` lost every circular cell, untuned ones included); neighbour ink hurts the
base OCR and is only partly learned away (`crop_notrim`); heatmap-based coverage generalises
badly (`craft_inkcov`, `craft_union`); rotation augmentation helps circular through nodes.

- **`ink_gate`** (refinement of `crop_ink`; new mechanism informed by `crop_notrim`'s
  failure). *Change:* the edge trim cuts a rectangle only past a component nearer another
  line's baseline (research key `cleanup_ownership_gate`), so the line's own matras are not
  trimmed in the first place; ink completion stays. *Why:* `crop_notrim` showed the trim
  cuts mahavakyartha's own ink but protects moderate; the gate keeps the protection. Proxy
  (training pages, diagnostic): own-ink recall up on all five manuscripts, neighbour share and
  crop heights flat. *Expected Δ vs `crop_ink`:* dvadasha −0.0005 to −0.002, mahavakyartha
  about −0.002 Page CER, circular about −0.002; pooled about −0.0008 / −0.0003. C − A about 0.
  *Risk:* a TextEdit gain inside the noise.
- **`ink_colfix`** (the user's per-column envelope on top of `crop_ink`). *Change:*
  `column_envelope` plus `ink_completion_px` 10 plus `max_polygon_points` 2000. Two defects
  of the first version were found on training-page proxies and fixed before any screen of
  it: (1) the strategy's 240-point polygon cap truncated the envelope's per-column contour
  (35 of 44 dvadasha training lines need more than 225 points), so the candidate lifts the
  cap; (2) anchor-window-clipped short lines carry no CRAFT outline, and the envelope took
  the whole clip window as their core and swallowed the lines above and below: a line whose
  rects have no outline now keeps the strategy's own mask, and an outline-less rect inside an
  outlined line (an endpoint anchor) contributes only the line's median core band. *Why:*
  shorter crops with the line's whole own components, every character benefits (not only
  vowel signs), so TextEdit can move too. *Expected Δ vs `crop_ink`:* dense −0.002 to −0.004,
  circular −0.003 to −0.006, mahavakyartha −0.001 to −0.003, moderate about −0.001, dvadasha
  about −0.0005; pooled about −0.001 / −0.0007. C − A about 0. *Risk:* valley cuts on dense
  pages where lines touch; some neighbour fragments on dvadasha.
- **`ink_rot`** (combination of round 1's two passes; runs only if `craft_rot` confirms as a
  winner). *Change:* `--craft-recipe expc_craft_rot` with `ink_completion_px` 10. *Why:* the
  two act at different stages (nodes on circular; crop ink everywhere), so they should add.
  *Expected Δ vs `crop_ink`:* circular −0.010 to −0.017 / −0.010 to −0.013, elsewhere about 0
  (dvadasha trains CRAFT in fold 5 only); pooled about −0.001 / −0.0012. C − A on circular
  below 0 (seed 1111 of `craft_rot`: −0.004 / −0.007, through sync), dense about 0. *Risk:*
  its gain rides on circular's noise (±0.009 per seed there).

Not proposed: `ink_completion_px` 6 or 16 (proxy shows no difference from 10); a
rotation-averaged editor at detection; union or base-map fusion (`crop_ink` already removes
most of circular's crop-side penalty: +0.0003 against +0.0024).

**Round 3 pre-registration** (2026-11-17 09:17, before `ink_rot`'s confirm finished; written
after round 2's screens, a reading of their deterministic cells, an independent juxtaposition
review and the checks listed per candidate). Round 2: `ink_gate` and `ink_colfix` were
screen-rejected; `ink_rot` passed its screen (confirm running, verdict about 12:30). The
candidates assume `ink_rot` becomes the incumbent and build on it (`--craft-recipe
expc_craft_rot`, `ink_completion_px` 10). If `ink_rot` is not a winner, round 2 has no winner;
if it is not a compounding carrier either, the stop rule fires: these screens are then
cancelled, not judged, and that is recorded. They start before the verdict so the GPUs do not
idle; a screen reads only `ink_rot`'s seed 1111, which is complete.

Insights they build on:
- Adding the line's own ink in the OCR's familiar crop style wins (`crop_ink`; its base-OCR
  cells gain too). Changing the crop style loses through the pretrained OCR's prior
  (`crop_notrim`, `crop_curvepad`, `ink_colfix`, whose crops the base OCR reads +0.013 worse
  pooled).
- Rotation helps circular because the GNN groups CRAFT_k's nodes into rings better (`craft_rot`
  vs r2: C −0.019 on circular, perfect-GNN C ≈ 0; closed rings per page 0.43 → 0.57). Its cost
  on upright text is small in the deterministic C cell (dense +0.0010, mahavakyartha −0.0015),
  though its editor deletes more on-ink peaks on dense (1.5 → 2.7 per page).
- GNN fine-tuning does not repeat on dense and circular. The G control (identical GNN inputs
  in both roots) moved −0.0027 on dense between `craft_rot` and r2, all seeds below 0, and
  0.56 → 0.49 Page CER on one circular fold; mahavakyartha repeats exactly. Cells with G
  carry this noise there. `ink_rot`'s dense screen gain (−0.0045 / −0.0074) matches its own
  G and GO drift; its circular C gain (−0.0173) is real.
- Remaining own-ink loss with `ink_completion_px` 10 (training-page proxy, human baselines):
  circular 3.0%, dvadasha 1.3% (1.2% in ink joined to the neighbouring line), mahavakyartha
  1.3%, dense and moderate ≤ 0.2%. Of the nodes humans added because CRAFT missed them, 30%
  on dense and 47% on moderate sit at a line end: a crop cut from detected nodes stops
  before them.

- **`rot_end`** (new idea: ink completion along the line). *Change:* research key
  `ink_end_pitch` 1.5. Beyond each end of an open line's mask, a dark-ink component is added
  when it ends within 1.5 × the line's pitch (median spacing of its rect centres; ≥ 3 rects),
  stays within the mask's rows ± 2 px (crop height and glyph scale unchanged), is nearer this
  line's polyline than any other's, and touches the mask or lies ≤ 0.5 pitch past it (then
  bridged over the rows they share). Only the part beyond the mask's end is added; the span
  is left to ink completion. *Checks:* unit test; default and `ink_completion_px` 10 re-cuts
  byte-identical to the round-2 snapshot (1660 / 1660 files); on fold-1 test layouts (base
  CRAFT, pretrained and perfect GNN; no transcription read) it extends 4-18% of the lines
  (dvadasha 4%, circular 6%, dense and moderate 15%, mahavakyartha 18%) by a median 6-17 px,
  and changes the crop height of at most one line per manuscript. Zoomed views show the tails
  of last characters, separator dots and dandas, the cut-off half of a large character, and
  one frame stroke on circular. *Expected Δ vs `ink_rot`:* dense −0.001 to −0.004, moderate
  −0.001 to −0.002, mahavakyartha −0.001 to −0.003, circular ± 0.003, dvadasha ≈ 0; pooled
  about −0.0006 / −0.0004. Deterministic check: pred and perfect-GNN `none` drop on dense,
  moderate and mahavakyartha, while human `none` barely moves (human baselines reach the
  corrected end nodes). C − A about 0 (training crops are cut from human baselines). *Risk:*
  marginal marks after a line's end; a gain near the noise floor.
- **`rot_clip`** (refinement of `crop_ink`: a stronger ink completion). *Change:* research
  key `ink_completion_clip`. A component that touches the mask but runs on past the
  completion canvas (this line's matra joined to the neighbouring line's ink, or a long
  stroke) is no longer skipped: its pixels nearer this line's baseline than any other's
  (exact nearest-baseline ownership) and within the canvas are added where they connect to
  the mask. Components ending inside the canvas are handled as before. *Checks:* unit test;
  byte identity as above; training-page proxy, own-ink recall `ink_completion_px` 10 → clip:
  dvadasha 0.987 → 0.9965, mahavakyartha 0.987 → 0.993, circular 0.970 → 0.977, dense and
  moderate +0.0006; neighbour share and crop heights unchanged (circular median +3 px). The
  proxy shares the rule's ownership, so it cannot show ownership errors. Zoomed views: thin
  slivers where two lines touch. *Expected Δ vs `ink_rot`:* dvadasha −0.001 to −0.002 Page
  CER (vowel signs: Page CER more than TextEdit), mahavakyartha −0.001 to −0.002, circular
  about −0.002, dense ± 0.003; pooled about −0.0008 / −0.0002. C − A about 0. *Risk:*
  `ink_gate`'s failure mode (nearest-baseline ownership is coarse where dense lines nearly
  touch); a TextEdit tie.
- **`rot_p75`** (refinement of `craft_rot`: a stronger setting). *Change:* `--craft-recipe
  expc_craft_rot_p75`, three quarters of each batch rotated instead of half; crops as
  `ink_rot`. *Expected Δ vs `ink_rot`:* circular −0.003 to −0.010 on both metrics, dense 0
  to +0.003, others ≈ 0; pooled about −0.0003 / −0.0005. C − A about 0. *Risk:* more on-ink
  deletions on upright text.

Not proposed: an ink gate on the editor's deletions and additions at detection (iteration 6
screened geometry-gated deletion and addition rules with no gain; expected about −0.0003
pooled; its thresholds would be read off human edits of pages that are test pages in other
folds); additions of detached diacritics (≤ 0.15% of own ink outside circular crops); a
rotation-averaged editor (tied in iteration 6); scale augmentation (weak motivation).

**Round 4 pre-registration** (2026-11-17 13:03, before any round-4 screen; round 3's screens are
about half done, with no round-3 verdict yet). Incumbent: `ink_rot`. The candidates come from
three independent ideation agents: crop and unwrap, CRAFT, and cross-stage. Each got the problem,
the scope and the measured headroom, with earlier results only as brief inspiration (user
decision about 11:55). They were implemented and checked here. Every check reads no
transcription.

- **`rot_topo`** (new idea; baseline topology in the crop stage).
  - *Change:* research keys `baseline_single_pass`, `ring_close_min_turns` 0.875 and
    `ring_check_closed`, in `geometry.normalize_baseline_topology`. The strategy and the unwrap
    apply them identically (`research_topology_kwargs`); lines with a reading annotation are
    untouched.
  - *Mechanism:*
    - The GNN export traces each line with a backtracking walk over all its edges
      (`trace_component_with_backtracking`). A predicted line with a spur is walked partly
      twice, once reversed.
    - Today's normalisation repairs only walks that mirror as a whole, and near-horizontal
      lines.
    - On circular (CGO, depth 3) such strips read at 0.50 characters per node, against 1.86
      elsewhere, and often exceed the OCR's 2000 px width.
    - The repairs: the longest simple path replaces such a walk; a near-complete open ring
      (circle fit, 7/8 to 1.15 turns) is closed, so the existing ring rule cuts it at the top
      instead of at the GNN's break; a closed walk that is not ring-like (for example a cycle
      over collinear nodes) is read as an open line.
  - *Checks:*
    - Unit test; default and `ink_completion_px` 10 re-cuts byte-identical (1660 / 1660).
    - On the incumbent's fold-1 layouts (3 seeds), it changes 11 of 254 circular predicted
      lines (8 spines, 4 ring closures), 4 of 1247 dvadasha lines and 1 moderate line.
    - It changes 0 lines in dense and mahavakyartha, 0 perfect-GNN lines and 0 training-crop
      lines (human baselines never re-walk, and human rings are closed or annotated). So
      training is unchanged and C − A cannot move.
  - *Expected Δ vs `ink_rot`:* circular −0.01 to −0.03 on both metrics, others ≈ 0; pooled
    about −0.001 / −0.002. The deterministic predicted cells (none, G) show it without OCR noise.
  - *Risk:* where two ring rows merged, the spine still mixes them. In a third of rings, the
    human cut sits 2-5 pitches from the top.
- **`rot_scale`** (new idea; strip framing).
  - *Change:* research key `native_scale_ink_core_ratio` 3.79 (stable unwrap). Each strip is
    framed to 3.79 × its ink-core band (the rows holding the central 60% of its ink). 3.79 is
    the median crop/band ratio of the OCR's pretraining manuscript (vadakautuhala, 83 lines, no
    test data). Framing pads with page-median rows or drops ink-free rows only. Lines narrower
    than 3× their height are untouched. Polygons are unchanged, so Page CER's line order is
    too.
  - *Mechanism:* a strip's height is set by its tallest marks, so the glyph scale at the 50 px
    input is accidental. Dvadasha's ink core reaches the input at 14-16 px, against 13 px in
    the pretraining crops.
  - *Checks:*
    - Unit test; byte identity as above.
    - Fold-1 training crops: dvadasha pads 34 of 44 lines (median height ×1.15), mahavakyartha
      ×1.10, dense ×1.07, moderate ×0.97, circular ×0.98 (60 of its 80 short lines untouched).
    - The ideation agent's OCR-confidence proxy (entropy per emitted character, paired line
      bootstrap): with the depth-3 OCR on dvadasha, −0.016 [−0.027, −0.005].
  - *Expected Δ vs `ink_rot`:* dvadasha −0.001 to −0.004, dense −0.002 to −0.005,
    mahavakyartha −0.001 to −0.003, moderate and circular ≈ 0; pooled about −0.0015 / −0.001.
    C − A about 0 (training and test crops change alike).
  - *Risk:* overshoot (the dvadasha proxy optimum is nearer +10%). Taller strips cost glyph
    resolution (`crop_curvepad`), though here only where the native scale is above the
    pretraining scale.

Designed but held for the GPU budget (fixed here; run only if round 3's screens leave room):
- **`rot_decbal`** (CRAFT): count every decision once in the editor's loss. Each edit region
  and each kept-peak basin contributes its own mean error, averaged over the units of the
  batch. The CRAFT agent measured that one edit weighs 7× (circular) to 74× (moderate) as much
  as a kept peak, while edits are only 1-6% of decisions. Outside circular, most of the
  editor's edits on test pages are wrong (dense: 40 of 44 deletions remove characters the
  human kept). Expected pooled −0.0004 to −0.0009. Risk: circular gives back part of its CRAFT
  gain.

Not run:
- an exemplar gate on additions (needs base features at detection; the bank is thin at depth
  1);
- a stricter deletion threshold (circular loses 115 correct deletions for 76 recovered nodes);
- interline dots to the line below (moves Page CER only, since TextEdit drops anusvara);
- blank end margins (within noise);
- extra CRAFT nodes along continuous ink (the agent tested it: worse grouping).

Harness finding (cross-stage agent): the perfect-GNN arm is biased on circular. It builds each
line from a minimum spanning tree, so its rings open at their largest gap, and the human cut
only sets the reading direction. Circular's perfect-GNN score, GNN gap and node gap are
therefore inflated. The decision cell is unaffected. Fixing it is a harness change, not made
here.

**Round 5 pre-registration** (2026-11-18 01:34). This is the juxtaposition step, written after every
round-3 and round-4 screen and launched before its parents' confirms finish, so the GPU budget
(about 12:00) can hold it. Screen results against `ink_rot`:
- `rot_topo` −0.0022 / −0.0021 (confirm running, top queue priority);
- `rot_clip` −0.0001 / −0.00004 (confirm queued);
- rejected: `rot_end`, `rot_p75`, `rot_scale`, `rot_decbal`.

- **`rot_topoclip`** (combination of the two screen passes).
  - *Change:* `expc_craft_rot` with the crop overrides of both (`ink_completion_px` 10,
    `ink_completion_clip`, `baseline_single_pass`, `ring_close_min_turns` 0.875,
    `ring_check_closed`).
  - *Why:* both are crop-stage changes acting on different lines, so their effects should add.
    The topology repairs act on predicted baselines (circular rings and re-walked lines, a few
    moderate and dvadasha closed walks). The clip acts on ink joined to the neighbouring line,
    mostly on dvadasha and mahavakyartha.
  - *Expected Δ vs `ink_rot`:* about the sum: pooled about −0.0023 / −0.0021; circular from the
    topology repairs, dvadasha from the clip. C − A about 0 (the topology repairs leave
    training unchanged; the clip changes training and test crops alike).
  - *How it is judged:* like any candidate against `ink_rot`. Its screen runs at the lowest
    queue priority (cap 9, behind `rot_topo`'s confirm at 11 and `rot_clip`'s at 10), so the
    budget may allow only its screen. The final report states whether its parents were
    confirmed.

**Round 1 run record** (operational; none of it reads a result).

| When (2026-11-16) | What |
| --- | --- |
| 14:41-15:00 | Read-only harness audit by an independent agent. Fixed before any run: the queue could reach GPU 0 (now `allowed_gpus`, plus `max_jobs_by_gpu`, `free_window_by_gpu`, a cross-queue 90 s start stagger per GPU, and a foreign-process refresh after each start); crop overrides did not reach the unwrap of predicted and perfect-GNN test crops (9 unwrap-level keys; `runners._prepare_generated_layout_page` now passes them, `None` when empty); recipe validation refuses unknown CRAFT recipe fields and geometry-aware fusion; the recipe identity includes the CRAFT recipe's resolved settings; `expc_checks.py` prints HARD control failures against the incumbent (CRAFT_0 always; CRAFT_k checkpoints when training is unchanged; node, sync and perfect-GNN statistics when nodes are unchanged); `expc_compare.py` withholds verdicts on partial data. 37 harness tests pass |
| 15:05 | Three smokes and four CPU-free diagnostics started at once on GPU 2: OOM (48 GB) in 3 of them. Discarded (`*_smoke_oom_1505/`) and rerun one at a time. Lesson: always launch through the queue (allocator setting, stagger) |
| 15:05-15:15 | Diagnostic (detections only): the `craft_recipe_2` CRAFT ladder on GPU 2 reproduces revision 2's node edits on circular and dense fold 1 exactly |
| 15:18-16:46 | Screens launched as smokes passed: `craft_rot` 15:18, `craft_union` 15:30, `crop_notrim` 15:32, `craft_inkcov` and `crop_curvepad` 15:54, `crop_ink` 16:45. GPU 1 joined at 15:48 (free since at least 14:55; cap 4 of our jobs there) |
| 16:10 | GPU 2's cap raised from 8 to 11 of our jobs, start guard 28 GB (it ran at 3-25% utilisation with 8 jobs: the folds are mostly CPU-bound). Concurrency does not change what is computed (the HARD controls would catch numeric drift); the first finished fold reproduced CRAFT_0 and every untuned cell exactly |
| 16:56 | `expC_search/auto_stage.sh` per candidate: when a screen finishes with no failed job and no HARD failure, aggregate, compare, and confirm if `screen_pass` (runbook steps 4-5, mechanically) |
| 17:15-17:50 | GPU 1's cap raised to 8, then 11 (same 28 GB start guard as GPU 2): it had no foreign process since at least 14:55 |
| ~18:30 | **User decision (runbook amendment):** later rounds take inspiration from round 1's winners and the insights gained from them ("juxtapose and be creative"), and may also include entirely new creative candidates, without cheating or data leakage. Same pre-registration and winner rules. The user also proposed a new crop idea, confirmed in two exchanges: a **per-column envelope** (expand to the line's own ink and trim a neighbour's ink column by column, with horizontal cuts only, in the unwrapped frame whose columns are orthogonal to the local baseline edge; touching ink of two lines handled with line statistics; fast). It becomes the round-2 candidate `crop_column` |
| ~19:00 | `crop_column` built (research key `column_envelope`, absent from production configs; default re-cuts reproduce revision 2's files byte for byte). Design steps, each checked on fold-1 training pages only (human baselines, no transcription): (1) per-column runs through bridged ink brought in neighbours' matra tips and made crops 40% taller on dvadasha; (2) ink ownership by whole 2D component (touches the core, or its centre is nearer this baseline: one exact distance transform per page) removed them; (3) the per-column extent capped at 0.6 × the line's median CRAFT core height (Devanagari matras and below-base signs reach about half a body height), which keeps crop heights near today's (the unwrap makes a crop as tall as its tallest column, and the OCR input is 50 px high); (4) the user pointed out that diacritics are often separate ink bodies and a matra can look separate within a column: each column now reaches the farthest own-ink pixel within the cap, gaps or not (ownership decides, not contiguity); (5) components cut off by the canvas edge count only when they touch the core. 41 line-segmentation tests pass |
| ~19:10 | User asked for common-sense checks and diagnostic statistics. Ink proxy on the fold-1 training pages (dark-in-every-channel ink owned by its nearest human baseline within 0.75 × the page's line spacing; a diagnostic, not gold, nothing fitted to it), `app/tests/logs/expC_search/diag_crop/crop_proxy_results.json`. Own-ink recall default → column envelope: circular 0.961 → 0.966, dense 0.998 → 0.996, moderate 0.997 → 0.996, mahavakyartha 0.978 → 0.982, dvadasha 0.984 → 0.981; neighbour-ink share 0.010 → 0.007, 0.005 → 0.007, 0.006 → 0.018, 0.006 → 0.009, 0.027 → 0.040; crop height p90 lower everywhere (circular 108 → 93, dense 138 → 120). For the round-1 crop candidates: `crop_notrim` raises dvadasha's neighbour share to 0.156; `crop_curvepad` has the best circular recall (0.974) and 0.030 neighbour share; `crop_ink` 0.970 / 0.011. No line is lost or emptied by any variant (388 lines). Recall headroom by this proxy is small except on circular (~4% of own ink outside the polygon) and mahavakyartha (~2%) |
| 2026-11-17 07:01-07:31 | `ink_rot`'s confirm queue waited out GPU 1's 30-minute free window before using it (GPU 1 had no foreign process since 16:12 the day before). Waiving the window on a running queue was not done: the window protects a shared card, and a waiver needs a hand check before a launch (`KNOWN_FREE`) |
| 2026-11-17 08:20-09:15 | Round 3 built: research keys `ink_end_pitch` and `ink_completion_clip` (absent from production configs), registry entry `expc_craft_rot_p75`. Tests: 7 research opt-in tests, 63 line-segmentation and fusion tests, 37 harness tests pass. Default and `ink_completion_px` 10 re-cuts of all five manuscripts' fold-1 training pages are byte-identical to the round-2 code snapshot (1660 / 1660 files; only the output-folder path differs inside the metadata). Diagnostics (no transcription read): see the round-3 pre-registration |
| 2026-11-17 08:52-08:56 | Round-3 smokes launched (health checks only). They started before the pre-registration was written down (09:17); no smoke result enters a decision |
| 2026-11-17 09:20-09:27 | Round-3 screens launched as their smokes passed (no HARD failure, no flag; CRAFT_k checkpoints of `rot_end` and `rot_clip` equal `ink_rot`'s smoke; each new key's counter is present in every cut path: training crops, human, predicted and perfect-GNN layouts), with `auto_stage_r3.sh` (confirms only if `ink_rot` wins) |
| 2026-11-17 09:31 | Another user's process (`climatology.py`, 5.4 GB) arrived on GPU 1. The queues start nothing more there while it stays (AGENTS.md); `ink_rot`'s jobs already on GPU 1 run on. Round 3 runs on GPU 2 meanwhile. Queue quirk noted: `EXPC_KNOWN_FREE_GPUS` waives only the default 10-minute window, not a longer per-GPU window (GPU 1: 30 minutes), so a waived GPU 1 still waits 20 minutes after a launch (errs on the safe side; not changed) |
| 2026-11-17 10:10 | **User request:** another user needs GPU 1, so no more runs are queued there. Every live queue's `config.json` (`ink_rot`'s confirm and the three round-3 screens) and `launch.sh` (later confirms) now allow GPU 2 only; the queues logged the change at 10:10-10:11. The one job of ours left on GPU 1 (`ink_rot` dvadasha seed 3333 fold 5, 2.3 GB, started 08:52) runs to its end. The rest of the search runs on GPU 2 alone |
| 2026-11-17 10:17 | **User request:** stop that last GPU-1 job and rerun it on GPU 2 without risking OOM. Stopped (SIGTERM; the main queue records it as failed, exit −15). A one-job queue (`expC_ink_rot/_queue_rerun/`, a byte-identical copy of the same code snapshot, tree `74502cd2`, same flags, GPU 2 only) reruns the fold, which always restarts from an empty folder; it starts only under the usual guards (our cap of 11 jobs on the card, at most 28 GB in use, 90 s start stagger). The round-3 screens' cap was lowered to 10 until the rerun starts, so it gets the next slot (`restore_caps_after_rerun.sh`). `auto_stage_r2_rerun.sh` replaces `ink_rot`'s automation: it accepts exactly this one failure in the main queue, requires the rerun's DONE.json, then checks, aggregates and compares as before |
| 2026-11-17 ~11:55 | **User decision (runbook amendment):** about 24 hours of GPU 2 remain (to about 12:00 on 2026-11-18) and are to be used fully: keep iterating (ideate, screen, juxtapose, repeat) until that budget is spent. A round without a winner no longer ends the search early: the next round proposes new ideas against the unchanged incumbent (screen and winner rules unchanged). Ideation goes to dedicated subagents whose context is not anchored on earlier candidates (earlier results serve only as inspiration). Clean up disk safely by deleting fine-tuned models of failed and old candidates; keep experiment hygiene and common-sense checks |
| 2026-11-17 12:10 | Disk cleanup (runbook step 7; user request): the six screen-rejected roots (`craft_union`, `craft_inkcov`, `crop_notrim`, `crop_curvepad`, `ink_gate`, `ink_colfix`; fine-tuned models deleted earlier) lost their per-fold `layouts/` folders (manuscript copies, heatmaps and crops of the 24 layout variants, about 1 GB per fold). Kept: every fold's summary, records, checks, manifest and predictions, `_aggregate_s1111/`, the comparisons and `_queue/` logs (about 3.4 GB per root). Free space 937 → 1172 GB. Full roots hold only about 5 GB of model files each (the harness keeps the last step's checkpoints of a few folds) |
| 2026-11-17 12:00-13:00 | Round-4 ideation by three independent agents (crop/unwrap, CRAFT, cross-stage; earlier results only as inspiration). Their checks read no transcription. Selected: `rot_topo` (cross-stage) and `rot_scale` (crop); `rot_decbal` (CRAFT) designed and held for budget. Code: geometry research topology kwargs (`research_topology_kwargs`, applied by the strategy and all unwrap call sites), unwrap `_research_native_scale`; 75 line-segmentation, baseline-normalisation and fusion tests and 37 harness tests pass; default and `ink_completion_px` 10 re-cuts byte-identical (1660 / 1660) |
| 2026-11-17 13:03 | Round 4 pre-registered |
| 2026-11-17 13:16 / 13:33 | `rot_topo` and `rot_scale` screens launched after clean smokes (no HARD failure, no flag): `rot_topo`'s rules fired only on predicted layouts (19 actions; none on human, perfect-GNN or training crops); `rot_scale`'s framing applied in every cut path (training, human, perfect-GNN, predicted crops). Both smokes got the next GPU-2 slots by lowering the round-3 screens' cap to 10 until they started (`priority_until_started.sh`). Automation: `auto_stage.sh <candidate> expC_ink_rot` (auto_r4.log) |
| 2026-11-17 21:02 | Queue priorities for the remaining GPU-2 budget (about 150 fold jobs to 12:00, against about 130 queued): `rot_topo`'s confirm and the `rot_scale` and `rot_decbal` screens keep the cap of 11; `rot_clip`'s confirm (a screen pass by −0.0001 / −0.00004) gets 9, so it starts jobs only while fewer than 9 of ours run, and runs mostly after the others drain. Order only; every confirm still runs |
| 2026-11-18 01:34-01:55 | Round 5 (`rot_topoclip`) pre-registered, smoked (no HARD failure, no flag; both changes fire: 928 clipped components, ring closures and spines) and screened at the lowest queue priority: `rot_topo`'s confirm 11, `rot_clip`'s confirm 10, `rot_topoclip` 9 |
| 2026-11-18 03:28 | `rot_topoclip`'s cap raised from 9 to 10, equal to `rot_clip`'s confirm (`rot_topo`'s confirm keeps 11): with strict order the round-5 screen would start only after `rot_clip`'s 41 remaining confirm jobs and end past the budget (about 12:00); sharing lets both end around 11:00-12:00 |
| 2026-11-18 05:30 | `rot_topo`'s confirm finished; `rot_clip`'s confirm and `rot_topoclip`'s screen both back to the cap of 11 (equal priority, all 11 GPU-2 slots) |
| 2026-11-18 07:30 | `rot_topoclip`'s automation stopped before its screen ended: a confirm launched at about 09:00 could not finish within the budget (about 12:00) and would delay `rot_clip`'s confirm. Its screen is checked, aggregated and compared by hand (against `ink_rot`, as pre-registered, and against the new incumbent `rot_topo`); a screen pass is reported as such, without a confirm |
| 2026-11-17 18:57 | `rot_decbal` built as pre-registered: `RecipeConfig.edit_norm` ("pixel" default; "decision": unit labels per batch, one for each edit region and each kept basin outside edits, warped with the masks; the mean of the units' own mean errors replaces the edit and kept-peak terms; the distillation term is unchanged), registry entry `expc_craft_rot_decbal`. Same crops and augmentation draws as `expc_craft_rot` (unit-tested), production defaults unchanged (all CRAFT suites pass: fusion and training 22, anchored detection 10, active learning 26, just-in-time detection 25). Harness fix: `expc_checks._craft_settings` reads a training-config field missing from an older manifest as its default, so "same training" still matches across code versions and the CRAFT_k checkpoint control is not silently skipped |

**Round reports.**

*Round 1* (screens 2026-11-16 15:18-23:29; confirms to 2026-11-17 05:03; 150 screen and 100
confirm fold jobs, 0 failed, no HARD control failure in any fold).

- **Winners:** `crop_ink` (best winner: −0.0032 / −0.0014, established on both metrics) and
  `craft_rot` (−0.0010 / −0.0010, not established). **New incumbent: `crop_ink`**
  (`app/tests/logs/expC_crop_ink/`). Rejected at the screen: `craft_union`, `craft_inkcov`,
  `crop_notrim`, `crop_curvepad`.
- **Table a (Δ CGO vs revision 2, 3 seeds, Page CER / TextEdit):**

  | Candidate | d1 | d2 | d3 |
  | --- | --- | --- | --- |
  | `crop_ink` | −0.0036* / −0.0013* | −0.0034* / −0.0015* | −0.0032* / −0.0014* |
  | `craft_rot` | +0.0002 / −0.0001 | −0.0005 / −0.0004 | −0.0010 / −0.0010 |

  \* = established (page interval excludes 0 and all seeds agree).
- **Table b (each part's own contrasts, depth 3, candidate / revision 2):**
  - `crop_ink` (cropping): human-layout base OCR (human:none) pooled 0.1641 / 0.1552 against
    0.1691 / 0.1574, dense 0.2269 against 0.2371; human:O pooled 0.0970 / 0.0933 against 0.1010
    / 0.0949; circular crop side (CGO_indep − CGO_indep_basecut) +0.0007 / +0.0014 against
    +0.0032 / +0.0021 (ink completion removes most of the CRAFT_k-heatmap crop penalty); CGO −
    GO pooled −0.0009 / −0.0010 against −0.0015 / −0.0014; GNN gap (CGO − perfect GNN CO)
    +0.0192 / +0.0250 against +0.0179 / +0.0241.
  - `craft_rot` (CRAFT): C − none (CRAFT alone; deterministic, no OCR training) circular −0.0250
    / −0.0355 against −0.0056 / −0.0162; CO − O circular −0.0355 / −0.0494 against −0.0124 /
    −0.0219; CGO − GO circular −0.0244 / −0.0246 against −0.0097 / −0.0138, dense +0.0021 /
    +0.0046 against −0.0045 / −0.0013; node gap (perfect GNN CO − human CO) about unchanged.
    Rotation augmentation makes the editor detect circular's rotated characters better
    (strays elsewhere cost dense a little once the GNN is on).
- **Table c (compounding, depth 3; C − A = CGO − CGO_indep, Page CER / TextEdit {seed range}):**

  | | circular | dense | pooled |
  | --- | --- | --- | --- |
  | revision 2 | +0.0034 / +0.0013 | −0.0014 / +0.0007 | −0.0004 / +0.0000 |
  | `craft_rot` | −0.0012 / −0.0023 {−0.0091, +0.0094} | +0.0027 / +0.0025 | +0.0000 / +0.0003 |
  | `crop_ink` | −0.0010 / −0.0002 {−0.0075, +0.0077} | +0.0010 / +0.0010 | −0.0002 / +0.0003 |

  **No compounding spotted**: on circular both winners move C − A below 0 (towards
  compounding) but the seeds disagree. `craft_inkcov`'s strongly negative C − A at its screen
  (dense −0.034, established) came with a much worse CGO: C's re-cut OCR only adapts to bad
  crops better than A's, which is not a gain. So far C's training (re-cut, sync) and A's tie
  under every confirmed recipe.
- **Production changes:** none was needed to run; every candidate is opt-in research code
  (registry names, research crop keys). Adopting `crop_ink` in the GUI would mean setting
  `ink_completion_px` in the production strategy's runtime config (and the GUI's training and
  recognition crops share that strategy); adopting `craft_rot` would mean switching
  `RUNTIME_CRAFT_RECIPE`. Both need the user's go-ahead (and the held-out check of open
  decision 2).
- **Lessons for round 2:** whole own-ink components beat raw recall; crop height costs at the
  50 px OCR input; neighbour ink hurts the base OCR and is only partly learned away; a learned
  coverage heatmap generalises badly; rotation augmentation pays on rotated text.

*Round 2* (screens 2026-11-17 00:01-07:47; `ink_rot`'s confirm 07:01-12:22; 75 screen and 50
confirm fold jobs, none failed except one confirm fold stopped on purpose and rerun, no HARD
control failure).

- **Winner:** `ink_rot` (−0.0015 / −0.0012; Page CER established). **New incumbent: `ink_rot`**
  (`app/tests/logs/expC_ink_rot/`; score 0.1214 against `crop_ink`'s 0.1227). Rejected at the
  screen: `ink_gate`, `ink_colfix`.
- **Table a (Δ CGO vs `crop_ink`, 3 seeds, Page CER / TextEdit):**

  | Candidate | d1 | d2 | d3 |
  | --- | --- | --- | --- |
  | `ink_rot` | −0.0002 / −0.0004 | −0.0009 / −0.0009 | −0.0015* / −0.0012 |

  \* = established.
- **Table b (`ink_rot`'s CRAFT contrasts, depth 3, candidate / `crop_ink`, Page CER / TextEdit):**
  - CRAFT fine-tuning alone (C − none):
    - pooled −0.0013 / −0.0034 against −0.0002 / −0.0015;
    - circular −0.0223 / −0.0351 against −0.0043 / −0.0155;
    - dense −0.0016 / −0.0035 against −0.0031 / −0.0025.
  - With everything fine-tuned (CGO − GO):
    - pooled −0.0026 / −0.0023 against −0.0009 / −0.0010;
    - circular −0.0274 / −0.0258 against −0.0110 / −0.0164;
    - dense −0.0041 / −0.0008 against −0.0010 / +0.0008.
  - Node gap (perfect-GNN CO − human CO): pooled +0.0056 against +0.0052, circular +0.0385
    against +0.0351, dense +0.0119 against +0.0104. Rotation does not find more true
    characters: its deletions of real ones on upright dense text show here. Its gain is in
    how the GNN groups the nodes.
  - Crop side (CGO_indep − CGO_indep_basecut): about 0 everywhere, as for `crop_ink`.
- **Table c (C − A, depth 3, Page CER / TextEdit {Page CER seed range}):**

  | | circular | dense | pooled |
  | --- | --- | --- | --- |
  | `crop_ink` | −0.0010 / −0.0002 {−0.0075, +0.0077} | +0.0010 / +0.0010 | −0.0002 / +0.0003 |
  | `ink_rot` | −0.0039 / −0.0026 {−0.0223, +0.0062} | −0.0064 / −0.0031 {−0.0173, +0.0001} | −0.0014 / −0.0002 |

  **No compounding spotted.** On dense, two seeds are clearly below 0 and the third is at
  +0.0001, so the all-seeds rule misses by a hair. Dense also carries GNN noise (next point).
- **Harness finding: GNN fine-tuning does not repeat on dense and circular.**
  - The G cell (base CRAFT, fine-tuned GNN, base OCR) has identical inputs in any two roots
    with the same crops. Yet at depth 3 it moved between `ink_rot` and `crop_ink`: dense
    −0.0035 / −0.0054, circular +0.0026 / +0.0046. It also moved between `craft_rot` and r2:
    dense −0.0029 / −0.0052, and 0.56 → 0.49 Page CER on one circular fold.
  - It repeats exactly on mahavakyartha and dvadasha, and at depth 1 everywhere: the drift
    builds up over continued training steps.
  - So G is not an exact control on dense and circular, and every cell with G carries this
    noise there. A G move there is GNN rerun noise, not a bug and not a disqualification.
- **Production changes:** none was needed to run. Adopting `ink_rot` in the GUI means
  `ink_completion_px` 10 in the production strategy's runtime config plus `RUNTIME_CRAFT_RECIPE
  = "expc_craft_rot"` (renamed for production). Both need the user's go-ahead and the held-out
  check of open decision 2.
- **Lessons for round 3:** see the round-3 pre-registration. Crop-style changes lose through the
  pretrained OCR's prior. `ink_colfix`'s TextEdit gain shows the per-column idea reads
  consonants better, but its marks need an OCR used to its crops.

*Round 3* (screens 2026-11-17 09:20-19:25; against `ink_rot`).

- **No winner yet.**
  - `rot_end` was rejected at the screen (−0.0004 / +0.0002), and so was `rot_p75` (+0.0006 /
    +0.0003).
  - `rot_clip` passed by a hair (−0.0001 / −0.00004) and lost its confirm (+0.0003 / −0.0003).
    It is a **compounding carrier**: compounding was spotted and established on circular (C − A
    −0.0103 / −0.0052, all seeds below 0), the only one in the search.
- **Lessons:**
  - Ink appended past line ends is as often noise (marginal marks, frame strokes) as a missed
    character.
  - Rotating three quarters of each batch overshoots; half is nearer the optimum (`rot_p75`'s
    CRAFT-only cell was worse on circular and dense).
  - The clip helps dvadasha and mahavakyartha, where vowel signs sit on this line's side of
    ink joined to the next line. Its nearest-baseline ownership hurts moderate (deterministic
    base-OCR cell +0.0018 / +0.0018).

*Round 4* (screens 2026-11-17 13:16 to 2026-11-18 01:33; `rot_topo`'s confirm 21:01-04:56;
candidates from three independent ideation agents; against `ink_rot`).

- **Winner:** `rot_topo` (−0.0004 / −0.0013; score 0.1206 against `ink_rot`'s 0.1214).
  **New incumbent: `rot_topo`** (`app/tests/logs/expC_rot_topo/`). Rejected at the screen:
  `rot_scale` (+0.0024 / +0.0019) and `rot_decbal` (+0.0023 / +0.0029).
- **Table a (Δ CGO vs `ink_rot`, 3 seeds):**

  | Candidate | d1 | d2 | d3 |
  | --- | --- | --- | --- |
  | `rot_topo` | −0.0013* / −0.0024 | −0.0014* / −0.0021* | −0.0004 / −0.0013 |

- **Table b (crop contrasts, depth 3, candidate / `ink_rot`):**
  - Human-layout cells are unchanged (human:none identical; human:O 0.0971 / 0.0934 against
    0.0973 / 0.0934, OCR noise).
  - GNN gap (CGO − perfect-GNN CO): pooled +0.0172 / +0.0226 against +0.0176 / +0.0241;
    circular +0.0774 / +0.0524 against +0.0821 / +0.0655. The crop stage now absorbs part of
    the fixed GNN's ring errors.
  - CRAFT gain (CGO − GO): circular −0.0184 / −0.0179 against −0.0274 / −0.0258. Rotation and
    the topology repairs both fix ring traversal, so they partly overlap.
  - Crop side: about 0.
- **Table c (C − A, depth 3):** circular +0.0002 / +0.0001 {−0.0135, +0.0118}; dense −0.0004 /
  +0.0021; pooled −0.0003 / +0.0005. No compounding, as designed: training is unchanged.
- **Lineage so far, `rot_topo` vs revision 2 (3 seeds, depth 3):**
  - pooled −0.0050 / −0.0038 (0.1250 → 0.1200 and 0.1250 → 0.1212), established on both
    metrics at every depth (d1 −0.0050 / −0.0041, d2 −0.0057 / −0.0045);
  - circular −0.0249 / −0.0240, established;
  - dvadasha −0.0037 / −0.0015, established;
  - mahavakyartha −0.0059 / −0.0025 (Page CER established);
  - dense −0.0038 / +0.0001; moderate −0.0023 / −0.0018.
- **Lessons:**
  - The largest crop-stage lever this round was not ink but the reading path: how the crop
    stage turns a predicted graph (a backtracking walk, an open ring) into a strip.
  - An OCR-confidence proxy (entropy) can point the wrong way (`rot_scale`). The deterministic
    base-OCR cells are the reliable no-training check.
  - Re-weighting the editor's loss toward decisions cost circular its CRAFT gain
    (`rot_decbal`).
- **Production:** adopting `rot_topo` means the three topology keys in the production
  strategy's runtime config (the single-pass walk is close to a bug fix of the export's
  backtracking trace), plus `ink_rot`'s two changes. Needs the user's go-ahead.

*Round 5* (screen 2026-11-18 01:55-09:13; no confirm within the budget).

- `rot_topoclip` (the best winner `rot_topo` with the compounding carrier `rot_clip`, the
  runbook's combination step): screen pass against `ink_rot` (−0.0008 / −0.0006), but worse
  than `rot_topo` alone at seed 1111 (+0.0014 / +0.0015).
- The parts add per manuscript: the clip's gains on mahavakyartha and dvadasha and its cost on
  moderate.
- Circular's comparison is dominated by `rot_topo`'s unusually good seed 1111 there.
- No compounding at its single seed (circular C − A +0.0039 / +0.0159). One seed cannot settle
  it, since `rot_clip`'s compounding needed all three.

**Final report (2026-11-18 about 11:00; the search stopped at the end of its GPU budget, with
nothing able to finish in the last hour).**

- **Lineage** (pooled CGO, depth 3, three seeds, Page CER / TextEdit):

  | Round | Incumbent after it | Δ against the previous incumbent | Pooled CGO |
  | --- | --- | --- | --- |
  | 0 | revision 2 | — | 0.1250 / 0.1250 |
  | 1 | `crop_ink` (ink completion) | −0.0032 / −0.0014 (established on both) | 0.1218 / 0.1237 |
  | 2 | `ink_rot` (+ rotation-equivariant CRAFT training) | −0.0015 / −0.0012 | 0.1203 / 0.1225 |
  | 3 | unchanged (no winner; `rot_clip` a compounding carrier) | — | — |
  | 4 | **`rot_topo`** (+ crop-stage baseline topology repairs) | −0.0004 / −0.0013 | **0.1200 / 0.1212** |
  | 5 | unchanged (`rot_topoclip` screened only) | — | — |

  - `rot_topo` against revision 2 directly: **−0.0050 / −0.0038, established on both metrics at
    depths 1, 2 and 3**.
  - By manuscript: circular −0.0249 / −0.0240 (established), dvadasha −0.0037 / −0.0015
    (established), mahavakyartha −0.0059 / −0.0025, dense −0.0038 / +0.0001, moderate −0.0023 /
    −0.0018.
- **Scale of the search:** 17 candidates in 5 rounds; 4 winners (`crop_ink`, `craft_rot`,
  `ink_rot`, `rot_topo`); 1 compounding carrier (`rot_clip`); 11 rejected or screened only.
  Rounds 4-5 came from three independent ideation agents (crop/unwrap, CRAFT, cross-stage).
- **Compounding (C − A, circular and dense):**
  - Spotted once, established: `rot_clip` on circular (−0.0103 / −0.0052, all seeds below 0).
    With the clip, C's coupled training (OCR re-cut on CRAFT_k's heatmap crops, GNN sync)
    gains −0.0333 Page CER on circular from CRAFT fine-tuning, against −0.0230 for A's
    independent training. The clip changes how much ink a crop takes from joined strokes, and
    the re-cut lets C's OCR learn on exactly those crops.
  - `ink_rot` came close on dense (−0.0064 / −0.0031, one seed at +0.0001).
  - Every other confirmed recipe left C − A at 0, as designed for changes that touch only test
    crops.
  - As the runbook notes, a C − A gain reaches the GUI only if it re-derives history pages
    (decision 1, a production change).
- **What was learned:**
  - Add a line's own ink in the crop style the pretrained OCR knows (ink completion); changes to
    the crop's look lose (no-trim, padding, per-column envelope, native-scale framing).
  - Rotation-equivariant CRAFT training pays on circular through better GNN ring grouping, and
    half the batch rotated is near the optimum.
  - The biggest crop-stage lever in later rounds was the reading path (`rot_topo`): the export
    traces a line with a backtracking walk, and open rings start at the GNN's break.
  - GNN fine-tuning does not repeat on dense and circular (the G control moves about 0.003).
  - Page CER orders lines by polygon centroid, so polygon-reshaping candidates also reorder
    lines (TextEdit is immune).
  - The perfect-GNN arm is biased on circular (its rings open at the largest gap).
  - OCR-confidence proxies can mislead (`rot_scale`). The deterministic base-OCR cells are the
    reliable check without training noise.
- **Caveats:**
  - Winners were picked on the same 25 folds, with no held-out set (open decision 2).
  - OCR training is not repeatable (decision 4), and GNN training is not repeatable on dense
    and circular.
  - Single winners sit at the noise floor (only `crop_ink` and the lineage as a whole are
    established).
  - `rot_topo`'s three-seed gain is a fifth of its screen gain on Page CER.
- **Proposed production adoption (needs the user's go-ahead; nothing was changed in
  production):**
  - In the production line-segmentation strategy's runtime config: `ink_completion_px` 10,
    `baseline_single_pass` true, `ring_close_min_turns` 0.875, `ring_check_closed` true. The
    GUI's training and recognition crops share this strategy, and lines with a reading
    annotation are untouched.
  - `RUNTIME_CRAFT_RECIPE` → the rotation recipe (`expc_craft_rot`, renamed for production).
  - The single-pass repair could instead be fixed at its source, the export's
    `trace_component_with_backtracking`.
  - Before adoption: the held-out check (open decision 2) and the 24-page re-check, both
    needing the go-ahead.
  - **Adopted on 2026-11-18 (user go-ahead), without those two checks.** The crop keys are
    the app's strategy `local_polygons_stable_unwrap_v2`, with the repairs carried per line to
    every crop; the rotation recipe is `craft_recipe_3`, plus a box-aware move rule that
    awaits box-annotated data (`PRODUCTION.md`). This harness stays on v1 and
    `craft_recipe_2` (`runners.HARNESS_TEXT_LINE_STRATEGY`, `CRAFT_RECIPE`): revision 2 and
    every result above reproduce, and a candidate on top of `rot_topo` passes its keys as
    before.
- **Next steps the search did not reach:**
  - confirm `rot_topoclip`;
  - a clip with tighter ownership (it costs moderate);
  - trim-only strip framing (moderate improved where strips were trimmed);
  - harness fixes: the perfect-GNN ring cut, and characterising the G noise.
- **Budget and housekeeping:**
  - GPU 2 from 2026-11-16 15:05 to 2026-11-18 about 10:50; GPU 1 from 2026-11-16 15:48 until
    the user's request on 2026-11-17 10:10.
  - About 650 fold jobs plus 16 smokes; no OOM after the first-hour incident.
  - Fine-tuned models of every non-winner deleted, plus the per-fold layouts of round 1-2
    rejects. 786 GB free.
  - All new code is opt-in research paths with byte-identical defaults (1660 / 1660 files;
    every test suite passes).

### Prompting a session

To start or continue the search, paste:

```text
Run the autonomous Experiment C recipe search: follow "Autonomous recipe search" in
experiments/downstream_ocr/EXPERIMENT_C.md. Start from the decision log and run rounds
until a stop rule fires.
Budget: <N> rounds or <H> GPU-hours, whichever comes first.
Parts in scope: <all | CRAFT, GNN, OCR, cropping>. Ideas to include: <optional>.
Do not ask me to choose winners; apply the runbook's rules. Ask me only before a production
change or a deviation from the runbook. Finish with the final report.
```

The session works out its own candidates within the scope given. If it stops early, the same
prompt resumes it from the decision log.

## Current baseline: results of revision 2

*Revision 2 (2026-11-15; 75/75 folds, 3 seeds × 5 folds × 5 manuscripts).*

These supersede the revision-1 results in the [Record](#record). Tables: `app/tests/logs/expC_r2/_aggregate/`
(`cells.csv`, `contrasts.csv`, `report.md`). Figures in the same folder: `expC_curves`,
`expC_contrasts`, `expC_2x2_contrasts`, `expC_all_cells_{page_cer,textedit}`. Depth 3 is
primary. "Established" means the page interval excludes 0 **and** all 3 seeds agree in sign.

**Pooled cells at depth 3 (310 test slots per seed), Page CER / TextEdit:**

| Cell | Revision 2 | Revision 1 |
| --- | --- | --- |
| untuned, depth 0 (greedy) | 0.2038 / 0.1949 | 0.2038 / 0.1951 |
| untuned, depth 3 (LM of the 3 pages) | 0.1942 / 0.1886 | not run |
| O | 0.1352 / 0.1368 | 0.1352 / 0.1369 |
| CO | 0.1339 / 0.1342 | 0.1329 / 0.1333 |
| GO | 0.1265 / 0.1264 | 0.1259 / 0.1264 |
| CGO (C's training) | 0.1250 / 0.1250 | 0.1247 / 0.1245 |
| CGO_indep (A's training) | 0.1254 / 0.1250 | not run |
| perfect GNN, CO | 0.1070 / 0.1009 | 0.1065 / 0.1005 |
| human layout, O | 0.1010 / 0.0949 | 0.1012 / 0.0951 |
| human layout, CO | 0.1016 / 0.0957 | 0.1012 / 0.0950 |

**Established, pooled, depth 3:**
- **GNN fine-tuning:**
  - GO − O: −0.0088 Page CER / −0.0104 TextEdit.
  - CGO − CO: −0.0089 / −0.0092.
- **Remaining GNN gap** (CGO − perfect GNN CO): +0.0179 / +0.0241. This is the largest gap
  left.
- **Remaining node gap** (perfect GNN CO − human CO): +0.0055 / +0.0053.

**Not established, pooled, depth 3:**
- **CRAFT fine-tuning, in every form:**
  - CGO − GO: −0.0015 / −0.0014 (seeds disagree).
  - CO − O: −0.0014 / −0.0026. Revision 1's TextEdit "established" no longer holds: the
    interval is now [−0.0064, +0.0002].
  - CG − G: −0.0008 / −0.0010.
  - C − untuned at depth 3: −0.0003 / −0.0014.
- **Depth 1 (secondary) does establish CRAFT fine-tuning:**
  - CGO − GO: −0.0025 Page CER.
  - CG − G: −0.0019 / −0.0027.
  - CGO_indep − GO: −0.0013 / −0.0029.
- **Circular:** CRAFT effects are large but noisy (CGO − GO −0.0097 / −0.0138, CO − O
  −0.0124 / −0.0219). Only CG − G TextEdit (−0.0160) is established there.

**Coupling 2×2, primary contrast (both couplings, CGO − CGO_indep, depth 3):**
- **A tie.** Pooled −0.0004 [−0.0017, +0.0010] Page CER and +0.0000 TextEdit.
- Not established on any manuscript. Circular, where an effect was most expected, is
  +0.0034 / +0.0013: the couplings are slightly worse there, but not established.
- **Re-cut alone** (pooled): −0.0000 / −0.0000. **Sync alone:** −0.0004 / −0.0002. **Their
  interaction:** −0.0000 / +0.0003. None is established.
- **CRAFT fine-tuning under A's training vs C's:**
  - CGO_indep − GO: −0.0011 / −0.0014.
  - CGO − GO: −0.0015 / −0.0014.
  - The couplings change nothing measurable about what CRAFT fine-tuning delivers.
  - **Circular, by depth** (CGO − GO with C's training vs CGO_indep − GO with A's, Page CER /
    TextEdit; * = established):

    | Depth | C's training | A's training | C − A |
    | --- | --- | --- | --- |
    | 1 | −0.0222* / −0.0241 | −0.0189* / −0.0282* | −0.0034 / +0.0041 |
    | 2 | −0.0064 / −0.0203* | −0.0047 / −0.0160* | −0.0018 / −0.0043 |
    | 3 | −0.0097 / −0.0138 | −0.0131 / −0.0151 | +0.0034 / +0.0013 |

    CRAFT fine-tuning helps on circular under either training (GO is 0.418 / 0.352 there at
    depth 3). The difference between the two changes sign with depth, and its seed range is
    about ±0.01. At depth 3 the per-fold C − A Page CER runs from −0.073 to +0.058, and 8 of
    15 seed-folds favour C. Fold 2 favours C on all three seeds; fold 4 favours A on two of
    them by +0.055 and +0.058. At depth 1, a single seed-fold (seed 2222, fold 2, C − A
    −0.20) produces the −0.0034 mean. With test crops cut on the base heatmap
    (CGO_indep_basecut − GO, not a pre-registered contrast), A's training reaches −0.0164 /
    −0.0172 at depth 3.
- **Per manuscript, a few cells are "established":**
  - dense, re-cut with sync on: −0.0012 / −0.0021;
  - moderate, sync with re-cut off: −0.0021 Page CER;
  - circular, re-cut × sync interaction: +0.0029 TextEdit.
  - Their signs disagree across manuscripts. Of the 190 per-manuscript depth-3 tests (the
    gap rows excluded), 11 pass, several of them dense GNN effects. Read the coupling cells
    as chance.

**Re-cut mechanism:**
- **Test crops cut on CRAFT_k's heatmap are worse than crops cut on the base heatmap, on
  circular.** CGO_indep − CGO_indep_basecut is +0.0032 Page CER and CGO_recut −
  CGO_recut_basecut is +0.0031; both are established. On TextEdit the same contrasts are
  +0.0021 and +0.0016, not established. Pooled, both are +0.0002 / +0.0002, not established.
  - The likely mechanism: with `map_mode: orig`, the fine-tuned map removes the basins of
    the peaks it deletes, so the crop masks lose that ink.
  - This matches the revision-1 human-arm observation, which was written down as an
    expectation before this run. In this run, human CO is worse than human O by +0.0006.
- **Better training crops vs matching test crops:** re-cut with base-heatmap test crops is
  −0.0000 / +0.0000. The matching interaction is −0.0000 / −0.0000 pooled and below 1e-4 on
  most manuscripts (circular −0.0001 / −0.0005). No evidence for either.

**Natural null, again.** On dvadasha, CRAFT never trains on 4 of 5 folds, yet the CRAFT ×
GNN interaction passes the rule at −0.0001 Page CER. The rule passes effects of 1e-4 on
null data (decision 3).

**Expectations written before the run, checked:**

| Expectation | Outcome |
| --- | --- |
| Primary ties on dvadasha, moderate and mahavakyartha | yes |
| Circular the only place a coupling effect could resolve | no coupling effect resolved anywhere |
| Pooled primary probably not established | not established (a tie) |
| CRAFT_k-cut test crops no better than base-cut on circular | yes, worse by 0.003 Page CER (established) |
| Any re-cut gain comes from matching | there is no re-cut gain to explain |

**Diagnostics (not gold):**
- **The LM decoder on its own** (untuned depth 3 − depth 0) is −0.0096 / −0.0063. Revision
  1's "C alone" contrast compared against the greedy depth-0 cell, so it mixed this in.
- **The OCR orientation check on predicted circular layouts** reads 25% of the lines it
  checks rotated 180°: 5,074 of 19,940 line checks, summed over cells and depths. On human
  layouts it is 2% (60 of 2,457).
  - Predicted circular lines therefore often run backwards, and the check flips them.
  - Whether each flip is right was not checked line by line.

**What this answers:**
1. **Should the GUI re-derive history pages from the current CRAFT?** Not on this evidence.
   - At 3 pages, C's training ties with A's, and the GUI's frozen detections lie between
     the two.
   - So keep the GUI as it is. The harness can keep re-deriving or copy the GUI: at this
     depth that changes pooled results by at most 4e-4.
   - Caveat: CRAFT drifts further as more pages are corrected. Re-check at 24 pages before
     relying on this for long manuscripts.
2. **Does CRAFT fine-tuning compound into better layouts and crops?**
   - Layouts: possibly. It is established at depth 1, and favourable but not established at
     depth 3.
   - Crops: no. The fine-tuned heatmap crops worse on circular. The cheapest candidate is to
     detect with CRAFT_k but crop on the base map, or on a union map that never loses ink.
     That is a production change, so it is decision 6.
3. **Where the headroom is:** GNN first (+0.018 Page CER to a perfect GNN), then nodes
   (+0.0055). GNN fine-tuning already takes about 0.009.

## Caveats, open decisions and verifier readiness

*Written 2026-11-15; updated 2026-11-16 for the recipe iterations.*

**Open decisions (yours):**
1. **Protocol.** C re-derives every history page from the current CRAFT; the GUI keeps each
   page's frozen detection. If the 2×2 shows that the couplings matter, either make the GUI
   re-derive (one CRAFT pass per history page per CRAFT step) or give the harness a
   timeline-replay mode that copies the GUI. If they do not matter, the difference is moot.
   - **Revision 2 answer: they tie at 3 pages** (pooled CGO − CGO_indep −0.0004 / +0.0000).
     Recommendation: leave the GUI frozen. Keep the harness as it is for now, and re-check
     the 2×2 at 24 pages before relying on the tie for long manuscripts.
   - *2026-11-16:* every recipe iteration now reports C − A
     ([Compounding](#compounding)), so a recipe that breaks the tie shows up.
2. **Held-out confirmation set.** Recipes were screened on these same five manuscripts' folds,
   and a search loop will overfit to its verifier. Candidates: the Newar manuscripts once
   reviewed, or reserved pages.
3. **Acceptance rule for the harness.**
   - The natural null shows that the interval-plus-all-seeds rule passes differences of a few
     1e-4.
   - Same-seed reruns move single circular folds by up to 0.05 Page CER.
   - Needed: a minimum effect size, and the tests counted per decision.
   - Revision 2 adds two data points:
     - the dvadasha CRAFT × GNN interaction passes the rule at −0.0001 on null data;
     - 11 of 190 per-manuscript depth-3 tests pass.
   - The heatmap-rounding noise floor of the crops (about 5e-4 per fold) belongs in the
     minimum effect for CRAFT and cropping candidates.
   - **Decided 2026-11-16, then revised the same day:** the search runs autonomously.
     - A winner is anything whose CGO is lower than the incumbent's on both metrics (pooled,
       depth 3, three seeds), with no minimum effect.
     - Winners are combined in the next round.
     - Compounding (C − A < 0, all seeds agreeing) is watched on circular and dense.
     - See "Rules" in the [autonomous recipe search](#autonomous-recipe-search). It replaces
       the first version (established, ≥ 0.002 on each metric, manuscript guard; C − A a
       diagnostic only).
4. **Deterministic OCR.** Harness-only patches (CTC loss on the CPU, the pooling as a mean)
   would make OCR repeat bit for bit, at float-rounding differences from production.
5. **Circular unwrapping.**
   - The default top cut and the OCR orientation check exist.
   - Most predicted circles do not close (2 of 5 on circular fold 1), so the GNN must close
     them before unwrapping work can show end to end.
   - The orientation choice could be saved in the GUI too.
6. **Crop recall.**
   - Test the headroom with more generous crops of the human baselines (retrain and score).
   - Test cropping on a heatmap that never loses ink (base or union map) while detecting with
     CRAFT_k. The basecut cells test the base-map variant.
   - **Revision 2:** cropping on CRAFT_k's heatmap is worse than cropping on the base map on
     circular (+0.0032 Page CER, established); pooled it is +0.0002, not established.
     - Detecting with CRAFT_k and cropping on the base map is the GUI change the evidence
       supports. It is small, and needs your go-ahead.
     - A union map, and more generous crops, are still untested.
7. **GUI races.** Should production make training steps strictly sequential (the next save
   waits for the previous step), which is what the harness models?

**Verifier readiness:**

| Item | State |
| --- | --- |
| Couplings (re-cut, sync) | in place; the revision-2 2×2 shows they tie with A's training at 3 pages (decision 1) |
| GUI-faithful CRAFT gate, LM decoder for the base OCR, untuned cell per depth | in place and run (revision 2) |
| Fresh CRAFT_0 per fold; 3 seeds; all-seeds rule; natural-null calibration | in place |
| Common-sense checks per fold; analysis fixed before results | in place |
| Faithfulness to the GUI | audited; two fixes in revision 2; rest documented in the [Record](#record) (revision 2) |
| Code isolation and provenance | in place from revision 2 (snapshot, hashes) |
| Run-to-run noise | CRAFT and GNN removed; OCR open (decision 4); crops are sensitive to heatmap rounding (about 5e-4 Page CER per fold, see the depth-0 note in the revision-2 run record) |
| Recipe switches; candidate-vs-incumbent comparison | built and unit-tested 2026-11-16 ([Tools](#tools-built-2026-11-16)) |
| Autonomous search: rules, rounds, compounding table, decision log | written ([Autonomous recipe search](#autonomous-recipe-search)) |
| Winner, screen and compounding rules | decided 2026-11-16 ("Rules" in the search) |
| Held-out confirmation, fixtures | open (decision 2; fixtures: keep upstream detections, layouts and crops when iterating a downstream part) |
| Circular cuts and crop recall | open (decisions 5-6) |
| 24-page re-check | not built |

## Specification

Written 2026-11-14, before any Experiment C result, and not edited after results were read
except for the italic notes (revision 2, resolved). Deviations are in the [Record](#record).

### Why

In Experiment A the three models were fine-tuned independently. At depth k, OCR_k was
trained on crops cut from the *upload-time base CRAFT* heatmap and GNN_k on graphs whose
nodes came from the *base* CRAFT, while the test pages were read through CRAFT_k → GNN_k.
So the downstream models trained on one input distribution and were tested on another
(investigation of 2026-11-14; anchored `craft_recipe_2` keeps the drift small except on
`circular_layout`, where 6-8% of the test pages' heatmap foreground and about 8% of their
nodes change). Experiment C re-derives each downstream model's training inputs from the
current upstream model, in dependency order CRAFT → GNN → OCR, the way the GUI is meant to.

### User decisions (2026-11-14)

- New methodology; results are **not comparable** with Experiment A or any earlier bundle
  (also because the ground truth changed, below). The paper is not the concern yet.
- Folds: Experiment A's (`experiments/ocr_recipe_iterations/folds/<manuscript>.json`; five
  manuscripts, 3 training pages, 5 folds, depths 1-3). Checked to equal
  `splits.make_three_folds(seed=42)` at every job start.
- Recipes: CRAFT `craft_recipe_2` (anchored detection), GNN canonical
  (`configs/gnn_finetuning_no_deleted_nodes.yaml`), OCR `improved_recipe_6`.
- **OCR re-cut** whenever CRAFT and OCR are both fine-tuned; **GNN sync** whenever CRAFT and
  GNN are both fine-tuned. Neither is a separate toggle (the 2×2 was declined). *(Resolved:
  the 2×2 was run after all, user decision 2026-11-15; see the Record.)*
- All three models chain incrementally (step k continues step k-1), with every history
  page's inputs re-derived from CRAFT_k at step k.
- Full factorial over {CRAFT, GNN, OCR} fine-tuning, plus a perfect-GNN arm and a
  human-layout arm (below). Strays stay one-node lines in the perfect-GNN arm; it gets the
  human circle cuts.
- 3 seeds everywhere (1111, 2222, 3333); fine-tuned checkpoints cleaned up after each fold
  is scored (seed 1111, fold 1, depth-3 checkpoints kept for spot checks).
- No VLM. No GNN→OCR self-training. Metrics unchanged. Spaces in the ground truth kept
  byte for byte.

### Ground truth

Converted 2026-11-14 before this experiment (`PRODUCTION.md`, "Double danda"): every `।।`
became `॥` (left-paired: `।।।` → `॥।`, `।।।।` → `॥॥`), zero-width joiners removed. 2,161 of
5,573 lines changed across 10 manuscripts, each exactly by those two rules, geometry
unchanged (verified against the backup `/mnt/ssd/kartik/gt_backups/20261114_pre_double_danda/`).
The OCR learns `॥` as `।।` (`app/recognition/text_alphabet.py`) and writes `॥` back.

### Design

#### Per fold, per seed, in dependency order

0. **CRAFT_0**: one fresh base-CRAFT detection of every test and training page on the
   job's device. Every CRAFT-off input comes from it (test-page nodes and heatmaps, the
   base OCR crops), and every CRAFT_k fusion reuses its base map. So CRAFT-on and
   CRAFT-off inputs differ **only by the fine-tuned editor**. Reason: a fresh detection
   does not reproduce the stored upload-time artifacts bit for bit (CPU check 2026-11-14:
   heatmaps up to 4-5 grey levels apart on up to 12% of pixels, about 1 px peak moves on
   most pages); mixing the two would put recomputation noise into every CRAFT contrast.
   Each fold records the stored-vs-fresh difference (`checks.json`). On the GPU (pilot,
   fold 1) the fresh detection reproduces the stored one exactly on `dvadasha` and
   `mahavakyartha`, but not on `moderate_layout` (5957/5986 stored nodes re-detected, 2.9% of
   heatmap pixels differ), `dense_layout` (4770/4778, 3.1%) or `circular_layout` (2234/2243,
   0.6%): those stored artifacts were made by a different run of the upload pipeline. So
   CRAFT_0 is needed, not just cautious.
1. **CRAFT_k** (k = 1..3) continues CRAFT_{k-1} (init and distillation anchor) on training
   pages 1..k (*revision 2: only if page k has a node edit, on the edited pages newest first,
   as the GUI does; otherwise CRAFT_k = CRAFT_{k-1}*), with edit targets built from each page's base map (what the annotator
   corrected), as the GUI's CRAFT job does. It then detects, anchored, every test page and
   training pages 1..k.
2. **GNN**, two incremental ladders from the pretrained `v2.pt`, the canonical recipe:
   - *unsynced*: the human-corrected graphs (Experiment A's input);
   - *synced*: at step k, the human line labels transferred onto CRAFT_k's detections of
     pages 1..k (`craft_ladder.build_synced_gnn_root`: matched peaks take their corrected
     node's line, unmatched peaks on a line join it, strays are dropped, human-added nodes
     the detector missed are kept), then augmented and trained exactly as the canonical
     ladder (same seeds, 50 augmentations, 20% history replay; plan identity unit-tested).
3. **OCR**, two incremental ladders from `vadakautuhala.pth`, `improved_recipe_6`:
   - *base crops*: human baselines cut on CRAFT_0's heatmap;
   - *re-cut*: at step k, pages 1..k cut on CRAFT_k's heatmap (same baselines, same text;
     only crop boundaries may change, asserted). With `craft_recipe_2` (`map_mode: orig`)
     CRAFT_k's heatmap *is* the base heatmap outside the basins of the peaks it deletes or
     adds, so a crop can change only on a line with a node edit near it (as in the GUI).
   Step arguments are the harness's own (unit-tested), plus the seed.

#### Cells (all evaluated on the fold's test pages, at depths 1-3; "none" at depth 0)

Cells are combinations of the trained models above, so they share models and are paired.

| Arm | Test-page layout | Cells |
| --- | --- | --- |
| `pred` | CRAFT nodes and heatmap → GNN → crops | none, C, G, O, CG, CO, GO, CGO |
| `pgnn` | CRAFT nodes grouped by a **perfect GNN** | none, C, O, CO |
| `human` | human-corrected baselines | none, C, O, CO |

| Cell | Detection | GNN | OCR |
| --- | --- | --- | --- |
| none | CRAFT_0 | pretrained | base |
| C | CRAFT_k | pretrained | base |
| G | CRAFT_0 | unsynced GNN_k | base |
| O | CRAFT_0 | pretrained | base-crop OCR_k |
| CG | CRAFT_k | synced GNN_k | base |
| CO | CRAFT_k | pretrained | re-cut OCR_k |
| GO | CRAFT_0 | unsynced GNN_k | base-crop OCR_k |
| CGO | CRAFT_k | synced GNN_k | re-cut OCR_k |

In `pgnn` and `human` the GNN is replaced, so only CRAFT and OCR vary. A fine-tuned OCR
decodes with `char_lm_beam` on the corrected text so far; the base OCR decodes greedily
(as in Experiment A). *Revision 2: the base OCR also decodes with `char_lm_beam` at depth ≥ 1,
as the GUI does.*

**Perfect GNN.** Each detected node takes its ground-truth line (one-to-one match within
half the line's character spacing to a corrected node, else the line it lies on within 0.6
spacing, else stray); edges are the GNN's own training target, the MST of each line's
nodes. Strays have no edges, so they become one-node lines. Human-added nodes the detector
missed are absent. The human circle cuts are re-attached to their lines' new nodes. It then
goes through the same PAGE-XML, polygon and crop code as a predicted layout.

**Human arm with CRAFT.** The human baselines are cut on CRAFT_k's heatmap (as the GUI would
cut a corrected page detected by CRAFT_k).

### Metrics and analysis (fixed now)

- Decision metrics: **TextEdit** (`textedit_all_page_avg`) and **Page CER**
  (`micro_page_cer`), the harness's own code. Devanagari-relaxed TextEdit and the layout
  metrics are diagnostics only.
- Point estimate per (manuscript, arm, cell, depth): the mean over the 3 seeds of the
  per-seed metric over the 5 folds' test-page slots. Pooled rows: over the five
  manuscripts' test-page slots.
- Intervals: page-clustered paired bootstrap of seed-averaged per-page values
  (`ocr_recipe_iterations/significance.py`'s `paired()`), 95%. They cover page sampling;
  the seed spread (min-max over seeds) is reported beside them for training noise.
- **Run-level noise (added after the pilot, 2026-11-14, before any full-run result).** GPU
  training is not bit-reproducible: OCR ladders trained on byte-identical crops and labels
  agree for ~335 of 360 iterations and then drift (loss differences of ~1e-4; CUDA CTC
  backward and similar kernels are nondeterministic although `cudnn.deterministic` is on);
  GNN weights trained on identical inputs differ by ~2e-6. The OCR ladder amplifies this:
  on `dvadasha` fold 1, where CRAFT_k made no edit and the re-cut changed no crop, `CO − O`
  was still −0.0036 Page CER at depth 3. The page bootstrap cannot see noise that moves every
  page of one run together, so each contrast also reports its value in each seed's own runs
  (min, max, and how many seeds are negative). A contrast is read as established only when
  its page interval excludes 0 **and** all three seeds agree in sign.
- Contrasts reported (per depth, per manuscript and pooled):
  1. CRAFT fine-tuning in the harmonised protocol: `pred:CGO − pred:GO`, `pred:CO − pred:O`,
     `pred:CG − pred:G`, `pred:C − pred:none`.
  2. GNN fine-tuning: `pred:GO − pred:O`, `pred:CGO − pred:CO`.
  3. Layout decomposition: `pred:<cell> − pgnn:<cell>` (what a perfect GNN would add) and
     `pgnn:<cell> − human:<cell>` (what perfect nodes would add on top), for cells with OCR
     on and off.
  4. Interaction: `(CGO − GO) − (CO − O)`.
- Figure: Figure-1-style curves (depth 0-3, Page CER and TextEdit), per manuscript and
  pooled, one panel set per arm; Experiment A's curves are not drawn (not comparable).
  As rendered (`scripts/expc_figures.py`, 2026-11-15): `expC_curves` shows the four
  predicted-layout cells with OCR fine-tuning plus the perfect-GNN and human-layout CO
  references; `expC_all_cells_{page_cer,textedit}` is the one-panel-set-per-arm version
  with every cell; `expC_contrasts` draws the depth-3 contrasts with page interval, seed
  range and the established/not-established mark.

### Common-sense checks (each fold writes `checks.json`; the pilot is read by hand first)

1. Fold integrity: no training page among the test pages; folds equal Experiment A's.
2. Fusion identity: CRAFT_0 written through the fusion code equals the base detection.
3. CRAFT drift: deleted/added nodes per test page — near zero on `dvadasha` and
   `mahavakyartha`, largest on `circular_layout`. Large drift on the easy manuscripts = bug.
4. Re-cut: lines whose training crop changed between base and re-cut, per step — expected
   about 0 on `dvadasha`, more on `circular_layout`; no line may appear or disappear.
5. Sync: matched / joined / dropped / added-kept nodes per training page; synced node counts
   close to the corrected ones.
6. Perfect GNN: strays, transferred cuts (no line-id mismatch), corrected nodes missed;
   expected Page CER ordering at depth 0: `human:none` ≤ `pgnn:none` ≤ `pred:none` (not
   guaranteed; a violation is investigated, not forced).
7. Predictions: every test page predicted; predictions contain `॥` where the ground truth
   does and no unpaired `।।`; the `none` cells agree across seeds (no training involved;
   only GPU nondeterminism may differ).
8. The re-cut training text equals the base-crop training text (asserted).
9. Seed sanity: seed 1111 cells match no earlier number (ground truth changed), but the
   `pred:none` level should be close to Experiment A's untuned level per manuscript.

### Caveats (to be kept with every result)

- **Coupling effects are not separately identified.** Without the declined 2×2, `CGO − GO`
  is the effect of CRAFT fine-tuning *with* re-cut and sync; it cannot say how much the
  coupling itself contributes. Experiment A's unsynced CRAFT numbers are not comparable.
  *(Resolved 2026-11-15: the coupling 2×2 measures them; see the Current baseline.)*
- **The ground truth was corrected against the base CRAFT.** In the GUI the user corrects
  CRAFT_{k-1}'s detection; here that correction is simulated by label transfer (sync),
  whose matching tolerances (0.5 and 0.6 character spacings) were inherited, not tuned.
- **Re-derived training inputs are optimistic.** CRAFT_k detects pages it was trained on,
  so the synced graphs and re-cut crops of training pages are cleaner than the test pages'
  inputs. (Corrected 2026-11-15: the GUI does *not* re-derive. Each page keeps the
  detection it was corrected on, frozen at its first Layout save, so its inputs are never
  re-detected by a model trained on it. The GUI sits between Experiment A and Experiment C;
  see the coupling 2×2.)
- **The perfect GNN is an upper bound** on this GNN: a real GNN can only keep candidate
  edges, and the perfect one outputs its target directly. It cannot delete nodes.
- **Recipes were chosen on these folds.** OCR recipes 1-6 and the CRAFT recipes were
  screened on these five manuscripts' folds (with the old ground truth), so absolute levels
  are optimistic for these manuscripts; contrasts between cells share that bias.
- **Few pages.** 3 training pages; 5 overlapping folds (training sets overlap, test pages
  recur); 9 and 7 pages for circular and dense. Seeds cover training noise, the bootstrap
  covers page sampling, neither covers manuscript choice.
- **Incremental CRAFT** differs from the pooled CRAFT `craft_recipe_2` was screened with
  (the CRAFT work found them equivalent for `craft_recipe_1`).
- **Circle cuts** (corrected 2026-11-15, checked by an independent code read). The predicted
  path gets no *human* cuts (25 of circular's 255 lines have one), but it is not uncut. Two
  production defaults apply there:
  - **Top cut.** A predicted baseline whose ends lie within 12 px is treated as a closed
    loop, cut at its topmost vertex and ordered clockwise (`geometry.py`
    `_cut_closed_path_at_top`; always on, no flag).
  - **OCR orientation check.** At OCR time every unannotated curved or closed line is read
    as-is and rotated 180°, and the reading with more Devanagari evidence is kept
    (`auto_orientation.py`, through `generate_prediction_pagexmls`; a character-count
    heuristic, not model confidence). It fixes the direction, not where the loop is cut.
  - In practice (circular fold 1, seed 1111, depth 3, `pred_craft3_gnns3`) only 2 of the 5
    human-annotated closed circles closed in the predicted layout. Both were cut at the
    top: one exactly at the human cut, one about 95 px from it. The other 3 came out as open
    arcs (gaps of 40-232 px) or merged with neighbouring lines, so their start and direction
    follow their end points. So the predicted path's circular losses are mostly layout
    (circles that do not close), not missing cut logic.
  - The human and perfect-GNN arms use the human cuts. Which orientation the OCR check chose
    is not saved in the outputs.
- **Spaces.** The ground truth keeps its spaces; both decoders collapse runs of spaces and
  the metrics collapse whitespace too, so multiple spaces carry no weight in the scores.
- GNN checkpoints are selected on the training pages (no held-out pages), as in Experiment A.
- **Training is not bit-reproducible on the GPU** (see Metrics and analysis). Three seeds
  bound the run-level noise only crudely; a contrast smaller than the seed spread is not
  distinguishable from it, whatever its page interval.
- **Perfect GNN keeps strays.** Detected nodes the annotator deleted become one-node lines
  (user decision), and the OCR reads them as extra text: on `mahavakyartha` fold 1 (45
  strays on CRAFT_0) `pgnn:none` is 0.0024 Page CER worse than `human:none` and 0.0022
  worse than `pred:none`. So `pred − pgnn` contrasts include the GNN's handling of strays.

## Record

History, newest first, kept as written. Not needed to run an iteration.

### Revision 2 (2026-11-15): faithfulness audit, fixes and the combined rerun

**Why.** Experiment C is to become the verifier of an LLM + verifier harness, so it must
measure what the JIT GUI would do. An independent read-only audit compared, model by model,
what Experiment C does at step k with what the GUI does after pages 1..k are corrected in
order, all three active-learning toggles on.

**Found equal in code:**
- every recipe hyperparameter of the three models (the GNN YAMLs differ only in comments);
- seeds at 1111;
- checkpoint selection and serving;
- OCR history replay and decoder text;
- anchored-detection settings;
- test-time inference: CRAFT_k, GNN_k, segmentation strategy, crop config, OCR checkpoint,
  orientation check.

**Fixed (verified in the GUI code; the first one also measured):**
1. **CRAFT training gate.**
   - GUI: a CRAFT job is queued only after a save with at least one node edit, and it
     replays only edited pages, newest first (`craft_active_learning_runtime`,
     `manuscript_craft_registry.training_revisions`).
   - Revision 1 trained CRAFT_k at every step on pages 1..k, zero-edit pages included, oldest
     first.
   - Effect, mahavakyartha fold 2 (no edit, edit, no edit): revision 1's CRAFT_3 deleted 12
     nodes per test page; the GUI's CRAFT_3 (= CRAFT_2) deletes 7.
   - Affected: dvadasha (10 of 11 stored pages have no edit) and mahavakyartha (4 of 9).
     Circular, dense and moderate (every page edited) change only through the replay order.
   - Now `craft_training_plan`, unit-tested.
2. **Base-OCR decoder.**
   - GUI: decodes with the character LM of the corrected text as soon as any page is
     committed, fine-tuned OCR or not (`ocr_active_learning_runtime.recognition_decoder`).
   - Revision 1 decoded the base OCR greedily at depths 1-3 (cells C, G, CG in every arm).
   - Now the LM decoder at depth ≥ 1; greedy only at depth 0. Every cell with OCR
     fine-tuning is unchanged.
3. **Hygiene.**
   - Deterministic mode.
   - Jobs run from a frozen code snapshot that the queue makes (`expc_snapshot.py`).
   - Manifests hash every module a fold imported, the snapshot tree, the fold file and each
     manuscript input part (`input_sha256`). `expc_checks.py` flags a run whose folds differ
     in code or inputs.
   - The OCR orientation choices are recorded per cell.
   - One design per output root (`_design.json`).
   - The combined `full` design.

**Measured and left as is (negligible):**
- **Orientation of OCR training crops.**
  - The GUI trains an unannotated curved line in the orientation its Read Mode OCR chose; the
    harness trains the crop as cut.
  - With the base OCR the check rotates 0 of 22 eligible circular training lines, 0 of 7 dense
    and 1 of 2 mahavakyartha (a 3-character fragment whose as-cut reading was empty)
    (`app/tests/logs/expC_orientation_probe/`).
  - A later OCR_k might choose differently; not simulated.
- **Minimum crop half-width.** Harness training crops and the human arm use the strategy's
  12 px; the GUI's training crops and every predicted test crop use 8 px. It binds on 1 of 80
  circular fold-1 training crops and none elsewhere.

**Documented, not modelled:**
- **GUI timing and races.**
  - GNN and OCR jobs take their parent checkpoint and history when queued. A save made before
    the previous step finishes branches from an older checkpoint.
  - CRAFT jobs yield to interactive reads, and superseded queued jobs are cancelled. So a
    page is often corrected against CRAFT_{j−2} or older.
  - The harness models an annotator who waits for every step.
- **History order.** The GUI uses natural page-id order, the harness fold order. This changes
  which random replay subset is drawn; it is not systematic.
- **CRAFT edit targets** mix the stored raw nodes with the fresh CRAFT_0 map. The GUI takes
  both from the frozen detection. They differ only where stored ≠ fresh (moderate, dense,
  circular: 0.6-3% of heatmap pixels).
- **Rebase and backfill** (GUI pooled retraining) are not modelled.
- **Ground-truth baselines** were not checked against what `create_page_xml` would write today
  from the corrected graphs.

**Determinism probe** (`app/tests/logs/expC_determinism/`): circular fold 1, page 1, seed
1111, trained in two separate processes per mode.

| Mode | CRAFT | GNN | OCR |
| --- | --- | --- | --- |
| Default | differs | weights up to 6.4e-3 apart | differs |
| Deterministic (warn-only) | bit-identical | weights ≤ 1.5e-6 apart | differs |

- OCR still differs because PyTorch has no deterministic GPU kernel for
  `ctc_loss_backward_gpu` or `adaptive_avg_pool2d_backward_cuda`.
- Deterministic mode costs no time. Revision 2 runs in it (`--no-deterministic` turns it off).

**The rerun.**
- `--design full`: all three arms plus the 2×2 and re-cut mechanism cells, 66 cells per fold
  (with the untuned cell at every depth, below).
- Run from a frozen snapshot; output `app/tests/logs/expC_r2/`; same folds, seeds and recipes.
- Revision 1's results are kept as earlier records and never mixed in:
  - the main run, `expC/`;
  - 15 finished 2×2 folds, `expC_2x2_prefix_run/` (stopped at 12:52 for the fixes; its 7
    unfinished folds were deleted).
- Revision 2's results supersede revision 1's. Contrasts touching cells C, G or CG move
  because of the decoder fix, and dvadasha and mahavakyartha CRAFT contrasts because of the
  gate.

**Untuned cells at every depth (added in revision 2).**
- The decoder fix makes `C@k` decode with the LM while the depth-0 untuned cell decodes
  greedily. So "CRAFT fine-tuning alone" (C − untuned) would mix in the decoder change.
- Revision 2 therefore evaluates an untuned cell at each depth (`none@k`): nothing
  fine-tuned, with the LM of the k corrected pages, as in a GUI with every toggle off.
- `expc_aggregate.py` compares against the same-depth untuned cell whenever a run has one.
  On revision 1's results it reproduces the stored tables byte for byte.
- The full design has 66 cells per fold.

**Run record (revision 2).**

| Step | When | Outcome | Notes |
| --- | --- | --- | --- |
| Audit (independent, read-only), orientation probe, determinism probe | 2026-11-15 12:20-12:50 | see above | |
| Unit tests | 13:10 | 25 pass | CRAFT schedule, full design, root guard, provenance, snapshot plan |
| GPU smoke, circular fold 1 and mahavakyartha fold 2 (2 test pages, tiny budgets) | 12:55-13:10 | pass | 57, then 66 cells; mahavakyartha CRAFT schedule: step 1 none, step 2 page 2 only, step 3 none (= CRAFT_2); LM decoder for every base-OCR cell at depth ≥ 1, greedy at depth 0; determinism and provenance recorded; basecut baselines identical |
| Aggregate regression | 13:10 | pass | revision 1's main run re-aggregated byte for byte |
| Launch, 75 jobs, `--design full`, snapshot tree `0c8e8d6491e44843` (HEAD `0c8023d`, 20 uncommitted paths) | 13:12 | waiting for a GPU | at launch all three GPUs held other users' processes (GPU 1 had been taken 5 min earlier, after the 2×2 stopped); the queue starts once a GPU has been free for 10 min |
| First job | 14:53 | started on GPU 1 | the other user's process left GPU 1 between 14:42 and 14:52; the queue waited its 10-min window (no waiver applied); GPUs 0 and 2 still held other users' processes |
| First fold done, moderate fold 1 seed 1111 | 15:40 (39 min) | checks clean but one flag, explained below | 66 cells, no pages missing; CRAFT trained at all three steps (7, 3 and 6 node edits on the new page), and CRAFT_2's test-page detections average the same as CRAFT_1's; re-cut changed 0, 0 and 3 training crops at steps 1-3; basecut baselines identical; orientation check rotated 1 line in 8 cells; one code tree across folds; fine-tuned cells vs revision 1 (same seed) median \|Δ Page CER\| 0.0034, max 0.0113 |
| Fold 1 of all five manuscripts, 3 seeds (15 folds) | 16:50 | all exit 0; checks as expected | 26-87 min per fold (dvadasha longest), 8 at a time on GPU 1; one code tree; flags only (a) the depth-0 shift explained below (0 to 1.7e-3 Page CER, identical across seeds, so deterministic) and (b) the depth-0 arm-ordering flags on dvadasha (human vs pgnn within 1e-4) and mahavakyartha (pgnn above pred), both already present in revision 1 |
| 45 folds (folds 1-3) | 19:43 | all exit 0; checks as expected | no new kinds of flag (depth-0 shift at most 2.5e-3 and identical across seeds; the same 4 depth-0 ordering cases × 3 seeds). Same-seed shift against revision 1, mean over cells and folds: base-OCR cells (C, G, CG) −0.007 to −0.009 Page CER (the LM-decoder fix); fine-tuned-OCR cells −0.0004 to +0.0011 (noise). Largest single shifts (−0.054) are circular fold 2 base-OCR cells |
| Aggregation and figure dry run on the partial results | 19:50 | pass | `--design full --allow-partial` into the scratchpad, not the run root; no reading of the partial numbers. Figure fixes: fewer x ticks (labels overlapped), revision-2 natural-null footnote (CRAFT never trains), dagger also on the two CRAFT-fine-tuning rows of the 2×2 figure; unit tests 25 pass |
| All 75 folds | 22:32 | 75 done, 0 failed | 7 h 39 min from the first job, GPU 1 only (GPUs 0 and 2 held other users' processes throughout); 130 GB on disk after the per-fold cleanup |
| Final checks, aggregate, figures | 22:35-23:00 | complete | `expc_checks.py --compare-root`: 75/75 folds, one code tree, no hard check failed. The only flags are (a) the depth-0 shift, at most 2.5e-3 and identical across seeds, and (b) 9 depth-0 arm-ordering cases, against 10 in revision 1. `expc_aggregate.py --design full` and `expc_figures.py --design full` into `app/tests/logs/expC_r2/_aggregate/`. Untuned cells agree exactly across seeds at every depth. The dvadasha interaction row also gets its † in the contrasts figure |

**CRAFT schedule under the gate (fold 1, seed 1111):**

| Manuscript | Step 1 | Step 2 | Step 3 |
| --- | --- | --- | --- |
| circular | trains (24 node edits) | trains (30) | trains (6) |
| dense | trains (21) | trains (47) | trains (27) |
| moderate | trains (7) | trains (3) | trains (6) |
| mahavakyartha | trains (5) | trains (2) | no edits: CRAFT_3 = CRAFT_2 |
| dvadasha | no edits | no edits | no edits: CRAFT_k = CRAFT_0 |

Each trained step replays the edited pages newest first, as the GUI does.

Over all folds (node edits on training pages 1-3, computed from the ground truth):
- **CRAFT never trains** on dvadasha folds 1-4 or on mahavakyartha fold 3. These five folds
  are exact natural nulls for every CRAFT contrast.
- **CRAFT trains on some steps only:**
  - dvadasha fold 5 trains at step 2 only.
  - mahavakyartha fold 2 trains at step 2 only.
  - mahavakyartha folds 1 and 4 train at steps 1-2, so CRAFT_3 = CRAFT_2.
- **CRAFT trains at every step** on mahavakyartha fold 5 and on every moderate, dense and
  circular fold.

**Dvadasha is an exact natural null now.** No page has a node edit, so CRAFT never
trains. Every C cell then equals its counterpart without C, to the last digit, on the CRAFT
side: C = none, re-cut changes 0 crops, sync reproduces the corrected graphs, and the
basecut cells equal their non-basecut twins. CG − G stays within ±1.1e-4 Page CER, from the
GNN's residual ~1e-6 weight nondeterminism (two GNN ladders on byte-identical graphs). What
remains between CO and O is OCR training noise alone (two ladders trained on identical
crops):

| Seed | CO − O, d1 / d2 / d3 | CGO − GO, d1 / d2 / d3 |
| --- | --- | --- |
| 1111 | 0 / −0.0006 / −0.0002 | 0 / −0.0003 / −0.0007 |
| 2222 | 0 / −0.0015 / −0.0014 | 0 / −0.0015 / −0.0017 |
| 3333 | 0 / −0.0002 / +0.0019 | 0 / −0.0004 / +0.0016 |

At depth 2 all three seeds agree in sign on both contrasts, on identical data. This is the
revision-1 natural-null lesson again, at fold level: same-sign seeds alone do not establish
a few-1e-4 effect. (At depth 1 the two ladders' outputs come out identical.)

**Depth-0 untuned cells differ from revision 1 (first fold; explained).** Nothing is
fine-tuned at depth 0 and the decoder is greedy in both revisions, yet `none@0` moved by
+5e-4 to +7e-4 Page CER in all three arms. The cause is deterministic mode changing CRAFT's
inference numerics (cuDNN picks different convolution kernels), not a code change:
- Fresh CRAFT_0 against the stored upload detection: in revision 1, 3 of the 12 test pages
  matched exactly; in revision 2 none do (about 2% of heatmap pixels differ, by at most
  4/255). Nodes are unchanged on those pages.
- Human-layout test crops (same human baselines, so only the heatmap differs): 109 of 239
  are byte-identical, 125 differ in a median 0.5% of pixels (mask edges), and 5 change size.
- 14 of 226 human-layout lines and 21 of 206 predicted-layout lines read differently.
- Within revision 2 every cell shares the same numerics, so its contrasts are unaffected.
  The GUI's CRAFT runs in default mode (no cuDNN setting), but its own stored detections
  already differ from a fresh default-mode detection on 0-6% of pixels per page, so neither mode
  reproduces "the GUI's" heatmap exactly.
- **What this means for the verifier:** OCR reads are sensitive to heatmap changes at the
  rounding level (about 6-10% of lines change reading). So any CRAFT change, even one that
  moves no node, moves Page CER by about 5e-4 per fold through the crops alone. Treat that
  as a noise floor when screening CRAFT or cropping candidates.

### Coupling 2×2 (user decision 2026-11-15; fixed before its runs)

**Question.** In the main design the two couplings (OCR re-cut, GNN sync) are switched on
whenever CRAFT is fine-tuned, so `CGO − GO` is CRAFT fine-tuning *with* its couplings, and
Experiment C differs from Experiment A in several ways at once (couplings, ground truth,
fresh CRAFT_0 per fold, incremental CRAFT, 3 seeds). The 2×2 switches the couplings off one
at a time with everything else held fixed:

| | GNN on base-CRAFT graphs (unsynced) | GNN on CRAFT_k graphs (synced) |
| --- | --- | --- |
| **OCR on base-heatmap crops** | `CGO_indep` (Experiment A's training) | `CGO_sync` |
| **OCR on CRAFT_k crops (re-cut)** | `CGO_recut` | `CGO` (Experiment C's training) |

All four read CRAFT_k's test detection. Every model already exists in a main-design fold
(base-crop and re-cut OCR_k, unsynced and synced GNN_k); the only new test-page layout is
CRAFT_k → unsynced GNN_k. The GUI today sits between the two diagonal corners: each
corrected page keeps the detection it was corrected on (about CRAFT_{j−1} for page j), and
history pages are never re-derived from a newer CRAFT. So the corners bracket it.

**Re-cut mechanism cells** (user decision 2026-11-15 11:20, before any 2×2 fold
finished). The 2×2 holds the test crops fixed (cut on CRAFT_k's heatmap). So it cannot
tell whether a re-cut effect comes from better training crops or from training crops that
match the test crops. Two more cells keep `CGO_indep`/`CGO_recut`'s test lines (CRAFT_k's
nodes, unsynced GNN_k) and cut their polygons and crops on CRAFT_0's heatmap:
`CGO_indep_basecut` (base-crop OCR) and `CGO_recut_basecut` (re-cut OCR).
- How it works: the GNN reads only the node files and the heatmap only shapes the polygons,
  so the test pages get CRAFT_k's node files with CRAFT_0's heatmap
  (`build_basecut_artifacts`).
- Each fold asserts that the baselines equal the CRAFT_k layout's (`checks.json` "basecut").
- Together with `CGO_indep`/`CGO_recut` this is {training crops: base / CRAFT_k} × {test
  crops: base / CRAFT_k} on the same lines:
  - a re-cut gain on both kinds of test crop means better training crops;
  - a gain only on CRAFT_k-cut test crops (the interaction) means matching.
- It is not Experiment C's `GO` layout, whose lines also differ (base nodes).

**Run.** `experiment_c.py --coupling-2x2` (output `app/tests/logs/expC_2x2/`, never the main
root): the same folds, seeds, recipes and code as the main run, predicted-layout arm only
(the 8 main cells re-run plus the 3 new ones; perfect-GNN and human arms not evaluated).
The checkpoints of the main run were deleted, and GPU training is not bit-reproducible, so
all four corners come from the same new run. Order: circular and dense first (where the
couplings act), then moderate, mahavakyartha, dvadasha; 3 seeds × 5 folds each.

**Contrasts** (`expc_aggregate.py --design coupling_2x2`; same bootstrap, same rule: page
interval excludes 0 and all 3 seeds agree in sign; depth 3 primary, pooled and per
manuscript):

1. Primary: both couplings, `CGO − CGO_indep`.
2. Re-cut at either sync level (`CGO_recut − CGO_indep`, `CGO − CGO_sync`); sync at either
   re-cut level (`CGO_sync − CGO_indep`, `CGO − CGO_recut`); interaction
   `(CGO − CGO_sync) − (CGO_recut − CGO_indep)`.
3. CRAFT fine-tuning under A's training (`CGO_indep − GO`) beside C's (`CGO − GO`).
4. Re-cut mechanism: re-cut on base-heatmap test crops (`CGO_recut_basecut −
   CGO_indep_basecut`); CRAFT_k vs base heatmap for the test crops with either OCR
   (`CGO_indep − CGO_indep_basecut`, `CGO_recut − CGO_recut_basecut`); interaction
   `(CGO_recut − CGO_indep) − (CGO_recut_basecut − CGO_indep_basecut)`.
5. "(rerun)" rows: the main design's predicted-arm contrasts again. Same seeds, so they
   measure run-level noise, not new seeds.

**Controls.**
- Every untuned cell must equal the main run exactly (`expc_checks.py --compare-root
  app/tests/logs/expC`, which also prints how far each fine-tuned cell moved in a same-seed
  rerun).
- dvadasha folds 1-4 are a natural null for the re-cut contrasts. CRAFT_k makes no edit
  there and the re-cut changes no crop, so `CGO_recut` and `CGO_indep` read the same GNN and
  two OCR models trained on identical data.

**Expectations, written before the run.**
- Ties on dvadasha, moderate and mahavakyartha. CRAFT_k changes 0, about 1 and 4-5 nodes
  per test page there, and the re-cut changes 0-2 crops per fold on dvadasha.
- Circular is the only manuscript where a coupling effect can be resolved: 18-37 CRAFT edits
  per test page, 13-33 of 35-99 training crops re-cut. Dense (2-6 edits) is possible but
  unlikely.
- Pooled, given the main run's noise floor (a few 1e-4 per manuscript), the primary
  contrast will probably not be established, whatever its sign.
- Re-cut mechanism: in the main run's human-layout arm, cutting human baselines on CRAFT_k's
  heatmap instead of the base one did not help the base OCR (circular +0.005 Page CER at
  depth 3, all seeds; others within ±0.001; not a pre-registered contrast). So on circular
  the CRAFT_k-cut test crops are expected to be no better than base-cut ones, and any
  re-cut gain is expected to come from matching (the interaction).

**Run record.**

| Step | When | Outcome | Notes |
| --- | --- | --- | --- |
| Unit tests; GPU smoke (circular fold 1, 2 test pages, tiny budgets) | 2026-11-15 10:47 | pass, 6 min | 31 cells; `CGO`/`CGO_sync` and `CGO_recut`/`CGO_indep` share their layouts (same line counts) and read the intended OCR ladders |
| First launch (75 jobs, GPU 1) | 10:54-11:20 | stopped, discarded | stopped by explicit PID after 6 circular jobs had run 2-15 min (none finished) to add the re-cut mechanism cells; the queue logs are kept in `_queue_aborted_1120`, the partial folds deleted |
| Mechanism cells: unit tests (16 pass); GPU smoke 2 | 11:22-11:29 | pass, 7 min | 37 cells; basecut baselines identical to the CRAFT_k layout on every page and depth; basecut heatmap = CRAFT_0's, nodes = CRAFT_k's. With smoke budgets (5 iterations at batch size 1) the re-cut and base-crop OCR checkpoints were bit-identical: the 1-3 changed crops were never drawn. At full budgets (main run, circular fold 1) the two ladders' checkpoints differ |
| Relaunch (75 jobs, GPU 1, up to 8 at a time; start-up window waived by the user, no foreign process on GPU 1) | 11:31 | running | tmux `expc_2x2`, queue `app/tests/logs/expC_2x2/_queue` |

**What it cannot say.**
- The GUI's own intermediate lag is bracketed, not measured.
- A's published numbers used the old ground truth, so `CGO_indep` against Experiment A's
  `craft_recipe_2` run is descriptive only; the main run's check 9 bounds that shift.

### Results, revision 1 (2026-11-15; 3 seeds × 5 folds × 5 manuscripts, 310 test slots per seed)

*Revision 1. Superseded by the [Current baseline](#current-baseline-results-of-revision-2)
(revision 2, after the audit's fixes); kept as the record.*

Tables: `app/tests/logs/expC/_aggregate/{report.md,cells.csv,contrasts.csv}`; figures
`expC_curves`, `expC_contrasts`, `expC_all_cells_page_cer`, `expC_all_cells_textedit`
(`.pdf` and `.png`) in the same directory.

Depth 3 (3 fine-tuning pages), Page CER / TextEdit, mean of 3 seeds; bold = best
predicted-layout cell (mahavakyartha TextEdit GO and CGO tie at 0.0870):

| manuscript | untuned | C | G | CG | O | CO | GO | CGO | perfect GNN CO | human CO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dvadasha | 0.1021 / 0.0887 | 0.1021 / 0.0887 | 0.0994 / 0.0862 | 0.0994 / 0.0862 | 0.0726 / 0.0662 | 0.0720 / 0.0657 | 0.0704 / 0.0641 | **0.0698** / **0.0635** | 0.0678 / 0.0598 | 0.0677 / 0.0597 |
| mahavakyartha | 0.1306 / 0.1094 | 0.1308 / 0.1101 | 0.1277 / 0.1062 | 0.1283 / 0.1073 | 0.1093 / 0.0897 | 0.1085 / 0.0901 | 0.1053 / **0.0870** | **0.1045** / 0.0870 | 0.1056 / 0.0829 | 0.0977 / 0.0808 |
| moderate | 0.3256 / 0.3440 | 0.3274 / 0.3444 | 0.3160 / 0.3331 | 0.3153 / 0.3320 | 0.1496 / 0.1771 | 0.1501 / 0.1761 | 0.1387 / 0.1669 | **0.1359** / **0.1638** | 0.1170 / 0.1230 | 0.1120 / 0.1201 |
| dense | 0.3330 / 0.3337 | 0.3294 / 0.3292 | 0.3008 / 0.3025 | 0.2994 / 0.3057 | 0.2418 / 0.2572 | 0.2386 / 0.2524 | 0.2056 / **0.2202** | **0.2049** / 0.2239 | 0.1486 / 0.1249 | 0.1388 / 0.1185 |
| circular | 0.5157 / 0.4729 | 0.5027 / 0.4558 | 0.5054 / 0.4481 | 0.5027 / 0.4418 | 0.4347 / 0.4006 | **0.4111** / 0.3705 | 0.4149 / 0.3525 | 0.4127 / **0.3386** | 0.3120 / 0.2638 | 0.2743 / 0.2217 |
| **pooled** | 0.2038 / 0.1951 | 0.2029 / 0.1934 | 0.1958 / 0.1868 | 0.1953 / 0.1864 | 0.1352 / 0.1369 | 0.1329 / 0.1333 | 0.1259 / 0.1264 | **0.1247** / **0.1245** | 0.1065 / 0.1005 | 0.1012 / 0.0950 |

Contrasts at depth 3, pooled (difference [95% page interval] {seeds negative of 3});
"established" = interval excludes 0 and all seeds agree in sign:

- **GNN fine-tuning, OCR on (GO − O): established on both metrics**, −0.0092 [−0.0182,
  −0.0018] {3/3} Page CER, −0.0105 [−0.0209, −0.0021] {3/3} TextEdit. With CRAFT on as well
  (CGO − CO): −0.0081 [−0.0168, −0.0008] {3/3} Page CER (established), TextEdit −0.0089
  [−0.0193, +0.0001] (not). Driven by dense (GO − O −0.036 / −0.037, established) and
  circular (TextEdit −0.048, established).
- **CRAFT fine-tuning, OCR on (CO − O): small, established on TextEdit only**, −0.0036
  [−0.0083, −0.0002] {3/3}; Page CER −0.0023 [−0.0051, +0.0001]. Carried by circular (Page
  CER −0.024, established), where CRAFT_3 deletes or adds about 37 nodes per test page.
- **CRAFT fine-tuning with GNN and OCR on (CGO − GO): not established**, −0.0012 [−0.0027,
  +0.0003] {2/3} Page CER, −0.0019 [−0.0042, +0.0001] {3/3} TextEdit. CGO is the best
  pooled cell on both metrics, and the best predicted cell on 4 of 5 manuscripts by Page CER
  (circular: CO) and 3 of 5 by TextEdit (dense: GO; mahavakyartha a tie), but its lead over GO
  is inside the noise. Per manuscript only moderate (TextEdit −0.0031) and the dvadasha
  natural null (below) pass the rule.
- **Interaction (CGO − GO) − (CO − O)**: +0.0011 [−0.0013, +0.0042], not established
  (moderate alone: Page CER −0.0032, established).
- **CRAFT or GNN fine-tuning without OCR fine-tuning** (C, G, CG): within 0.01 of untuned
  pooled; G and CG move dense by about −0.03 and circular TextEdit by −0.025 to −0.031 against
  untuned (G − none is not among the tested contrasts; C − none and CG − G are not
  established pooled at depth 3).
- **Layout still matters most.** The fine-tuned predicted layout (CGO) trails the perfect GNN
  with the same CRAFT and OCR (perfect GNN CO) by +0.018 [+0.011, +0.027] Page CER and +0.024
  TextEdit (established), and the perfect GNN trails the human layout by +0.005 (perfect
  nodes; established). Per manuscript the GNN gap is ~0 on mahavakyartha (strays; see
  caveats), +0.002 dvadasha, +0.019 moderate, +0.056 dense, +0.10 circular.

**Natural null: the rule's false-positive rate is not zero.** On dvadasha folds 1-4, CRAFT_k
made no edit and the re-cut changed no crop (pixel-compared), so `pred:CO` and `pred:O`
trained on identical data; any difference is GPU nondeterminism. Per (seed, fold), the
depth-3 Page CER difference is exactly 0 in 6 of 15 runs and otherwise 7 negative, 2 positive
(fold 1: −0.0035, −0.0005, −0.0019). Pooled over folds, it comes out at −0.0006 [−0.0008,
−0.0003] {3/3} and passes the rule, as does CGO − GO. So differences of a few 1e-4 per
manuscript are not resolvable with three seeds, and any single "established" call near the
noise floor (here CRAFT on dvadasha; possibly CGO − GO on moderate) should be read with that
in mind. Across the ~600 contrast × group × depth × metric tests a handful of such passes are
expected.

### Run record, revision 1

| Step | When | GPU | Outcome | Notes |
| --- | --- | --- | --- | --- |
| Ground truth backup and conversion | 2026-11-14 07:11 | none | 461 pages, 0 skipped | verified 2,161 changed lines, geometry unchanged |
| Unit tests | 2026-11-14 | none | 12 + 14 new pass; 397 backend pass | |
| CPU smoke (mahavakyartha fold 1, 2 test pages, tiny budgets) | 2026-11-14 | none | timed out at 3 h | CRAFT ladder (99 min) and GNN step 1 ran cleanly; CPU too slow (45 min per GNN epoch) |
| GPU smoke (same job, through `expc_gpu_queue.py`) | 2026-11-14 16:08 | 1 | pass, 2.5 min | all 29 cells predicted and scored; fusion identity holds; perfect GNN = human layout on these pages (identical nodes); one flag, depth-0 Page CER pred 0.0988 < human 0.1003: one character on one page where the predicted layout merged lines (TextEdit 0.0854 vs 0.0761 the right way round), noise; empty OCR on tiny marginal lines (folio numbers) in every cell, as in the base OCR |
| Pilot (seed 1111, fold 1, 5 manuscripts) | 2026-11-14 16:23-17:28 | 1 (2 jobs at a time) | 5/5 done | 14-47 min per fold (dvadasha longest), peak 5-11 GB reserved, 1.4-1.9 GB disk per fold after cleanup. All checks as expected: CRAFT_0 identity; CRAFT edits per test page 0 (dvadasha), 1 (moderate), 2-6 (dense), 4-5 (mahavakyartha), 18-37 (circular); re-cut crops 0/44 (dvadasha) to 23/80 (circular), no line gained or lost; sync keeps the corrected node counts; no cut line-id mismatch (circular 14-18 of 18 cuts transferred); every page predicted, ॥ present, no unpaired ।।. Two depth-0 ordering flags investigated: dvadasha pgnn 0.0982 vs human 0.0983 (one stray, noise); mahavakyartha pgnn worse than pred and human (45 strays, see caveats). Found GPU training nondeterminism (see Metrics and analysis); per-seed contrast spread added to `expc_aggregate.py` |
| Full run (remaining 70 fold jobs) | queued 2026-11-14 17:33 | 1 (3 jobs at a time) | 12 done by 19:34 (seed 1111 folds 2-3, moderate and mahavakyartha fold 4) | `app/tests/logs/expC/_queue_full`; tmux `expc_full`. Restarted 19:35 on user decision: seed 1111 only for now (5 folds per manuscript); seeds 2222 and 3333 deferred, not dropped (`jobs_all_seeds.txt`; relisting them in `jobs.txt` requeues them). Three in-flight fold-4 jobs (dvadasha, dense, circular) were killed and rerun from scratch (each fold starts by deleting its directory) |
| Seed 1111 remainder (8 fold jobs) | 2026-11-14 19:35 | 1 (up to 8 jobs; GPU 1 had no foreign process all day, so the start-up window was waived) | | tmux `expc_s1111`; with 3 jobs GPU 1 averaged about 60% utilisation because more than half of a fold is CPU work (layout post-processing, beam decoding, scoring); `config.json` in the queue dir retunes a running queue. With one seed the all-seeds sign rule cannot be applied: run-level noise is not covered, so differences of about 0.004 Page CER per manuscript stay unresolved. All 8 running by 19:53: GPU 1 at 95% mean utilisation over 10 min, peak 32.5 GB. Seed 1111 complete 20:57 (25/25 folds, 0 failed). `expc_checks.py --seed 1111`: no hard check failed (CRAFT_0 identity, re-cut line sets, cut line ids, pages, dandas); fresh base detection identical across the five folds of each manuscript (base CRAFT inference deterministic). Depth-0 ordering flags only: pgnn beats human by 0.0001-0.0003 on dvadasha (all folds) and moderate fold 4 (its lines lack the 15-46 human-added nodes), circular fold 5 pgnn < human on Page CER but not TextEdit, mahavakyartha pgnn worse (strays). Check 9: `pred:none` within 0.007 Page CER and 0.003 TextEdit of Experiment A per manuscript; dvadasha reproduces A within 0.0006 at every depth (`pred:GO` vs A joint, `human:O` vs A gt_layout). moderate and mahavakyartha Page CER sit about +0.002 above A even at depth 0 with TextEdit unchanged: the ground-truth conversion removed 2.5% and 3.4% of their characters (`।।` → `॥`, ZWNJ/ZWJ), which Page CER counts and TextEdit's `clean_string` strips. Interim seed-1111 aggregate in `app/tests/logs/expC/_aggregate_s1111` (`expc_aggregate.py --seeds 1111 --allow-partial`) |
| Seeds 2222 and 3333 (50 fold jobs) | queued 2026-11-14 19:55 | 1 (shared cap of 8 of our jobs per card) | 50/50 done 2026-11-15 00:30, 0 failed | User decision 19:5x: run all 3 seeds after all (expected to finish well before the evening of 2026-11-15). Second queue `app/tests/logs/expC/_queue_s2222_3333`, tmux `expc_s23`, beside the seed-1111 queue instead of restarting it (no work lost); it counts every job of ours on the card, so the two queues together hold 8 per card. `_queue_full` keeps these jobs deferred, so nothing runs twice |
| Checks, aggregate, figures | 2026-11-15 00:30-01:00 | none | complete | `expc_checks.py --seed {1111,2222,3333}`: 75/75 folds, no hard check failed; the same 10 depth-0 ordering flags in every seed (depth 0 involves no training). 13,020 page records per seed, all `success`; all 930 depth-0 records identical across the seeds. `expc_aggregate.py app/tests/logs/expC` (no `--allow-partial`): no fold or seed missing → `app/tests/logs/expC/_aggregate/`. Figures: `expc_figures.py app/tests/logs/expC/_aggregate` |
