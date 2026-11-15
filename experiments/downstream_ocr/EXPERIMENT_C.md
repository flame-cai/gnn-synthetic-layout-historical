# Experiment C: CRAFT, GNN and OCR fine-tuned in step

Status: **specification written 2026-11-14, before any Experiment C result.** Pilot (seed
1111, fold 1, five manuscripts) first, then the remaining seeds and folds. Do not edit the
specification after results are read; record deviations in the [Run record](#run-record).

Code: `experiments/downstream_ocr/experiment_c.py` (one job = one manuscript, seed and
fold), GPU queue `experiments/downstream_ocr/scripts/expc_gpu_queue.py`, unit tests
`experiments/downstream_ocr/tests/test_experiment_c.py` and
`app/tests/test_text_alphabet_unit.py`. Outputs: `app/tests/logs/expC/<manuscript>/seed_<s>/<fold>/`.

## Why

In Experiment A the three models were fine-tuned independently. At depth k, OCR_k was
trained on crops cut from the *upload-time base CRAFT* heatmap and GNN_k on graphs whose
nodes came from the *base* CRAFT, while the test pages were read through CRAFT_k → GNN_k.
So the downstream models trained on one input distribution and were tested on another
(investigation of 2026-11-14; anchored `craft_recipe_2` keeps the drift small except on
`circular_layout`, where 6-8% of the test pages' heatmap foreground and about 8% of their
nodes change). Experiment C re-derives each downstream model's training inputs from the
current upstream model, in dependency order CRAFT → GNN → OCR, the way the GUI is meant to.

## User decisions (2026-11-14)

- New methodology; results are **not comparable** with Experiment A or any earlier bundle
  (also because the ground truth changed, below). The paper is not the concern yet.
- Folds: Experiment A's (`experiments/ocr_recipe_iterations/folds/<manuscript>.json`; five
  manuscripts, 3 training pages, 5 folds, depths 1-3). Checked to equal
  `splits.make_three_folds(seed=42)` at every job start.
- Recipes: CRAFT `craft_recipe_2` (anchored detection), GNN canonical
  (`configs/gnn_finetuning_no_deleted_nodes.yaml`), OCR `improved_recipe_6`.
- **OCR re-cut** whenever CRAFT and OCR are both fine-tuned; **GNN sync** whenever CRAFT and
  GNN are both fine-tuned. Neither is a separate toggle (the 2×2 was declined).
- All three models chain incrementally (step k continues step k-1), with every history
  page's inputs re-derived from CRAFT_k at step k.
- Full factorial over {CRAFT, GNN, OCR} fine-tuning, plus a perfect-GNN arm and a
  human-layout arm (below). Strays stay one-node lines in the perfect-GNN arm; it gets the
  human circle cuts.
- 3 seeds everywhere (1111, 2222, 3333); fine-tuned checkpoints cleaned up after each fold
  is scored (seed 1111, fold 1, depth-3 checkpoints kept for spot checks).
- No VLM. No GNN→OCR self-training. Metrics unchanged. Spaces in the ground truth kept
  byte for byte.

## Ground truth

Converted 2026-11-14 before this experiment (`PRODUCTION.md`, "Double danda"): every `।।`
became `॥` (left-paired: `।।।` → `॥।`, `।।।।` → `॥॥`), zero-width joiners removed. 2,161 of
5,573 lines changed across 10 manuscripts, each exactly by those two rules, geometry
unchanged (verified against the backup `/mnt/ssd/kartik/gt_backups/20261114_pre_double_danda/`).
The OCR learns `॥` as `।।` (`app/recognition/text_alphabet.py`) and writes `॥` back.

## Design

### Per fold, per seed, in dependency order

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

### Cells (all evaluated on the fold's test pages, at depths 1-3; "none" at depth 0)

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

## Metrics and analysis (fixed now)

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

## Common-sense checks (each fold writes `checks.json`; the pilot is read by hand first)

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

## Caveats (to be kept with every result)

- **Coupling effects are not separately identified.** Without the declined 2×2, `CGO − GO`
  is the effect of CRAFT fine-tuning *with* re-cut and sync; it cannot say how much the
  coupling itself contributes. Experiment A's unsynced CRAFT numbers are not comparable.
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

## Run record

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

## Results (2026-11-15; 3 seeds × 5 folds × 5 manuscripts, 310 test slots per seed)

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

## Coupling 2×2 (user decision 2026-11-15; fixed before its runs)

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

## Revision 2 (2026-11-15): faithfulness audit, fixes and the combined rerun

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
- `--design full`: all three arms plus the 2×2 and re-cut mechanism cells, 57 cells per fold.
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

## Caveats, open decisions and verifier readiness (2026-11-15)

**Open decisions (yours):**
1. **Protocol.** C re-derives every history page from the current CRAFT; the GUI keeps each
   page's frozen detection. If the 2×2 shows that the couplings matter, either make the GUI
   re-derive (one CRAFT pass per history page per CRAFT step) or give the harness a
   timeline-replay mode that copies the GUI. If they do not matter, the difference is moot.
2. **Held-out confirmation set.** Recipes were screened on these same five manuscripts' folds,
   and a search loop will overfit to its verifier. Candidates: the Newar manuscripts once
   reviewed, or reserved pages.
3. **Acceptance rule for the harness.**
   - The natural null shows that the interval-plus-all-seeds rule passes differences of a few
     1e-4.
   - Same-seed reruns move single circular folds by up to 0.05 Page CER.
   - Needed: a minimum effect size, and the tests counted per decision.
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
7. **GUI races.** Should production make training steps strictly sequential (the next save
   waits for the previous step), which is what the harness models?

**Verifier readiness:**

| Item | State |
| --- | --- |
| Couplings (re-cut, sync) | in place; their worth measured by the 2×2 in revision 2 |
| Fresh CRAFT_0 per fold; 3 seeds; all-seeds rule; natural-null calibration | in place |
| Common-sense checks per fold; analysis fixed before results | in place |
| Faithfulness to the GUI | audited; two fixes in revision 2; rest documented above |
| Code isolation and provenance | in place from revision 2 (snapshot, hashes) |
| Run-to-run noise | CRAFT and GNN removed; OCR open (decision 4) |
| Held-out confirmation, acceptance rule, cost tiering and fixtures | open (decisions 2-3; fixtures: keep upstream detections, layouts and crops when iterating a downstream part) |
| Circular cuts and crop recall | open (decisions 5-6) |
