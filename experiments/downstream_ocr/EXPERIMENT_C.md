# Experiment C: CRAFT, GNN and OCR fine-tuned in step

**Status (2026-11-16).** Revision 2 is finished (75/75 folds) and is the **incumbent baseline**
for recipe iterations: CRAFT `craft_recipe_2`, the canonical GNN recipe, OCR
`improved_recipe_6` and production cropping (`app/tests/logs/expC_r2/`). Experiment C is to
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
| **Recipe switches** (`experiment_c.py`) | `--craft-recipe NAME` (a `craft_finetuning.recipes` name; it must detect anchored), `--gnn-config YAML` (shaped like `configs/gnn_finetuning_no_deleted_nodes.yaml`, with relative paths resolved against the repository; deleted-node supervision must stay off), `--ocr-recipe NAME` (an `OCR_RECIPE_REVISIONS` name), and `--crop-overrides JSON-or-file` (keys of the production line-segmentation strategy's runtime config, such as `BINARIZE_THRESHOLD`, `final_mask_normal_pad_px` or `minimum_half_width_px`; unknown keys are refused). The overrides apply wherever the harness cuts lines: training crops and the predicted, perfect-GNN and human layouts. Every switch left out is revision 2. Each fold's `manifest.json` records `recipes`, with the content hash of the GNN config. A root holds one recipe set (`_recipes.json`): `expC_r2` and the fixed roots take only the defaults |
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

**Round reports.** (none yet)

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
