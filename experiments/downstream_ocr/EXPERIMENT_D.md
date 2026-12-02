# Experiment D: a fast CRAFT fine-tuning verifier on a toy manuscript

> **Outdated harness (2026-12-02, user decision).** New experiments, recipe screens and
> acceptance decisions run on the method-agnostic benchmark `/mnt/ssd/kartik/manuscript_benchmark`
> (see "Evaluation: manuscript_benchmark" in `AGENTS.md`). This document and its results are
> kept as the historical record; do not start new iterations on this harness.

**Status (2026-11-19).** Built and run on 2026-11-19 at the user's request. The question was
why the GUI's CRAFT fine-tuning did not learn on the toy manuscript `craft_toy_data`.

- The diagnosis is done; see [Diagnosis](#diagnosis).
- The fixes are opt-in research code paths in `src/craft_finetuning/`. Production CRAFT is
  unchanged.
- One GUI change was made by user decision: a plain click no longer adds a node in Layout
  Mode; a node must be added by drawing a box.
- Open decisions are listed under [Decisions for the user](#decisions-for-the-user).

**Code and outputs.**
- Harness: `experiments/downstream_ocr/experiment_d.py`.
- Crop figure: `scripts/expd_crop_figure.py`.
- Unit tests: `app/tests/test_craft_experiment_d_unit.py`.
- Outputs: `app/tests/logs/expD/<run>/`, containing `manifest.json`, `progress.log`,
  `results.jsonl`, `summary.csv`, `summary.md` and `crop_cells.png`.

Runs:

- `20261119_main`: every arm except `rot_*`, plus the crop cells.
- `20261119_rot`: the two `rot_*` arms.

```bash
# from the repository root; GPU chosen with CUDA_VISIBLE_DEVICES; about 2 min per trained CRAFT cell on a shared GPU
python experiments/downstream_ocr/experiment_d.py --run <name> --seeds 1111,2222,3333 --ocr base,ft --decoders greedy,lm --crop-cells
python experiments/downstream_ocr/scripts/expd_crop_figure.py app/tests/logs/expD/<name>
```

## The observation (user, 2026-11-19)

The toy manuscript has two identical pages, each with one text line, "ककक".

- **Base detection.** CRAFT finds two nodes at heatmap x = 155 and x = 175 (y = 123).
- **Page 1 correction.** The user deleted 155 and drew two boxes:
  - one centred at 158.2, which re-centres glyph 2;
  - one centred at 141.1, which adds glyph 1, the missed one.

  The base OCR read page 1's crop correctly.
- **Page 2.** It was detected just in time with the CRAFT fine-tuned on page 1
  (`craft_1_r0001_3ff9a0`, recipe `craft_recipe_3`). It came out with the same two nodes, so
  the user corrected it again in the same way.

## What Experiment D measures

Page 1 is the training page and page 2 the evaluation page. A **CRAFT cell** is one CRAFT arm
with one seed (1111, 2222 or 3333).

1. **Fine-tune CRAFT on page 1** as the GUI's first `craft_fine_tune` job does:
   - init and teacher are the base checkpoint;
   - edit targets come from page 1's frozen detection map;
   - determinism is on, so CRAFT repeats bit for bit.
2. **Detect page 2** as the GUI's just-in-time detection does (`craft_detection._detect_page`).
   This is anchored fusion with the arm's fusion settings, or the fine-tuned model alone when
   its fusion is disabled. With no fine-tuning, it is the base detection.
3. **Read page 2:**
   - the pretrained GNN builds the lines;
   - the GUI's text-line strategy `local_polygons_stable_unwrap_v2` cuts the crops;
   - every OCR arm reads them with every decoder.
4. **Score** with TextEdit and Page CER against page 2's gold transcription. These two
   metrics are the only decision metrics. Node counts and peak positions are diagnostics.

The two OCR arms:

- **`base`**: the pretrained checkpoint.
- **`ft`**: fine-tuned on page 1's committed crops with `improved_recipe_6`, as the GUI's OCR
  active learning does.

The two decoders:

- **`greedy`**.
- **`lm`**: the GUI's char-LM beam over the committed training-page text. That text equals
  page 2's gold, so `lm` could leak the answer. It never changed a reading here.

GNN fine-tuning is not an arm. Its data builder needs at least 10 nodes per page
(`min_nodes_per_page`, `app/pretrained_gnn/gnn_preprocessing_v2.yaml`), and the toy pages have
3. The GUI's own layout job on this manuscript failed for the same reason: "Could not create
GNN edge-classification data".

A **crop cell** reads page 2's own human layout (nodes, edges and boxes) with the base OCR,
under two scenarios and two maps:

- the *real* page, and a *missed-ink* stress scenario in which CRAFT's map has lost the ink
  inside the box of every added node with no raw peak inside its box;
- polygons cut on the production map (the page's CRAFT heatmap) or on the CRAFT label map (see
  [Cropping](#cropping-current-heuristics-and-the-label-map-idea)).

On the real page, the production-map cell reproduces the saved PAGE-XML polygon exactly.

## Diagnosis

The fine-tuned CRAFT did change: its map moved by up to 0.34 on the line. Two layers then
threw the change away. Both layers are reproduced synthetically in
`test_craft_experiment_d_unit.py`.

**1. The training target contains the base's mistake.** Under `craft_recipe_2`,
`expc_craft_rot` (Experiment C's winner) and `craft_recipe_3` (the GUI's), the target built
for page 1 has as its own peaks exactly the base peaks, 155 and 175. Only `craft_recipe_1`'s
target has the user's nodes, 141, 158 and 175. Two rules cause this.

- **The re-centred node is kept where it was.** The deleted peak (155) and the box at 158.2
  are within the move radius (0.5 × `min_distance` = 10 px).
  - `craft_recipe_2` and `expc_craft_rot` call the pair a move: one kept detection at 155, no
    edit at all.
  - `craft_recipe_3` scores the box centre at 0.44 > 0.4 on the teacher's min-max scale and
    calls it "box_recentred". It ignores 155 (no negative) and caps the box at 0.85 × 155's
    peak, which keeps 155 as the peak.
  - Both rules are deliberate: anchored detection cannot move a node.
- **The added box loses its peak window to CRAFT's own sub-glyph blob.** CRAFT draws each क as
  two blobs, 6–7 px apart, so the line has six maxima for three glyphs: x = 140, 147, 155, 161,
  169, 175.
  - The box of glyph 1 is pasted as `max(teacher, Gaussian)`, peaking at 0.85–0.86.
  - The teacher's blob at x = 147 (0.87) stays inside the 20 px window, so the box centre is
    never a peak of the target.
  - The GUI's targets can therefore never ask for three nodes.

**2. Anchored detection cannot make the edit.** The fine-tuned model only edits the base
detection.

- It may delete a base peak where its own score is ≤ 0.4.
- It may add a peak only ≥ `min_distance` (20 px) from every surviving base peak, and only
  where the base map is ≤ 0.4.
- Glyph 1 fails both conditions: it is 14 px from base node 155, and the base map there is
  0.84. CRAFT saw the ink; its 20 px peak window merged it.
- The GUI's own record shows the result. Page 2's provenance under `craft_1` has
  `k_peaks 2, deleted 0, added 0`, and the published nodes and map equal the base's byte for
  byte.
- The fine-tuned models' own peaks on page 2 were 147 and 175 (`craft_1`, trained on page 1)
  and 141 and 175 (`craft_2`, trained on pages 1 and 2).

**This is not a toy-only failure.** Iteration 6 (`experiments/craft_recipe_iterations/it6/README.md`)
measured the distance from each real human addition to the nearest kept peak: median 0.74 /
0.77 / 0.96 pitch (p10 0.37 / 0.54 / 0.65) on dense / moderate / dvadasha. Most real
additions therefore fall inside the zone the addition rule refuses. That log already described
the fine-tuned model's additions as "conservative: the fixed 20 px rule". On circular, its
additions found 3.4–6.1 of 13.7 human additions per test page.

**Why the rules are as they are.** `craft_recipe_1` (no moves; the fine-tuned model replaces
the base detector) made dense_layout worse (+0.013 mean TextEdit with the GNN fine-tuned).

- CRAFT's peaks are fragile: a 1 px shift moves or loses about 11% of a dense page's nodes.
- About half of dense's deletions were re-centrings, which recipe 1 trained as a negative on a
  real character plus a positive a few px away.
- Moves and anchored detection (`craft_recipe_2`) were the fix. The data was click-only, so the
  cost to additions near kept peaks was not visible.

## Production versus Experiment C: CRAFT data preparation

The training mechanism is the same:

- init = teacher = the previous checkpoint;
- edited pages are replayed newest first;
- edit targets come from each page's detection map.

Experiment C uses a fresh fp32 base map; the GUI uses the frozen fp16 map, which is the base
map on this toy page.

The recipes differ only in the box rule. `craft_recipe_3` = `expc_craft_rot` +
`target.box_moves`. On click-only data, which is all of Experiment C's data, the two recipes
build identical targets. On the toy they diverge:

- **`expc_craft_rot`** keeps 155 as a kept node and pastes glyph 1 at 0.86, the median of the
  kept peaks. Its training target still peaks at 155 and 175. Its model nevertheless found
  glyph 1 in every seed: its peaks on page 2 were 141, 155 and 175. That is a near-tie between
  the pasted 0.86 and the blob's 0.87, not something the target asks for. Fusion then dropped
  the 141 peak.
- **`craft_recipe_3`** ignores 155 rather than keeping it, so 155 gets no kept-node anchor. It
  caps the box at 158 below 155 and pastes glyph 1 at 0.85, the only kept peak. Its model's
  peaks were 147 and 175: it moved toward the wrong blob of glyph 1. The add rule cannot rescue
  it (`r3_add`). Zones reach the right reading with the wrong nodes (`r3_zone`, see Results).

## Fix candidates (opt-in; off by default; production unchanged)

- **`target.box_mode = "replace"`** (`targets.py`): a drawn box is a gold label (user,
  2026-11-19).
  - A boxed added node is always a positive at the box centre. It is never a move, never a
    split and never capped, and it is always trained.
  - Inside the box the target is the box Gaussian (σ = side / 4), replacing whatever was
    there, CRAFT's sub-glyph blobs and kept peaks included. A kept peak that shares the box
    centre's peak window from outside is outranked.
  - The first version, used in `20261119_main`, still capped a box below a kept peak in its
    window and protected a kept peak's blob inside a box. Neither case occurs on the toy, so its
    targets are identical there.
  - A deleted peak inside a box becomes a negative outside every box, over the pixels nearer
    to it than to any corrected node.
  - Clicked (unboxed) additions keep the old rules.
  - On toy page 1, the target's own peaks are exactly the user's nodes, 141, 158 and 175.
- **`FusionConfig.add_min_frac` / `add_base_max`** (`fusion.py`). The "add" arms use 0.5 / 1.0:
  an addition needs half the peak window (10 px, what the peak filter itself resolves) from
  every surviving base peak, and the base-score veto is lifted.
- **`FusionConfig.zone_tau`**: local replacement. Where the fine-tuned model's normalized map
  differs from the base's by more than τ (0.2; the zone is dilated by half a window), its peaks
  and its map replace the base's. Elsewhere the anchored rules apply. Self-fusion is still the
  identity.

## Results (3 seeds; every OCR arm and decoder gave the same reading)

| CRAFT arm | Change | Training target's peaks | Model's own peaks on page 2 | Final nodes | Reading | Page CER | TextEdit |
|---|---|---|---|---|---|---|---|
| `none` | no fine-tuning | – | – | 155, 175 | कक | 0.333 | 0.333 |
| `craft_recipe_3` | the GUI's recipe | 155, 175 | 147, 175 | 155, 175 | कक | 0.333 | 0.333 |
| `expc_craft_rot` | Experiment C's winner | 155, 175 | 141, 155, 175 | 155, 175 | कक | 0.333 | 0.333 |
| `craft_recipe_1` | no moves; the model replaces the base | 141, 158, 175 | 141, 158, 178–179 | (its own) | ककक | 0.000 | 0.000 |
| `r3_add` | GUI recipe + add rule | 155, 175 | 147, 175 | 155, 175 | कक | 0.333 | 0.333 |
| `r3_zone` | GUI recipe + zones | 155, 175 | 147, 175 | 147, 175 | ककक | 0.000 | 0.000 |
| `rot_add` | Exp C winner + add rule | 155, 175 | 141, 155, 175 | 155, 175, 141 | ककक | 0.000 | 0.000 |
| `rot_zone` | Exp C winner + zones | 155, 175 | 141, 155, 175 | 3 nodes | ककक | 0.000 | 0.000 |
| `r3_box` | box targets, GUI fusion | 141, 158, 175 | 3 peaks | 155, 175 | कक | 0.333 | 0.333 |
| `r3_box_add` | box targets + add rule | 141, 158, 175 | 140/141, 158, 175 | 155, 175, 140/141 | ककक | 0.000 | 0.000 |
| `r3_box_zone` | box targets + zones | 141, 158, 175 | 140/141, 158, 175 | 140/141, 158, 175 | ककक | 0.000 | 0.000 |
| `r3_box_nofuse` | box targets; the model replaces the base | 141, 158, 175 | 140/141, 158, 175 | 140/141, 158, 175 | ककक | 0.000 | 0.000 |

Reading the table:

- Both layers are needed for the right nodes. The target fix alone (`r3_box`) is blocked by
  fusion. The add-rule fix alone (`r3_add`) fails with the GUI's targets: its model's peak at
  147 is 8 px from 155.
- `r3_zone` reads correctly with the wrong nodes. Its zone replaced base node 155 with the
  model's 147, which is glyph 1's right blob. That pulls the baseline onto glyph 1, so the crop
  covers all three glyphs, but glyph 2 has no node. It passes on the metrics, while the user
  would still have to fix the graph.
- With Experiment C's targets, a fusion fix alone works on this page (`rot_*`). That relies on
  the near-tie above, not on a target that asks for glyph 1.
- `craft_recipe_1` works here for the reasons above, which are the same reasons it was retired.
  Its merge rule also pulled glyph 3's node to 178–179 and changed the map by up to 0.63,
  against about 0.35 for the anchored recipes.

## Cropping: current heuristics and the label-map idea

**No heuristic draws coverage around an added node.** Nodes enter the crop only as vertices of
the line's baseline (`gnn_inference.py`), and the node radius is never read; a GUI save writes
radius 0 for every node. Polygons come from the CRAFT heatmap. The pipeline is
`local_polygons_stable_unwrap.py` with the `STABLE_UNWRAP_V2_CONFIG` keys:

1. The saved heatmap JPEG (`heatmaps/<page>.jpg`) is resized to page px and thresholded at
   0.45 (`_heatmap_boxes`). Blob centres must lie within 20 px of the baseline
   (`component_max_distance_px`). Blobs claimed by two lines within 18 px are split pixel by
   pixel.
2. Each blob gets a rectangle padded by `BBOX_PAD_H` 0.5 × its half-length (at least 2 px)
   along the line, and `BBOX_PAD_V` 0.7 × its half-height + 6 px across.
3. **End rectangles.** If the blobs stop more than 2 px short of a baseline end, a rectangle
   from the end to the line's median blob half-length is added. Each end gets 2 px of outer
   pad.
4. **Cleanup.** Otsu binarisation; a component touching the top or bottom edge with height
   ≤ 0.4 × the crop (`CC_SIZE_THRESHOLD_RATIO`) trims that side.
5. **Whole-line image fallbacks**, only when a line has no blob at all: an adaptive threshold,
   then a ±12 px band.
6. **Short-line clip**, for open lines with ≤ 8 vertices and ≤ 140 px. Each vertex keeps its
   nearest rectangle, cut to ±min(18, 0.75 × spacing) along the line.
7. **Gap bands.** Each gap between consecutive rectangles gets a band of ± the line's
   90th-percentile half-width (12–180 px). A final 1 px dilation along the line follows.
8. **v2 ink completion.** Dark components touching the mask within 10 px above or below are
   added whole.
9. The crop follows the 9 px-smoothed baseline. Pixels outside the polygon become the page
   median. Read Mode and the OCR-training crops never re-read the heatmap: they cut from the
   saved Coords, Baseline and line metadata.

So an added node is covered only if CRAFT's map already has ink there, or if it falls in a gap
band, an end rectangle or ink completion. A deleted node's blob still shapes the polygon. On
toy page 1:

- glyph 1 is inside the saved polygon because CRAFT's map had blobs there;
- the added node extended the baseline so those blobs passed the 20 px gate;
- without that node, only 18% of glyph 1 was covered.

**The label-map idea (user).** The label map is the corrected page's CRAFT training target
under `box_mode="replace"`:

- each drawn box becomes a Gaussian;
- a clicked node gets the line's median blob shape (the "statistical heuristic");
- deleted detections are removed;
- kept detections stay as CRAFT drew them.

Cutting the polygons on the label map instead of the raw heatmap is the cropping change under
test.

| Crop cell (page 2, human layout, base OCR) | Polygon x-extent (image px) | Reading | Page CER |
|---|---|---|---|
| real page, production map (reproduces the saved polygon) | 267–375 | ककक | 0.000 |
| real page, label map | 263–369 | ककक | 0.000 |
| missed-ink stress, production map | 275–375 (cuts glyph 1's left loop) | कक | 0.333 |
| missed-ink stress, label map | 263–369 | ककक | 0.000 |

These are the `20261119_main` crop cells; the GPU smoke run gave identical numbers. The label
map makes no difference when CRAFT already saw the ink. It rescues the case where CRAFT missed
the ink. See `app/tests/logs/expD/20261119_main/crop_cells.png`.

Not tested: OCR training crops cut on the label map. OCR fine-tuning changed no reading on this
toy, so the toy cannot show that effect.

## Decisions for the user

1. **Which fusion to adopt, and validation first.** The toy shows the failure and that each
   fix makes page 2 correct, but it is one line of one page. Both fusion options apply to
   click-only data too, so Experiment C can screen them against the incumbent `expc_craft_rot`
   by its runbook:
   - `add_min_frac 0.5` + `add_base_max 1.0` (`rot_add`), the minimal change;
   - zones (`rot_zone`).

   The dense-page fragility is exactly what they risk.
2. **Box targets.** `box_mode` is a no-op on Experiment C's click-only data. It can only be
   validated on box-annotated pages: this toy, or new annotations. Point additions are
   deprecated in the GUI, so box targets are the long-term supervision.
3. **Label-map cropping at Layout save.** This would mean writing the label map as a separate
   PNG and passing it as the strategy's `heatmap_path`. The live `heatmaps/<page>.jpg` would
   not be overwritten; it belongs to JIT detection.
   - Read Mode and OCR training would follow through the Coords.
   - Experiment C's human-layout arm can screen it on real pages, where clicked nodes get the
     line-median Gaussian.
   - Crop-style changes have lost before through the pretrained OCR's prior: `ink_colfix`,
     `rot_scale`.
4. **The GUI's plain click no longer adds a node** (done on 2026-11-19, user request). Existing
   pages keep their clicked nodes, and fine-tuning keeps the click rules for them.

## Caveats

- **Scope.** One text line on two identical pages: this is a memorization test of the
  pipeline, not a generalization estimate.
- **LM leak.** The `lm` decoder's text is page 1's gold, which equals page 2's gold. It changed
  no reading.
- **OCR noise.** OCR fine-tuning is not bit-reproducible (CTC). Each run fine-tunes its own
  `ft` checkpoints.
- **Shared GPUs.** Runs used GPUs 1 and 2 while another user's jobs were on them (user's
  go-ahead, 2026-11-19), so the timings are slow.

## Follow-up: toy and dense_layout (user, 2026-11-19 ~13:45)

**The user's request.**
- Revisit the 20 px threshold. It is configurable, and it is used in CRAFT prediction (the peak
  window) and in the fine-tuning recipe (the move radius, the peak-window caps and the fusion
  addition distance), "especially for dense handling".
- Find a threshold or a related strategy that works on this toy and on dense_layout. Ideally the
  fine-tuned CRAFT detects each क on page 2 as one blob, learned from the page-1 boxes.
- "A box drawn by user in the UI is a golden label. Craft must be finetuned on it and no rule
  should override that training."
- Clean up the fine-tuned models of failed candidates as we go. The user is away for 24 hours.

**Done before any follow-up result.**
- `box_mode="replace"` now treats boxes as gold. A box is never capped, it is always trained,
  and inside it the box replaces everything, a kept peak's blob included. A kept peak that
  shares the box centre's peak window from outside the box is outranked.
- New `kept_mode="box"`: kept nodes on a line with drawn boxes are taught as one box-shaped
  blob.
- Registered research recipes, opt-in by name; `RUNTIME_CRAFT_RECIPE` is unchanged:
  `expd_box_zone`, `expd_box_add` and `expd_box_kept_zone`. Each is `expc_craft_rot` + gold
  boxes + a detection rule.
- Experiment C (`--min-distance`) and Experiment D (`--min-distance`) can override the peak
  window.
- The GPU queue has an opt-in `shared_ok_gpus` setting (the user cleared shared GPUs on
  2026-11-19).

**Peak-window diagnostic (base CRAFT; node counts only, not a decision metric).**
- On the toy's map, a window of 15–16 px gives one node per glyph (147, 155, 175).
- At 17 px and above it gives 2 nodes.
- At 14 px and below, CRAFT's two blobs per glyph split into extra nodes.
- Four dense pages, at 16 px against 20 px: 11–31 extra nodes per page against 0–7, and 5–23
  missing against 6–30.

**Runs.**
- Toy:
  - `20261119_w20`: candidates at the default 20 px window.
  - `20261119_w16`: the same candidates at `--min-distance 16`.
- dense_layout, Experiment C `--design full` with the incumbent's crop keys (`rot_topo.json`),
  seed 1111, 5 folds:
  - `expC_expd_box_zone`;
  - `expC_expd_box_add`;
  - `expC_rot_md16`: the incumbent recipe at a 16 px window.
- The incumbent is `expC_rot_topo`. On dense's click-only data it equals production
  (`craft_recipe_3` + v2 cropping), and `box_mode` and `kept_mode` are no-ops there.

**Decision rule (pre-registered 2026-11-19 13:55, before any follow-up result).**
1. **Toy.** A candidate passes if page 2 reads ककक (Page CER 0 and TextEdit 0) in all 3 seeds,
   with every OCR arm and decoder.
2. **Dense screen** (seed 1111). The CGO cell, pooled at depth 3, must be at most +0.002 worse
   than `rot_topo` on both TextEdit and Page CER. That bound is about one seed's noise on dense.
   Candidates that pass go to confirmation.
3. **Dense confirmation** (seeds 2222 and 3333 added). The 3-seed mean CGO difference at
   depth 3 must be at most +0.001 on both metrics.
   - A candidate lower on both metrics is reported as a winner by the search's rule.
   - The C-only cell and depths 1–2 are reported for transparency.
4. **Choice.** Among candidates passing 1–3, prefer the one whose fine-tuned model has one
   blob per toy character (diagnostic `blobs_per_human_node`), then the smaller dense
   difference.
5. **No production change without the user.** `RUNTIME_CRAFT_RECIPE` stays `craft_recipe_3`.

**Round 2 (pre-registered 2026-11-19 15:40, before its results; the decision rule above applies
unchanged).**

*Why.* Interim round-1 dense folds showed the relaxed rules letting a click-trained model's
drift through. On held-out dense pages under fold 1's CRAFT_3, zones at τ = 0.2 replaced 32–91
base peaks per page, and half-window additions added 19–29, most of them on the shoulder of an
existing blob.

The toy's box-trained correction is large and local:
- zones replace the right peaks up to τ = 0.5;
- its missing glyph's added peak has a deep valley (< 0.3) to the nearest base peak.

At the stricter thresholds, dense drift falls to 0–7 replacements (τ = 0.5) and 1–5 valley
additions per page.

*Candidates* (new opt-in option `FusionConfig.add_valley_max`; default 1.0 never vetoes):
- `expd_box_zone50` and `expd_box_kept_zone50`: zones at τ = 0.5.
- `expd_box_addv`: half-window additions without the base veto, but only where the model's map
  dips to ≤ 0.3 × the lower end between the new peak and its nearest base peak.

*Caveat: adaptive choice.* The thresholds were chosen from dense fold 1's test pages, a
node-level diagnostic, and from the toy. The dense screen then runs all five folds, fold 1
included, so its verdict is not fully independent.

*Runs.*
- Toy: `20261119_r2`.
- Dense: `expC_expd_box_zone50` and `expC_expd_box_addv` (seed 1111, 5 folds; same design
  and crop keys).

## Fresh round (user, 2026-11-19 ~16:05): minimal deviation, gold boxes, box-gated detection

**The user's instructions.**
- Drop the valley rule.
- Deviate as little as possible from production (`craft_recipe_3`), keep the 20 px threshold,
  and respect the gold-box rule.
- The toy (box annotations) should improve, and dense (point annotations) may stay unchanged.
- Start with 1 fold and 1 seed, and stop every earlier candidate. The earlier queues (`zone50`,
  `addv`) and the gold toy runs were stopped unfinished; their partial outputs are not used.

**Candidate `expd_gold_min`** (`recipes.py`): `craft_recipe_3` plus two changes.
- **Training: the user's gold-box rule.** It is `target.box_mode="replace"` with
  `target.box_deleted="ignore"`:
  - a drawn box always trains, uncapped, and inside its box it replaces the teacher;
  - a deleted node the user re-boxed (inside the box, or a move within 10 px) contributes
    nothing.

  On pages without boxes the targets are byte-identical to `craft_recipe_3`'s (unit-tested).
- **Detection: the box gate.** It is `FusionConfig.zone_needs_boxes`, resolved by
  `fusion.gated`:
  - zones at 0.5 apply only to a checkpoint whose training pages had drawn boxes;
  - otherwise detection is exactly `craft_recipe_3`'s anchored rule (unit-tested).
- `expd_gold_min_kept` is the same plus `target.kept_mode="box"` (one blob per kept glyph).

**Results, seed 1111.**

Toy (`app/tests/logs/expD/20261119_fresh`; every OCR arm and decoder gave the same reading):

| Recipe | Final nodes | Blobs per glyph | Reading | Page CER / TextEdit |
|---|---|---|---|---|
| `craft_recipe_3` (production) | 155, 175 | 2, 2, 2 | कक | 0.333 / 0.333 |
| `expd_gold_min` | 141, 158, 175 | 2, 1, 1 | ककक | 0.000 / 0.000 |
| `expd_gold_min_kept` | 141, 158, 175 | 1, 1, 1 | ककक | 0.000 / 0.000 |

dense_layout fold 1 (`app/tests/logs/expC_expd_gold_min`, Experiment C `--design full`, the
incumbent's crop keys):
- the CRAFT_3 checkpoint is byte-identical (SHA-256) to production's (`expC_rot_topo`, same fold
  and seed);
- the detections of every step are identical (node counts and fusion stats).

So the CRAFT side of dense is unchanged by construction. The GNN and OCR ladders can differ
from production only by their own training nondeterminism.

**dense_layout fold 1, seed 1111: full result** (`expC_expd_gold_min` minus `expC_rot_topo`, the
same fold and seed; Page CER / TextEdit).

| Cells | Difference |
|---|---|
| no fine-tuning, and CRAFT-only (`C`), at every depth | exactly 0 / 0 |
| `CO` d3 | 0.000 / +0.003 |
| `CG` d3 | +0.013 / +0.010 |
| `CGO` d1 / d2 / d3 | 0.000 / +0.001, −0.010 / +0.001, +0.015 / +0.011 |
| `G` d3 | −0.007 / +0.003 |
| `O` d3 | +0.002 / +0.001 |
| `GO` d3 | −0.004 / +0.007 |

The fine-tuned GNN and OCR cells move by up to ±0.015 on one fold.

- The CRAFT checkpoints and the detections are byte-identical to production's, so the GNN and
  OCR train on identical inputs.
- The `G`, `O` and `GO` cells, which involve no CRAFT fine-tuning at all, move by the same
  order.

So these differences are GNN and OCR training nondeterminism, not the recipe. Dense is
unchanged by construction, as the box gate intends.

**Toy, seeds 2222 and 3333** (`20261119_fresh_s2s3`): `expd_gold_min` and `expd_gold_min_kept`
read ककक (Page CER 0, TextEdit 0) in every OCR arm and decoder.
- So with seed 1111 they pass in 3 of 3 seeds.
- `_kept` has one blob per glyph in all three seeds.
- The final nodes are the user's node set every time (140/141, 158, 175).

**Status (2026-11-19 ~16:50).**
- Leading candidates: `expd_gold_min` and `expd_gold_min_kept`, `_kept` recommended.
- The toy improves (0.333 → 0, 3 seeds), and dense is unchanged by construction (fold 1,
  seed 1111).
- Production is still `craft_recipe_3`. Adopting needs the user's decision and two small
  production changes:
  - the CRAFT job's checkpoint sidecar records `trained_with_boxes`, inherited along the
    lineage;
  - `craft_detection.fusion_plan_for` applies `fusion.gated`.
- Cleanup: the fine-tuned checkpoints of every failed or aborted candidate are deleted, with
  SHA-256s in each root's `cleanup_failed_candidate.json`.

## Decision (user, 2026-11-19 ~17:55): `craft_recipe_4` becomes the GUI's CRAFT recipe

**What the user decided.**
- No fusion: once CRAFT is fine-tuned, each new page is detected by the fine-tuned model alone,
  its nodes and its heatmap. There is no zone threshold and no box gate.
- Training: `craft_recipe_3` with the gold-box rule, `target.box_mode="replace"` and
  `target.box_deleted="ignore"`, as `expd_gold_min`.
- "One blob per kept glyph" (`kept_mode`) stays off. A kept node sits wherever CRAFT's peak
  was, often on one half of the glyph, so that option would teach blobs centred off the glyph,
  unlike the boxes.
- The 20 px peak window is unchanged.

**Code.**
- `recipes.py`: `craft_recipe_4` (no fusion entry) and `RUNTIME_CRAFT_RECIPE =
  "craft_recipe_4"`.
- The GUI needs no other change: a checkpoint whose sidecar disables fusion already detects
  alone (`craft_detection.fusion_plan_for`), as `craft_recipe_1`'s did.
- Tests updated: the runtime recipe, recipe 4 = recipe 3 + gold boxes, and a move onto a drawn
  box trains as one edit.
- The GUI health check now verifies the no-fusion path.

**PENDING (user, 2026-11-19).** `craft_recipe_4` is validated only on this toy.
- The five real manuscripts have click (point) additions only; on them the recipe trains like
  `craft_recipe_3` but detects without anchoring.
- The user will re-annotate them with the CRAFT box convention: every added node is a drawn
  box, with no point additions.
- Then test `craft_recipe_4` against `craft_recipe_3` on TextEdit and Page CER. The Experiment C
  harness with `--craft-recipe craft_recipe_4` would need its anchored-only check relaxed, since
  recipe 4 has no fusion.

**Verification of `craft_recipe_4` (2026-11-19 ~18:05).**
- **Toy** (`app/tests/logs/expD/20261119_craft_recipe_4`, seeds 1111, 2222 and 3333): page 2
  reads ककक (Page CER 0, TextEdit 0) in every seed, OCR arm and decoder. The nodes are the
  user's boxes (140/141, 158, 175), detected by the fine-tuned checkpoint alone.
- **GUI health check** (`experiments/craft_recipe_iterations/jit_e2e/health_check_three_models.py`,
  the real Flask app and job orchestrator on circular_layout pages): 34/34 pass.
  - The promoted checkpoint's sidecar disables fusion.
  - The next page is re-detected by the fine-tuned checkpoint alone: 148 nodes. The anchored
    detection of that page recorded in iteration 6 had 151 (204 base peaks, 61 deleted,
    8 added).
  - The previous health-check result is kept as `health_check_result_before_craft_recipe_4.json`.
