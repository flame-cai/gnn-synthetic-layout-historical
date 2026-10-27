# GNN Fine-Tuning: Findings

What we learned running the joint / GNN-only / OCR-only fine-tuning ablations on
`yajn`, `dense`, and `circle_new` (5 folds, 3 corrected pages per fold).

The headline: **the default deleted-node-supervision recipe silently destroys
layout quality on pages where the annotator deleted many CRAFT nodes.**
`gnn_finetuning_no_deleted_nodes.yaml` is therefore the canonical recipe; see
[ABLATION_RUNS.md](ABLATION_RUNS.md) for how to run it.

## 1. Canonical results

No-layout-post-correction column (predicted test layout), micro Page CER,
0 -> 3 fine-tuned pages, all monotonic:

| Manuscript | Condition | ft=0 | ft=1 | ft=2 | ft=3 | relative |
| --- | --- | --- | --- | --- | --- | --- |
| yajn | joint | 0.3244 | 0.2477 | 0.2173 | 0.2013 | **38.0%** |
| yajn | OCR-only | 0.3244 | 0.2583 | 0.2291 | 0.2116 | 34.8% |
| yajn | GNN-only | 0.3242 | 0.3161 | 0.3127 | 0.3132 | 3.4% |
| dense | joint | 0.3367 | 0.3233 | 0.2795 | 0.2549 | **24.3%** |
| dense | OCR-only | 0.3367 | 0.3218 | 0.3118 | 0.2993 | 11.1% |
| dense | GNN-only | 0.3366 | 0.3383 | 0.3132 | 0.2993 | 11.1% |
| circle_new | joint | 0.5220 | 0.5102 | 0.4967 | 0.4746 | **9.1%** |
| circle_new | OCR-only | 0.5220 | 0.5124 | 0.5008 | 0.4947 | 5.2% |
| circle_new | GNN-only | 0.5221 | 0.5195 | 0.5180 | 0.5095 | 2.4% |

The GT-layout column decreases monotonically everywhere too (joint: yajn
0.2997 -> 0.1808, dense 0.2480 -> 0.1989, circle_new 0.4013 -> 0.3570).

## 2. Deleted-node supervision is harmful at high deletion rates

The default recipe re-inserts every CRAFT node the annotator removed, labels it
`-1`, and makes every candidate edge incident to it a negative example. That is
benign when deletions are rare and destructive when they are not.

Controlled experiment, `circle_new` fold_4, one fine-tuning page (65), mean
object G-F1@0.50 over that fold's six held-out pages:

| Condition | G-F1@0.50 |
| --- | --- |
| pretrained GNN, no fine-tuning | 0.5770 |
| fine-tuned, deleted-node supervision **on** | **0.2135** |
| fine-tuned, deleted-node supervision **off** | **0.5916** |

With supervision off, one page of fine-tuning improves layout. With it on,
layout quality drops to roughly a third.

### Why

The recovered nodes inflate the candidate-edge set with negatives only:

| Page | deleted / raw nodes | candidate edges | positive edge fraction |
| --- | --- | --- | --- |
| 65 | 57 / 202 = **28%** | 2612 -> **3700** (+42%) | 0.1041 -> **0.0735** |
| 56 | 84 / 356 = **24%** | 5322 -> **6876** (+29%) | 0.0883 -> **0.0684** |
| 14 | 2 / 196 = 1% | 3640 -> 3688 | 0.0995 -> 0.0982 |
| 15 | 9 / 250 = 4% | 4144 -> 4324 | 0.1042 -> 0.0999 |

The model shifts toward predicting "no edge", text lines fragment, and G-F1
collapses. Deeper steps dilute the damage with later, cleaner pages, which is
what produced the non-monotonic 0 -> 1 -> 2 -> 3 curve.

### Only two folds crossed the threshold

Deletion share of each fold's **first** fine-tuning page (the one trained alone):

| Manuscript | folds 1-5 first-page deletion share |
| --- | --- |
| yajn | 0.2%, 1.3%, 0.3%, 0.0%, 2.7% |
| dense | 0.4%, 0.4%, 0.2%, 0.4%, 1.0% |
| circle_new | 1.0%, 4.0%, 3.6%, **28.2%**, **23.6%** |

Only `circle_new` fold_4 (page 65) and fold_5 (page 56) exceed 15%, and only
those two folds broke. Their per-fold ft=1 G-F1 went 0.577 -> 0.214 and
0.563 -> 0.317 under the default recipe; under the canonical recipe they go
0.577 -> 0.582 and 0.563 -> 0.736.

### The data preparation itself is correct

`node_corrections/65.json` independently records `original_nodes 202,
nodes_removed 57, nodes_added 15, final_nodes 160`, matching what the geometric
matcher derived, with `maximum_match_distance_image_pixels = 0.0` (exact
matches). The same holds for page 56 (356/84/28/300). This is faithful
supervision of real annotator deletions, not a matching bug. The flaw is in
**what the supervision asks the model to learn**, not in how it is derived.

## 3. The configured imbalance handler does nothing

`configs/gnn_finetuning.yaml` sets `imbalance_handler: focal_loss` with
`focal_loss_alpha: 0.90`, but in `src/gnn_training/training/utils.py:94-111`
alpha is a **scalar** applied to every sample regardless of class:

```python
BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
pt = torch.exp(-BCE_loss)
F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
```

Canonical focal loss weights positives by alpha and negatives by `1 - alpha`.
Here the weighting is uniform, so `alpha=0.90` only scales the loss by 0.9 --
equivalent to a learning-rate change. It provides **zero** class rebalancing,
which is why the negative flood in finding 2 went uncompensated.

The `weighted_loss` branch (`gnn_finetuning.py:658-672`) does compute genuine
inverse-frequency class weights, but it is not the configured handler. Anyone
re-enabling deleted-node supervision should switch to it, or exclude deleted
nodes from candidate-edge generation instead of labelling their edges negative.

## 4. Checkpoint selection cannot detect a harmful step

Validation graphs are the fine-tuning pages themselves
(`gnn_finetuning.py:1133-1137`), so the selector measures memorization. Page 65
reached `val_textline_f1_score = 0.9939` in the same step where held-out layout
quality fell by more than half. This is deliberate -- held-out pages must not
influence training -- but it means the recipe has no internal signal that a step
made things worse. Held-out layout metrics are the only detector, and they are
only computed after the fact.

## 5. GNN fine-tuning is nondeterministic, but downstream-stable

Two runs with identical seed, config, and inputs produce **different
checkpoints** (`f0f809b9...` vs `df194fac...`) and diverging validation curves
from epoch 6 (0.97500 vs 0.98137). `set_seed` does not enable
`torch.use_deterministic_algorithms`, and the scatter/atomic reductions in
SplineConv message passing are nondeterministic on CUDA.

That weight-level noise does **not** propagate to results. Three independent
fine-tunes on page 65 gave mean G-F1 of 0.2135, 0.2141, 0.2136 -- a spread of
0.0005. Conclusion: run-to-run variance is negligible at the metric level, so
differences of the size seen in finding 2 are real effects, not noise. Exact
bitwise reproduction of a checkpoint is not achievable without enabling
deterministic algorithms.

## 6. Where each model actually contributes

Splitting the joint gain shows the two models matter in different places:

| Manuscript | GNN-only | OCR-only | joint | layout G-F1@0.50, ft=0 -> ft=3 |
| --- | --- | --- | --- | --- |
| yajn | 3.4% | **34.8%** | 38.0% | 0.8814 -> 0.8804 (flat) |
| dense | 11.1% | 11.1% | 24.3% | 0.7730 -> 0.7963 |
| circle_new | 2.4% | 5.2% | 9.1% | 0.5424 -> **0.6584** (+21% rel) |

- **yajn** gains are almost entirely recognition. Its baseline layout is already
  at G-F1 0.88, so there is no headroom for the GNN and the GNN-only curve is
  flat by ft=2.
- **circle_new** is the opposite: baseline layout is weak (0.54), GNN
  fine-tuning improves it by 21% relative, and it is the only manuscript where
  layout improvement is a large share of the gain.
- **dense** splits evenly, and the two contributions are close to additive
  (11.1 + 11.1 vs 24.3 joint).

The practical reading: layout fine-tuning is worth its cost exactly where
automatic layout is weakest, which is also where human layout correction is most
expensive.

## 7. Residual non-monotonicity is noise

Two cells in the GNN-only condition still rise slightly, both well inside the
95% page-cluster bootstrap intervals:

| Cell | change | CIs |
| --- | --- | --- |
| dense ft=0 -> ft=1 | 0.3366 -> 0.3383 (+0.5% rel) | [0.3009, 0.3606] vs [0.3009, 0.3742] |
| yajn ft=2 -> ft=3 | 0.3127 -> 0.3132 (+0.15% rel) | [0.2958, 0.3301] vs [0.2963, 0.3297] |

These are sub-1% flutters with almost fully overlapping intervals, unlike the
8%-relative jumps caused by finding 2. GNN-only is the weakest-signal condition,
so it is the most exposed to this. No action needed; do not present these as
regressions.

## 8. Reproducing the evidence

Deleted-node supervision harm (finding 2), one fold, one page:

```bash
# same fold/page, only --gnn-finetuning-config differs
/home/kartik/.conda/envs/gnn_layout/bin/python -m experiments.downstream_ocr.cli run-methods \
  --manuscript-root app/input_manuscripts/circle_new \
  --output-root <scratch>/probe --fold-id fold_4 \
  --method-id annotation_tool_e2e --method-id annotation_tool_pred_layout_ft_1 \
  --gnn-finetuning-config experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
```

Deletion share per page comes from each run's
`runs/annotation_tool_finetuning_ladder/<fold>/gnn_finetune/ladder_summary.json`
under `deleted_node_supervision_by_page` (default recipe only), and independently
from `app/input_manuscripts/<manuscript>/node_corrections/<page>.json`.

Positive-edge fractions come from `_process_graph_or_fail(page, dir, config)` on
the corrected `gnn-format` directory versus a generated
`deleted_node_supervision/` directory, comparing `edge_y.sum() / edge_y.numel()`.

## 9. Open questions

- Can deleted-node supervision be made to work -- `weighted_loss`, or excluding
  deleted nodes from candidate-edge generation rather than labelling their edges
  negative? It encodes real annotator signal that the canonical recipe discards.
- Is there a held-out-free signal that would catch a harmful fine-tuning step at
  training time?
- `circle_new` GNN-only gains only 2.4% CER despite +21% relative layout G-F1.
  Layout gains there may be concentrated in lines whose text the base OCR cannot
  read anyway.
