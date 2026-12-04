# Evaluation Metrics: PAGE-XML vs PAGE-XML

This document defines the metrics that score a predicted PAGE-XML file against
a ground-truth PAGE-XML file for the same page. It covers four
families of metric:

| Metric | Reads | Ignores | Direction |
| --- | --- | --- | --- |
| TextEdit (OmniDocBench v1.5 `simple_match`) | `TextLine/TextEquiv/Unicode` | geometry, line order, regions | lower is better |
| Devanagari-relaxed TextEdit | `TextLine/TextEquiv/Unicode` | geometry, line order, regions | lower is better |
| Page CER | `TextLine/TextEquiv/Unicode` + line polygon centroids (for reading order) | regions | lower is better |
| Layout: object P/R/G-F1 at IoU 0.50 and 0.75, pixel P/R/F1 | `TextLine/Coords` | text | higher is better |

These are the metrics reported in the paper *"Impact of Iterative Fine-Tuning
on Transcription Accuracy in Complex Historical Sanskrit Manuscripts"* and used
to score the multi-modal LLM baselines shipped in
[`dataset_release/`](./dataset_release/DATASET.md).

## Where The Code Lives

The reference implementation behind the paper's numbers is
`experiments/downstream_ocr/` in the git tag
[`eccv2026-paper`](https://github.com/flame-cai/gnn-synthetic-layout-historical/tree/eccv2026-paper)
(check the tag out and run from the repository root, so that
`experiments.downstream_ocr` is importable). Its main modules:

| Path under `experiments/downstream_ocr/` (tag `eccv2026-paper`) | Role |
| --- | --- |
| `pagexml.py` | PAGE-XML loader: `load_pagexml()` returns a `PageXmlPage` of `TextLine`s (polygon, text, ids), with optional geometry repair |
| `text.py` | NFC + whitespace normalization and Levenshtein distance |
| `metrics.py` | Per-page `evaluate_page()`, aggregate `evaluate_pages()`, Page CER, object and pixel layout metrics |
| `dataset/pagexml2pagexml_dataset.py` | TextEdit adapter: PAGE-XML → OmniDocBench items, `evaluate_pagexml_pairs()` |
| `devanagari_textedit.py` | Devanagari-relaxed TextEdit |
| `omnidocbench_v1_5/` | Minimal vendored OmniDocBench v1.5 source (Apache-2.0); see its `NOTICE.md` and `UPSTREAM.json` |
| `tests/test_pagexml_textedit.py` | Unit tests for both TextEdit metrics |

New evaluations run on the method-agnostic benchmark `manuscript_benchmark`, a
separate repository (release planned, checked out beside this one as
`../manuscript_benchmark`). It carries its own copy of TextEdit,
Devanagari-relaxed TextEdit and Page CER, copied unchanged from this code and
checked for equivalence (identical per-page values on 250 prediction pairs).

## Input Contract

- PAGE-XML 2013-07-15 (`http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15`).
  The geometric loader is namespace-agnostic; the TextEdit file parser expects
  this namespace.
- Ground truth and prediction must share `imageWidth` and `imageHeight`.
  `evaluate_page()` raises `ValueError` otherwise; there is no rescaling.
- Lines are read from every `TextRegion/TextLine`. Region membership does not
  affect any metric.
- One transcription per line: the direct `TextEquiv` with `index="0"`,
  otherwise the smallest numeric `index`, otherwise the first in document
  order. Lines whose text is missing or whitespace-only are dropped from both
  TextEdit metrics (for ground truth and prediction alike). The file-based
  path logs each one it drops.

### Loading policy

`load_pagexml()` options decide what happens to bad geometry:

| Option | Effect |
| --- | --- |
| `strict=True` (default) | A `TextLine` without `Coords` raises |
| `strict=False` | A `TextLine` without `Coords` is skipped |
| `allow_empty_geometry=True` | A `TextLine` without `Coords` is kept with empty geometry. Use this for text-only predictions such as `sarvam_e2e` |
| `repair_geometry=True` | An invalid polygon (e.g. self-intersecting) is rasterized as a filled contour on the page grid and its valid foreground contours are re-extracted |

The paper's numbers load both ground truth and predictions with
`repair_geometry=True`. That matters for the released
dataset: 132 of its 882 ground-truth polygons self-intersect (DATASET.md,
section 5.5). Report which repair policy you used. Text metrics are unaffected
by repair, because they read only `TextEquiv/Unicode`.

## Metric Definitions

### TextEdit (upstream-compatible)

An unordered, one-to-one line-matching edit distance, computed through the
vendored OmniDocBench v1.5 code (branch `v1_5`, commit
`59b103c4b47d3a01fada83491585d6512a40c0bc`).

1. Each non-empty `TextLine` becomes one atomic text item. Coordinates,
   baselines, XML order, reading order, region membership and IDs are ignored.
2. Each line is normalized with the official `textblock2unicode` and
   `clean_string`. `clean_string` keeps only Python `\w` characters and CJK.
   **On Devanagari it removes vowel signs, virama, anusvara, visarga and
   danda**: `श्रीगणेशाय नमः ।` normalizes to `शरगणशयनम`.
3. A pairwise cost matrix of normalized edit distances
   (`Levenshtein / max(len_gt, len_pred)`) is solved with Hungarian
   assignment (`simple_match`). Unmatched ground-truth lines count as full
   deletions. Unmatched predicted lines are concatenated into one insertion
   record.
4. Per page, `textedit = Σ edits / Σ max(len_gt, len_pred)` over that page's
   match records.

Aggregates, exactly as the official `call_Edit_dist` reports them:

| Field | Definition |
| --- | --- |
| `ALL_page_avg` → `mean_textedit`, `textedit_all_page_avg` | **Primary.** Unweighted mean of per-page ratios |
| `edit_whole` → `micro_textedit`, `textedit_edit_whole` | Pooled: Σ edits / Σ max-lengths over all pages |
| `edit_sample_avg` → `textedit_edit_sample_avg` | Mean of per-match-record ratios |

This metric uses PAGE TextLine granularity. It is not the paragraph-level
OmniDocBench leaderboard score. The vendored code changes one diagnostic-only
upstream bug and no part of the calculation (`omnidocbench_v1_5/NOTICE.md`).

### Devanagari-relaxed TextEdit

This uses the same unordered, one-to-one line matching with a normalization
that keeps Devanagari intact:

- NFC, then keep every Unicode letter (`L*`), combining mark (`M*`) and number
  (`N*`), plus danda `।`, double danda `॥` and the abbreviation sign `॰`.
- Whitespace, ZWJ/ZWNJ and other format controls, symbols, and all other
  punctuation are dropped.
- Lines that are empty after normalization are skipped on both sides.
- Matching is Hungarian on `Levenshtein / max(len)`. Unmatched ground-truth
  lines are deletions, and unmatched predictions are concatenated into one
  insertion record.

The primary field is `devanagari_textedit_all_page_avg` (aggregate
`mean_devanagari_textedit`), the unweighted mean of per-page ratios. The
pooled `micro_devanagari_textedit` and `devanagari_textedit_edit_sample_avg`
are reported alongside it. This metric adds to the upstream TextEdit and does
not replace it. Both are always reported.

### Page CER

This is an ordered, page-level character error rate.

1. Order lines geometrically by polygon centroid: top to bottom (`y`), then
   left to right (`x`), then by line id.
2. Normalize each line with NFC and collapse whitespace runs to one space.
   Lines that are empty after normalization are dropped.
3. Join the lines with single spaces, separately for ground truth and
   prediction.
4. `page_cer = Levenshtein(gt_text, pred_text) / len(gt_text)`. This is `0.0`
   when the ground truth has no text, and it can exceed `1.0` when the
   prediction is much longer than the ground truth.

No characters are stripped beyond whitespace, so matras, virama, danda and
punctuation all count. Because ordering uses geometry, Page CER also penalizes
line segmentation that breaks the reading order. Predictions without geometry
can pass `page_cer_predicted_lines_in_output_order=True` to keep the
prediction's XML line order instead. The harness does this for `sarvam_e2e`.
The ground truth is still ordered geometrically.

The metric is the same for every method. What the paper's harness feeds it
for the off-the-shelf VLMs is normalized first: it removes the whitespace
inside each VLM line before scoring (`vlm_cache.normalize_vlm_line_text`),
because the VLMs divide words while the ground truth writes them together; see
`experiments/downstream_ocr/OCTOBER_2026_RUN.md`, step 3.1, in the tag
`eccv2026-paper`.

Aggregates: `micro_page_cer` (Σ distances / Σ ground-truth characters, the
headline figure), `mean_page_cer` and `median_page_cer`.

### Layout metrics

These compare `TextLine/Coords` polygons and ignore text.

**Object precision, recall and G-F1 at IoU 0.50 and 0.75.** A dense IoU
matrix is computed between every ground-truth and predicted polygon with
Shapely (an STRtree prunes non-overlapping pairs). At each threshold, pairs
with `IoU ≥ threshold` form a bipartite graph. A one-to-one matching takes the
maximum number of pairs, and among those the largest total IoU (NetworkX
`max_weight_matching` with `maxcardinality=True`). Each matched pair is a TP,
every unmatched prediction is an FP, and every unmatched ground-truth line is
an FN:

- `object_precision_t = TP / (TP + FP)`
- `object_recall_t = TP / (TP + FN)`
- `object_g_f1_t = 2TP / (2TP + FP + FN)`

**Pixel precision, recall and F1.** All ground-truth polygons, and separately
all predicted polygons, are rasterized as filled masks on the page grid.
Overlapping lines merge into one mask, so this measures region coverage, not
instance separation. TP, FP and FN are counted per pixel, and P/R/F1 use the
same formulas as above.

Aggregates pool the counts across pages (micro): `tp_50`, `fp_50`, `fn_50` →
`object_*_50`, likewise for `_75`, and `pixel_tp/fp/fn` → `pixel_*`.

Two cautions for the released dataset. The ground-truth polygons are
machine-generated from the human baseline plus the CRAFT heatmap, so a
prediction that hugs the ink more tightly than that generator scores worse,
not better (DATASET.md, section 5.5). Some methods return no geometry; for
those the layout metrics are not computed (`None`), rather than zero.

## Aggregation And Failed Predictions

Every page yields one record with its identifiers, the numbers of
ground-truth and predicted lines, and the fields of each metric. Aggregates
pool these records as described under each metric above. Records without
layout or Page CER fields (for methods that return no geometry) are excluded
from those aggregates only.

Failed predictions must stay in the record set: a page whose prediction
failed (an API timeout or error, an empty response, unparsable output, an
adapter error) scores as an empty prediction. Dropping failed pages instead
would silently change the denominator.

When aggregating over the released dataset's folds, note that they are
overlapping random draws rather than partitioned k-folds. Resample by
`(manuscript_id, page_id)` cluster for confidence intervals (DATASET.md,
section 8).

For every reported TextEdit number, record the upstream commit, normalization,
line-selection and empty-line policies, matcher and aggregation field; the
reference implementation returns these as JSON.

## License

TextEdit uses the `simple_match` matcher and normalization of
[OmniDocBench](https://github.com/opendatalab/OmniDocBench) v1.5 (commit
59b103c), under the Apache License 2.0. The vendored extraction in the tag
carries its `LICENSE` and `NOTICE.md`.
