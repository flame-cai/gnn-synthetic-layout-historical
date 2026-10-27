# Why one corrected page made OCR worse, and the fix (`improved_recipe_1`)

Investigation of 2026-10-26, run with an LLM (Claude Code) proposing and diagnosing and
the experiment harness's own evaluator as the verifier. It is independent of the October
2026 run: it reads that run's `folds.json` files and the experiment harness, and changes
neither. The fix it found is `improved_recipe_1`
(`app/recognition/active_learning_recipe.py`), which the October run was then repeated
with (`experiments/downstream_ocr/OCTOBER_2026_RUN.md`, "Improved recipe").

## The problem

In the October run, fine-tuning the recogniser on one corrected page raised Page CER on
the two low-error manuscripts, even with human layout on every test page:
`mahavakyartha` 0.124 to 0.130 (worse in all 5 folds), `dvadasha_mahavakyartha_vicara`
worse in 3 of 5 folds. The same recipe cut Page CER by 6 to 10 points on
`moderate_layout`, where the recipe had been tuned (`app/tests/eval_dataset` is its pages).

## Diagnosis

- Character-level diffs of the 1-page model against the base model: it learns the
  manuscript's conventions (on `dvadasha`, 169 fewer `।`-for-`|` substitution errors)
  but loses general glyph accuracy (55 more dropped viramas, doubled consonants, a stray
  Latin `r` learnt from folio-marker lines). On a low-error manuscript the loss wins.
- Why it over-fits: step 1 trains on the page's ~10 lines alone (history replay starts at
  step 2), batch size 1, 60 iterations at lr 0.2; the kept checkpoint is `best_norm_ED`
  on a "validation" set that is the same 10 lines (`validation_ratio 0.0`), and the
  ResNet's 32 BatchNorm layers re-estimate their running statistics from that one page at
  batch size 1.

## Variants and results

`run.py` replays the harness's OCR-only, human-layout ladder with one training choice
changed at a time (patched into the process; no file outside this directory changes).
Change in micro Page CER from the untuned model at 1 page, all 5 folds per manuscript
(negative is better):

| Variant | mahavakyartha | dvadasha | moderate | dense | circular |
| --- | ---: | ---: | ---: | ---: | ---: |
| control (current recipe) | +0.0052 | -0.0020 | -0.0727 | -0.0160 | -0.0163 |
| anchor20 (20 replay lines from `vadakautuhala`) | +0.0021 | +0.0006 | -0.0624 | +0.0003 | -0.0112 |
| freeze_bn | -0.0036 | -0.0015 | -0.0795 | -0.0005 | -0.0112 |
| freeze_bn_anchor20 | -0.0021 | +0.0020 | -0.0565 | -0.0024 | +0.0000 |
| last (last iterate, not best_norm_ED) | +0.0078 | -0.0022 | -0.0746 | -0.0154 | -0.0176 |
| wise050 (keep 50% of each update) | +0.0002 | -0.0068 | -0.0552 | -0.0170 | -0.0197 |
| wise075 (keep 75%) | +0.0009 | -0.0063 | -0.0705 | -0.0193 | -0.0242 |
| freeze_cnn (feature extractor fixed) | -0.0067 | -0.0063 | -0.0241 | -0.0105 | -0.0192 |
| **freeze_bn_wise075** | **-0.0064** | **-0.0091** | **-0.0788** | -0.0075 | **-0.0319** |

(`freeze_bn_affine` and `freeze_bn_lr01` were run on the two low-error manuscripts only
and were not better than `freeze_bn`.) `freeze_bn_wise075`, against the current recipe,
through more pages (`summarize.py --depth 1 2 3`, `significance.py`):

- 1-3 pages, all five manuscripts pooled: a further -0.0065, -0.0083, -0.0073 Page CER
  (paired page-clustered bootstrap, 10,000 resamples, p < 0.0001 each). Better on every
  manuscript and depth except `dense_layout` at 1 page (+0.0097; tied by 2-3 pages).
- Experiment B's 24-page folds (`dvadasha`, all 5 folds, 35 slots), 1, 2, 3, 4, 8 pages:
  -0.0084, -0.0065, -0.0080, -0.0079, -0.0048 (p <= 0.0002).
- It never leaves a manuscript worse than the untuned model.

## Caveats

- Training noise: two runs of the same recipe differ by up to 0.004-0.005 Page CER on one
  manuscript (GPU nondeterminism; `significance.py` part 2). The pooled differences are
  several times the pooled noise; single-manuscript differences under ~0.005 are not
  established.
- Selection: the recipe was chosen on the folds it is reported on. Leave-one-manuscript-out
  (choose on four manuscripts, score the fifth) picks `freeze_bn_wise075` every time; it
  beats the current recipe on 4 of 5 held-out manuscripts (not `dense_layout`).
- One training run per variant and fold; no multi-seed confirmation was run.

## Files

- `../run.py` (shared by all iterations): one variant on one manuscript; `--depths`, `--folds`, `--folds-file`, `--tag`.
- `../worker.sh`: queue worker (lock-protected `queue.txt`, retries a failed job once).
- `../summarize.py`: the table above, at any depth. `../significance.py`: bootstrap and noise.
- Outputs: `app/tests/logs/ft1_investigation/<variant>/<manuscript>[__tag]/<fold>/depth_<n>/`
  (`per_page.csv`, `summary.json`, predictions). Checkpoints deleted after the
  investigation (2026-10-26) to save space; rerunning a variant retrains it.
