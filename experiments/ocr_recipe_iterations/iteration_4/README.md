# Iteration 4: on top of `improved_recipe_3`

Protocol: `../README.md` (iteration 2's, with `improved_recipe_3` as base and reference;
the 3x time limit relative to it). Outputs: `app/tests/logs/recipe_iterations/iteration_4/`.
Run on GPUs 0 and 1 (GPU 2 belongs to another user).

`control` (= `improved_recipe_3`) has exactly the configuration of iteration 3's `lr04`,
so its three seeds and its guard are reused: `iteration_4/control*` link to
`iteration_3/lr04*`, and `iteration_4/base` to `iteration_2/base`.

## Where the error is (before this iteration)

On Figure 3's folds (`dvadasha`, Experiment B, human test layout) recipe 3 goes from 0.103
Page CER untuned to 0.090, 0.086, 0.081, 0.077, 0.072 at 1, 2, 3, 4, 8 pages. At 8 pages,
88% of the remaining character errors are in long lines whose own error is moderate
(about 6.6%): dropped viramas and anusvaras and confusions of similar letters (य/प, व/ब/च).
Short lines (folio numbers, `M-2148` markers) carry 9%. So the curve is set by general
glyph accuracy on ordinary lines, which every corrected page should improve a little.

**Inside a page step** (`diagnose.py curve`): recipe 3 was replayed on folds 1 and 3 for 8
steps, with held-out Page CER measured on pages 17-24 of the fold's training list (never
that fold's test pages, never trained on in the first 8 steps; the verifier's test pages
were not used). At every step, alternatives for that step only were scored (the next step
starts from recipe 3's own checkpoint). Mean over the 16 (fold, step) cells, change from
the checkpoint recipe 3 keeps:

| Model served after the step | Change | Lower in |
| --- | ---: | ---: |
| kept checkpoint (`best_norm_ED`), 75% of the update (recipe 3) | 0 | - |
| last iterate (iteration 180), 75% | -0.0002 | 10/16 (worst +0.0095) |
| mean of the iterates of the second half (95-180), 75% | -0.0009 | 12/16 (worst +0.0012) |
| mean of the second half, 100% | +0.0031 | 0/16 |
| kept checkpoint, 50% of the update | **-0.0017** | 12/16 |
| kept checkpoint, 60% | -0.0014 | 13/16 |
| kept checkpoint, 90% / 100% | +0.0029 / +0.0055 | 0/16 |

Three things follow.

1. *The kept checkpoint is a noisy draw.* Each step trains on ~22 lines until it
   transcribes them perfectly (CTC loss ~0.01, typically at iteration 50-140), and
   `best_norm_ED`, scored on those same lines, keeps the first iterate that does. Every
   iterate after that scores the same on the training lines, but their held-out error is
   not the same: at a constant learning rate and batch size 1, iterates 20 iterations
   apart differ by up to 0.010 Page CER (fold 1, step 4: 0.0759 at iteration 140, 0.0854
   at 180). This is the noise ball of constant-step SGD. The noise during training helps
   (iteration 3: four lines per step, i.e. less noise, was worse; a larger learning rate
   was better), but the noise in the endpoint does not. Averaging the iterates of the
   second half (stochastic weight averaging) removes most of it: better on average and
   never much worse. It also explains why more iterations stopped helping in iteration 3
   (`iter240`): the selection rule stops at the first perfect iterate, so extra iterations
   were mostly never used.
2. *The served model and the training chain want different shrinkage.* Keeping 50-60% of
   the newest update is better for the next predictions at 7 of 8 steps (step 8: -0.0039),
   yet iteration 3's `ret060`, which keeps 60% in the chain itself, gained only at early
   depths: shrinking the chain slows what later steps build on. The two can be decoupled at
   no cost: training continues from the 75% checkpoint, predictions use the parent plus 50%
   of the newest update. (The same split as fast and slow weights in Lookahead or EMA
   training, and as WiSE-FT's interpolation coefficient chosen for the deployed model.) The
   newest update rests on one page; older updates have been re-fitted by later steps and
   their history replay, which is why less of the newest one should be trusted.
3. *Not the cause:* the untuned model's BatchNorm statistics. Re-estimating them on the
   manuscript's own lines (`diagnose.py bn`; labels unused, 1, 4 or 8 pages; the
   unsupervised re-fit of the spline partition that BatchNorm performs) made held-out error
   worse on both folds (0.0949 to 0.102 on fold 1; 0.096 mixed half-and-half with the
   original statistics). The layers after each BatchNorm are fitted to the original
   partition; moving its boundaries without refitting them costs more than it gains. Not a
   candidate.

Decoding (`diagnose.py tta`): a blank penalty (deletions outnumber insertions ~2:1) made
the untuned model worse at every strength tried (+0.0003 to +0.0015). Averaging the CTC
posteriors over five copies shifted vertically by -2 to +2 pixels lowered the untuned
model's error by 0.0021 (fold 1). That is an inference-time gain the untuned model gets as
much as a fine-tuned one, so it is not data efficiency and not a recipe candidate; it is
recorded under Results for a separate decision.

## Candidates (written before any of their results)

| Variant | Change | Why |
| --- | --- | --- |
| `serve050` | predictions use the parent plus 50% of the newest update; training continues from the 75% checkpoint as in recipe 3 | diagnosis 2 (-0.0017 per step, 12/16); no extra training |
| `serve060` | the same with 60% | diagnosis 2 (-0.0014, 13/16) |
| `swa` | the step's result is the mean of the iterates every 5 iterations over the second half (95-180), instead of `best_norm_ED` | diagnosis 1 (-0.0009, 12/16, worst +0.0012) |
| `swa_serve050` | `swa` and `serve050` | the two act on different things (endpoint noise; served shrinkage) |
| `swa_i360` | `swa` with 360 iterations (mean over 185-360) | held-out error was still falling at 180 on some steps; a longer tail averages more noise. In production the averaged run needs no validation passes, which take most of a step's time now, so 360 iterations cost about what 180 do |
| `lr06` | lr 0.6 | iteration 3's trend (0.2 to 0.4 helped at every depth); more training noise, the kind that helps |

Knobs added to `run.py` for this iteration: `serve_retention` (the served model's share of
the newest update; the chain keeps `update_retention`), `average_from` (the step's result
is the mean of the iterates at the validation checks, every 5 iterations, from that
fraction of `num_iter` on). Both are applied in `run.py`'s process only; no production
file changes until a candidate is accepted.

## Results

**Screening** (one seed; Experiment B folds, `dvadasha`; change in pooled Page CER from
`control` = `improved_recipe_3` (its three seeds averaged) at 1, 2, 3, 4, 8 pages; training
time per step relative to control). Better at every depth: `swa_serve050` and `serve050`.

| Variant | d1 | d2 | d3 | d4 | d8 | mean | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swa_serve050` | -0.0044 | -0.0033 | -0.0018 | -0.0005 | -0.0026 | -0.0025 | 1.02x |
| `serve050` | -0.0018 | -0.0018 | -0.0010 | -0.0011 | -0.0016 | -0.0015 | 1.08x |
| `serve060` | -0.0030 | -0.0001 | +0.0001 | +0.0002 | -0.0017 | -0.0009 | 1.01x |
| `swa` | -0.0006 | -0.0012 | +0.0006 | +0.0005 | -0.0011 | -0.0004 | 1.09x |
| `lr06` | +0.0017 | +0.0001 | +0.0017 | -0.0004 | +0.0003 | +0.0007 | 1.03x |
| `swa_i360` | -0.0028 | -0.0033 | -0.0010 | -0.0007 | -0.0019 | -0.0019 | 1.83x |

Averaging over iterations 95-180 barely helps the curve, but averaging over a longer tail
does (`swa_i360`), and serving half of the newest update adds to averaging (`swa_serve050`
against `swa`). A larger learning rate no longer helps (`lr06`), so iteration 3's direction
has run out. Finalists: `swa_serve050`, `serve050`, `swa_i360`.

**Screening, round 2** (added after round 1, along the two directions that helped, before
any of its results): `swa_i360_serve050`, `swa_i360` with `serve050`. Better at every
depth: -0.0030, -0.0024, -0.0024, -0.0021, -0.0037 (mean -0.0027; 1.23x measured, with
twice the iterations). Finalist.

**Finalists** (seeds 1111, 2222, 3333 averaged; same columns; gate = paired page-clustered
bootstrap of the seed-averaged change over all depths, 95% interval):

| Variant | d1 | d2 | d3 | d4 | d8 | mean | gate | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `swa_i360_serve050` | -0.0037 | -0.0034 | -0.0025 | -0.0016 | -0.0031 | **-0.0029** | [-0.0038, -0.0020] | 1.61x |
| `swa_serve050` | -0.0034 | -0.0027 | -0.0016 | -0.0010 | -0.0033 | -0.0024 | [-0.0033, -0.0015] | 0.98x |
| `serve050` | -0.0032 | -0.0027 | -0.0012 | -0.0008 | -0.0027 | -0.0021 | [-0.0030, -0.0014] | 0.93x |
| `swa_i360` | -0.0027 | -0.0031 | -0.0009 | -0.0011 | -0.0013 | -0.0018 | [-0.0025, -0.0011] | 1.82x |

**Guard** (five manuscripts, 1-3 pages, seed 1111; pooled change from control; worst
manuscript relative to its untuned model):

| Variant | d1 | d2 | d3 | worst vs untuned |
| --- | ---: | ---: | ---: | ---: |
| `swa_i360_serve050` | -0.0019 | -0.0026 | -0.0028 | -0.0157 |
| `swa_serve050` | -0.0004 | -0.0007 | -0.0013 | -0.0115 |
| `serve050` | -0.0001 | -0.0006 | -0.0009 | -0.0153 |
| `swa_i360` | **-0.0052** | **-0.0031** | **-0.0024** | -0.0128 |

All four pass every criterion. Per manuscript, `swa_i360` is lower than control on all
five at 1 and 2 pages (only `dvadasha` at 3 pages is +0.0002). Every variant that serves
half of the newest update is worse than control on `moderate_layout` at 1 page (+0.011 to
+0.012; still 0.10 below untuned) and recovers by 3 pages (-0.002): that manuscript is the
furthest from the base model, so its first update is large and mostly right, and halving
it costs. `mahavakyartha` and `circular_layout` gain the most from serving half
(`swa_i360_serve050`: -0.004 to -0.009).

**Accepted: `swa_i360_serve050` = `improved_recipe_4`** (largest seed-averaged gain among
finalists passing all criteria, the rule fixed before the results; the user confirmed the
rule over choosing `swa_i360` for its guard). Each page step trains 360 iterations; its
result is the mean of the iterates at every 5th iteration from 185 to 360; the chain keeps
75% of that update (as in recipe 3) and predictions use the parent plus 50% of it.

`OCR_RECIPE_REVISIONS["improved_recipe_4"]` adds `num_iter: 360`,
`sibling_checkpoint_strategy: "iterate_average"` and `serve_retention: 0.5` to recipe 3,
with the mechanism in `app/recognition/train.py` (`IterateAverage`, saved as
`iterate_average.pth`) and `app/recognition/active_learning.py` (`served_update.pth`,
`FineTuneRunResult.served_checkpoint`); the harness (`experiments/downstream_ocr/runners.py`)
continues each ladder from the chain checkpoint and predicts with the served one. The GUI
default is unchanged. The GUI runtime does not yet use the served checkpoint; that wiring
is `gui_served_checkpoint.patch` in this directory, for review (the user asked that only
the opt-in part be applied). (Applied on 2026-10-28, when the user made `improved_recipe_6` the GUI default; see `PRODUCTION.md`, "OCR runtime recipe".)

Harness equivalence smoke (`app/tests/logs/_smoke_improved4_dvadasha_ext24_fold1`): 0.0759
Page CER on fold 1 at 1 page (untuned 0.0970), against 0.0790, 0.0772, 0.0781 for `run.py`'s
three seeds; the step kept `iterate_average.pth` and predicted from `served_update.pth`.
(Earlier recipes' smokes differed from `run.py` by as much: recipe 3, 0.0827 against
0.0807-0.0818.) Paper runs launched 2026-10-27 16:57, both on GPU 0 as for recipe 1, so
that GPU 1 can take iteration 5's search jobs (which never share a GPU with paper runs);
GPU 2 was another user's.

**Paper runs** (finished 2026-10-27 23:34, both exit 0; bundle
`results/oct2026_improved_recipe_4/`, outputs re-rendered): on Figure 3's folds recipe 4
minus recipe 3, perfect layout, at 1, 2, 3, 4, 8, 16, 24 pages: -0.0051, -0.0032, -0.0034,
-0.0020, -0.0025, -0.0018, -0.0017 (0.0859 at 1 page, 0.0591 at 24); predicted layout
-0.0052, -0.0031, -0.0031, -0.0022, -0.0023, -0.0016, -0.0016. Figure 3's five curves are
ordered at every depth. Experiment A (5 manuscripts, 1-3 pages, perfect layout) is better
everywhere except `moderate_layout` at 1 page (+0.0161), the cost of serving half the
update that the guard had shown (+0.011).

**Side measurement, not a recipe change** (`diagnose.py tta_depth`; the verifier's test
slots of the Figure 3 folds): averaging the CTC posteriors over vertically shifted copies
of each line lowers Page CER by 0.0014 (shifts +-1 px) and 0.0029 (+-1, +-2 px; 5/5 folds)
for the untuned model, and by 0.0006 and 0.0011 (11/15 fold-seed slots) for recipe 3 at 8
pages, at 3x and 5x recognition time. It helps the untuned model at least as much, so it is
not data efficiency; it is left to the user as an inference option.
