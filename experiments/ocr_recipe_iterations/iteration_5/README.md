# Iteration 5: on top of `improved_recipe_4`

Protocol: `../README.md` (as in iterations 2-4, with `improved_recipe_4` as base and
reference; the 3x time limit relative to it). Outputs:
`app/tests/logs/recipe_iterations/iteration_5/`. Search jobs on GPU 1 while recipe 4's paper
runs use GPU 0, then on both.

`control` (= `improved_recipe_4`) has exactly the configuration of iteration 4's
`swa_i360_serve050`; `run.py` now reaches it through the production code
(`sibling_checkpoint_strategy="iterate_average"`, `serve_retention`) instead of iteration
4's patches. Its three seeds and its guard are reused (`iteration_5/control*` link to
`iteration_4/swa_i360_serve050*`) once `control_equiv` (the same run through the production
path, fold 1, depths 1-2) reproduces them.

## Where the error is (before this iteration)

Recipe 4 on Figure 3's folds: 0.103 untuned, then 0.0866, 0.0826, 0.0783, 0.0739, 0.0676
at 1, 2, 3, 4, 8 pages (recipe 3: 0.0897, 0.0858, 0.0810, 0.0767, 0.0720).

The diagnosis below combines measurements made for this iteration with four independent
reviews of the recipe (written briefs to separate agents with different expertise:
optimisation and weight-space geometry; domain adaptation and semi-supervised learning;
handwriting-recognition training and data; continual and few-shot learning). Each claim
below was checked against the code or the logs.

1. *No geometric augmentation has ever been tested.* Iteration 2's `aug`
   (`background_plus_rotation`) never rotated a line: the foreground mask (pixels more than
   2 grey levels from the border median) covers ~70% of every crop because of the paper
   texture, so `_choose_safe_rotation_angle` finds no angle that keeps the box inside the
   crop and returns 0 (checked on fold 1's crops: 0.0 for every line). Its "10 variants" were
   near-copies. Meanwhile the model is sensitive to small geometric changes: averaging its
   outputs over vertical shifts of 1-2 px lowered Page CER by 0.001-0.003 (iteration 4). And
   each step fits its ~23 lines by iteration 50-140 of 360, so the averaged tail (185-360)
   sees the same perfectly fitted lines again and again (CTC loss ~2e-4 per character):
   fresh, label-preserving variants would keep the gradients informative exactly where the
   average is taken.
2. *Each step first damages, then repairs.* In iteration 4's curves (lr 0.4), held-out
   Page CER at iteration 20 is above the parent's in 14 of 16 (fold, step) cells (mean
   +0.014, up to +0.039), and still above at iteration 40 in 12 of 16; steps beat their parent
   only after 60-100 iterations. Early on, 60-70% of the convolution and LSTM gradient
   coordinates exceed Adadelta's sqrt(eps), so the first updates are sign-like across most of
   the network (the CNN, whose weights are smallest, moves most: 2.8% vs 1.9% for the BiLSTM),
   while BatchNorm statistics are frozen: the first iterations move the ResNet's spline
   partition before the sequence model has adapted to anything. Damage in directions the
   training lines do not constrain is never repaired and stays in the update; this is one
   reason the best served share is ~0.5.
3. *Replay covers little of what has been corrected.* Each step replays 10 sampled lines:
   26% of the history at 4 pages, 11% at 8, 3% at 24. Replaying everything helped at 8 pages
   in iterations 2 and 3 (-0.0044, -0.0024) but was 5-7x slower. That cost was the validation
   pass over all training lines every 5 iterations, which recipe 4 no longer uses for
   anything but the hook that feeds the iterate average (`best_norm_ED` is unused). With the
   pass skipped, replaying all history costs less than recipe 4 does now.
4. *Not promising:* training on the model's own transcriptions of uncorrected pages. On the
   held-out pages the base model's confidence barely ranks its lines by error: the most
   confident 10/30/50% of long lines have CER 7.1/7.4/7.3% against 8.7% overall (Spearman
   0.41). Its errors are confident deletions of small diacritics, which no confidence filter
   removes, so pseudo-labels would re-teach the dominant error. (The blank penalty already
   failed for the same reason.) Also not promising: weighting the loss per character.
   Short lines are 14% of the lines and 1.3% of the characters, but they carry 9% of the
   errors at 4-5x the CER of long lines. The existing `cer_weighted` oversampling only
   replicates lines above 33% CER, i.e. the short ones.

## Candidates, round 1 (written before any of their results)

All of them skip the validation pass (`noval`; the checks still feed the iterate average,
the training loader has its own random generator and the model no dropout, so this alone
should change nothing but time); `noval` alone is screened as their reference.

| Variant | Change | Why |
| --- | --- | --- |
| `noval` | no validation pass at the checks | time; the reference for the others |
| `geo` | online affine augmentation of each training line with probability 0.5: vertical shift up to 3% of the crop height, vertical scale 0.92-1.04, horizontal scale 0.90-1.10 (crop widened, nothing cut off), shear up to 0.10; background filled with the crop's border median | diagnosis 1 |
| `warmup40` | lr rises linearly from 0 to 0.4 over the first 40 iterations | diagnosis 2: smaller uninformed early displacement |
| `cnn_delay` | the ResNet's lr is 0 for 30 iterations and reaches 0.4 at iteration 90; BiLSTM and head at 0.4 throughout | diagnosis 2: the sequence model adapts before the spline partition moves (the LP-FT idea), the ResNet still trains for 330 iterations (unlike iteration 1's `freeze_cnn`, which cost `moderate_layout`) |
| `anchor_decay` | after every update, theta <- theta - (theta - theta_parent)/150 | diagnosis 2: a decoupled L2-SP pull to the parent; directions the lines support are re-fitted every iteration, unsupported ones (early damage, drift) decay |
| `replay_all` | replay every corrected line; the newest page's lines are replicated to about half of the draws | diagnosis 3; identical to `noval` at 1 page (no history) |
| `ctc_ls` | CTC + 0.01 x per-frame cross-entropy to the uniform distribution (label smoothing for CTC) | in the fitted tail the loss only sharpens logits on memorised lines; smoothing holds each frame's top probability near 0.997 so the tail's updates do not go into confidence |

Round 2 is reserved for serving-side candidates from `diagnose.py curve` (separate served
shares for the ResNet and the sequence model, longer averaging windows, averaging across
steps; running now) and for combinations of round-1 candidates that beat control.

### Round 1 results (one seed; change in pooled Page CER from control's 3-seed mean)

| Variant | 1 | 2 | 3 | 4 | 8 | mean | every depth | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `geo` | -0.0039 | -0.0024 | -0.0016 | -0.0019 | -0.0016 | -0.0023 | yes | 0.26x |
| `replay_all` | -0.0012 | -0.0010 | -0.0015 | -0.0017 | -0.0034 | -0.0017 | yes | 0.26x |
| `noval` | +0.0009 | +0.0004 | +0.0008 | +0.0010 | -0.0000 | +0.0006 | no | 0.25x |
| `warmup40` | +0.0006 | -0.0001 | +0.0010 | +0.0006 | +0.0008 | +0.0006 | no | 0.25x |
| `anchor_decay` | +0.0031 | +0.0005 | +0.0016 | +0.0013 | +0.0001 | +0.0013 | no | 0.29x |
| `cnn_delay` | +0.0049 | +0.0027 | +0.0019 | +0.0018 | +0.0022 | +0.0027 | no | 0.24x |
| `ctc_ls` | +0.0021 | +0.0087 | +0.0100 | +0.0074 | +0.0022 | +0.0061 | no | 0.23x |

`control_equiv` (recipe 4 through the production path, seed 1111) is within the three seeds'
spread fold by fold (1 page, folds 1-4: 0.0782, 0.0817, 0.0892, 0.0930 against 0.0772-0.0790,
0.0779-0.0811, 0.0885-0.0920, 0.0912-0.0972) and its pooled change is 0.0000 at 1-3 pages,
so the linked iteration-4 runs are the reference.

Skipping the validation pass cuts a step to a quarter of recipe 4's time; `noval`'s +0.0006
is within one seed's noise (at 1 page `replay_all` trains exactly what `noval` trains, and the
two differ by 0.0021: GPU nondeterminism). The early damage of diagnosis 2 is real but not
what costs accuracy: slowing the start (`warmup40`, `cnn_delay`) or pulling towards the parent
(`anchor_decay`) changed nothing or made things worse. Label smoothing (`ctc_ls`) made every
depth worse, by up to 0.010 at 3 pages. Geometric variants of the lines
(`geo`) helped at every depth, most at 1 page; replaying everything (`replay_all`) helped more
the more history there is (-0.0034 at 8 pages).

`diagnose.py curve` (folds 1 and 3, 8 steps each, held-out pages 17-24 of the fold; change
against recipe 4's served model): other served shares (0.35, 0.65, 0.75), separate shares for
the ResNet and for the sequence model and head (best `cnn0.5_seq0.75`, -0.0001, lower in 8/16
cells) and other averaging windows (95-360, 185-540, 275-540: -0.0002 to +0.0001) change
nothing. Serving the average of the served models across steps (each step:
0.5 x previous average + 0.5 x this step's served model) lowered held-out Page CER by 0.0009
on average, in 11 of 16 cells, worst +0.0008. The model's confidence still barely ranks lines
by error after fine-tuning (top 25% / all lines CER at 8 pages: 5.5% / 6.3%), which keeps
pseudo-labels off the list.

## Candidates, round 2 (written before any of their results)

All build on `geo` + `replay_all` (no validation pass; every corrected line replayed, the
newest page about half the draws; half of the lines get a random affine).

| Variant | Change on top of `geo` + `replay_all` | Why |
| --- | --- | --- |
| `geo_replay` | nothing | the two round-1 winners act on different things (variety of the current lines; coverage of the history) and should add up |
| `geo_replay_ema` | serve the average of the served models across steps (0.5 / 0.5) | `diagnose.py`: -0.0009 in 11/16 cells; identical at 1 page |
| `geo2_replay` | stronger augmentation: probability 0.8, shift 4%, vertical scale 0.88-1.06, horizontal scale 0.85-1.15, shear 0.15 | `geo`'s strength was a first guess and helped most where there is least data; with p 0.5 half the draws are still the memorised copies |
| `geo_replay_i540` | 540 iterations, mean of iterates 185-540 | with fresh variants the tail is no longer the interpolation regime that made longer windows useless in `diagnose.py`; time stays well under 3x |

### Round 2 results (one seed; change from control's 3-seed mean)

| Variant | 1 | 2 | 3 | 4 | 8 | mean | every depth | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `geo2_replay` | -0.0041 | -0.0039 | -0.0030 | -0.0043 | -0.0067 | -0.0044 | yes | 0.31x |
| `geo_replay_i540` | -0.0030 | -0.0024 | -0.0019 | -0.0035 | -0.0050 | -0.0032 | yes | 0.37x |
| `geo_replay_ema` | -0.0030 | -0.0024 | -0.0031 | -0.0029 | -0.0048 | -0.0032 | yes | 0.28x |
| `geo_replay` | -0.0026 | -0.0030 | -0.0025 | -0.0022 | -0.0046 | -0.0030 | yes | 0.32x |
| `control_equiv` | +0.0003 | +0.0000 | +0.0004 | -0.0002 | -0.0001 | +0.0001 | no | 1.81x |

The two round-1 winners add up (`geo_replay` -0.0030 against -0.0023 and -0.0017 alone; most
at 8 pages, where `replay_all` acted), and the stronger augmentation adds more at every
depth (`geo2_replay`). Averaging the served models across steps (`geo_replay_ema`, within 0.0007
of `geo_replay` at every depth) and 540 iterations (`geo_replay_i540`) are within one seed's
noise of `geo_replay`. `control_equiv` finished all five folds within noise of control
(its time is not comparable: it ran with the validation pass on a GPU shared by five jobs).

## Candidates, round 3 (written before any of their results)

Written when round 2 had 3-4 of 5 folds: `geo2_replay` was ahead of `geo_replay` at every
depth (-0.0047, -0.0049, -0.0034, -0.0037, -0.0059 against -0.0026, -0.0030, -0.0032, -0.0019,
-0.0049), the served average across steps added nothing visible, and `geo2_replay` became the
base of round 3. Its finalist runs (seeds 2222 and 3333, guard) start at once; those of `geo`
and `replay_all` alone are deferred (both are part of it).

Two more reviews (written briefs, separate agents: HTR augmentation; optimisation regime)
measured:

- *What `geo` changed.* Most of its gain came from substitutions (consonant -39, danda -31,
  matra -13 errors on the test pages at 1 page); anusvara deletions fell by only 10. Of 265
  "dropped viramas", 259 precede a consonant: misread conjunct half-forms, a shape problem.
  The anusvara (about 5x4 px at 50 px, median gap to the headline 1 px) is deleted 16.5% of
  the time. Lighter-ink pages have higher CER (Spearman 0.36); ink darkness varies between
  pages (core level 46-85) much more than within one (sd 1.6), so one corrected page shows one
  ink level.
- *Not label-preserving here:* stroke width by 3x3 min/max filters (merges 84% of anusvara dots
  into the headline, or erases 54-78%), blur of 1 px (5-17% of dots), rotation (a 21:1 line
  turned 0.3 degrees moves its ends by about the margin). `geo` and `geo2` keep 97-99% of dots.
- *The deep steps are now under-fitted.* With the augmentation and full replay, the training
  loss over the averaged tail (185-360) has a median of 0.004-0.021 at 4-8 pages (recipe 4:
  0.0002-0.0007), and the fit arrives only at iteration 165-335. Replaying all history at a
  fixed 360 iterations gives each history line ~180 / H draws per step: 2 at 8 pages, 0.6 at
  24. Iteration 2's all-history run with 2 epochs (iterations growing with the data) gained
  -0.0044 at 8 pages against -0.0024 at a fixed 180 (iteration 3).
- *Not worth a slot:* averaging every iteration instead of every 5th, other windows, a higher
  served share (replayed on CPU at 1 page: within 0.0013, and 1.0 is worse by 0.006-0.008),
  lr 0.6 or 0.2 (both failed before; a noisier tail argues against a larger lr, the
  under-fitting against a smaller one).

| Variant | Change on top of `geo2_replay` | Why |
| --- | --- | --- |
| `geo2w_replay` | in the same augmented draw, after the affine: a random grid distortion (control points every 0.45 x crop height, each moved by N(0, (0.02 h)^2) clipped at 2.5 sigma, bicubic field, `cv2.remap`) | within-scribe shape variation, aimed at the consonant and conjunct substitutions; 0% of anusvara dots erased, <=1.4% merged at this strength (0.035 h visibly deforms conjuncts) |
| `geo2wp_replay` | `geo2w_replay` + ink contrast and brightness about the background: I <- fill + c (I - fill) + b, c ~ U(0.70, 1.15), b ~ U(-10, 10) | one corrected page shows one ink level; the range spans the lightest and darkest dvadasha pages |
| `geo2_replay_h10` | iterations grow with the history: num_iter = clamp(10 x H rounded up to 5, 360, 2880), H = lines on earlier corrected pages; iterates averaged over the second half | ~5 draws per history line per step; on dvadasha's fold 1: 360 at 1-3 pages, 390 at 4, 960 at 8, 2880 from about 23 pages (2.0x recipe 4's step time there, ~0.9x averaged over 24 pages). Changes almost nothing at 1-4 pages for dvadasha (screening sees it at 8), but the dense manuscripts of the guard (34-47 lines per page) get more iterations from 2 pages on |
| `geo2w_replay_h10` | both | the warp adds variety the deep steps then need iterations for |

A third review (decoding and human-in-the-loop) looked at the corrected TEXT as a resource
in its own right. Force-aligning the ground truth through the 8-page models' CTC outputs on
held-out training pages (1,830 wrong characters), the right character is the best non-blank
class 26% of the time (blank wins, so it is dropped) and the second 41%, at a median
probability of about 0.007: within reach of a decoder that prefers it. A 6-gram character
model (interpolated Witten-Bell) with CTC prefix beam search (beam 16, LM weight 0.5, length
bonus 1-2) lowered held-out Page CER in all 18 (model, fold, depth) cells tried, including
11 not used to choose its settings. Built from the corrected pages' text alone it gained
0.002-0.003 at every depth; mixed with the base model's training text (vadakautuhala's
711 lines, weight 0.6) about 0.007 at 1 page and 0.0045 at 2-8, but that mix also lowers the
untuned model's error (by 0.013 at 0 pages, mostly `|` -> `।`), which iteration 4 classed as an
inference option rather than data efficiency (test-time augmentation). Training is untouched;
prediction costs ~0.05 s more per line. Both are screened; only the corrected-text model is
a data-efficiency candidate in the protocol's sense, and the mix is reported for the user to
decide on (with its untuned number).

| Variant | Change on top of `geo2_replay` | Why |
| --- | --- | --- |
| `geo2_replay_lmlocal` | predictions decoded by CTC prefix beam search (beam 16, classes above log-probability -12 per frame) with a 6-gram character model of the corrected pages' text; LM weight 0.5, length bonus 1 | uses each corrected page twice: as training lines and as text statistics (conjuncts, anusvara contexts, य/प) |
| `geo2_replay_lm` | the same, the character model a 0.4 / 0.6 mix of the corrected text and vadakautuhala's text; length bonus 2 | the review's best setting; not a pure data-efficiency change (see above) |

### Round 3 results (one seed; change from control's 3-seed mean)

| Variant | 1 | 2 | 3 | 4 | 8 | mean | every depth | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `geo2_replay_lm` | -0.0117 | -0.0108 | -0.0087 | -0.0093 | -0.0111 | -0.0103 | yes | 0.31x |
| `geo2_replay_lmlocal` | -0.0053 | -0.0063 | -0.0054 | -0.0058 | -0.0100 | -0.0066 | yes | 0.32x |
| `geo2w_replay_h10` | -0.0065 | -0.0061 | -0.0057 | -0.0072 | -0.0091 | -0.0069 | yes | 0.69x |
| `geo2w_replay` | -0.0073 | -0.0063 | -0.0066 | -0.0070 | -0.0069 | -0.0068 | yes | 0.30x |
| `geo2wp_replay` | -0.0073 | -0.0061 | -0.0044 | -0.0058 | -0.0070 | -0.0061 | yes | 0.31x |
| `geo2_replay_h10` | -0.0039 | -0.0028 | -0.0032 | -0.0041 | -0.0071 | -0.0042 | yes | 0.69x |

On the same seed, decoding with the corrected text's character model lowers `geo2_replay`'s
Page CER by 0.0012, 0.0024, 0.0024, 0.0015 and 0.0033 at 1, 2, 3, 4, 8 pages (0.0806, 0.0754,
0.0727, 0.0686, 0.0582 against 0.0818, 0.0778, 0.0751, 0.0701, 0.0615): the more corrected
text, the larger the gain. The mix with vadakautuhala's text gains more (0.0742 at 1 page),
partly for the untuned model too (see above); its guard runs at the end of the queue for
the record, but it is not a candidate.

The grid warp is the other clear gain: on the same seed `geo2w_replay` lowers
`geo2_replay`'s Page CER by 0.0032, 0.0024, 0.0035, 0.0027 at 1-4 pages (0.0786, 0.0754,
0.0716, 0.0674 against 0.0818, 0.0778, 0.0751, 0.0701) and leaves 8 pages unchanged (0.0612
against 0.0615); with iterations growing with the history (`geo2w_replay_h10`), 8 pages gains
0.0022 more (0.0590), while the same iterations without the warp change nothing
(`geo2_replay_h10`, 0.0611 at 8 pages): the extra iterations pay off only when there is more
variety to fit. The ink contrast adds nothing (`geo2wp_replay`). These came in after
`geo2_replay_lmlocal`'s finalist runs had started, and none of them combines with the
decoder, so they are iteration 6's starting point (`../iteration_6/README.md`) rather than
round-3 finalists here.

## Finalists

Queued in this order on GPU 1 (GPU 0 runs recipe 4's paper runs, GPU 2 is another user's):
`geo2_replay` as soon as it led round 2 (the finalist runs of `geo` and `replay_all` alone,
both contained in it, were deferred: `_queue/deferred_round1_finalists.txt`), then
`geo2_replay_lmlocal` as soon as it led round 3 on 3-4 folds, ahead of round 3's other
screens, so that recipe 5's paper runs can start tonight.

| Variant | 1 | 2 | 3 | 4 | 8 | mean | gate (95% CI) | time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `geo2_replay_lmlocal` (3 seeds) | -0.0053 | -0.0053 | -0.0051 | -0.0058 | -0.0091 | -0.0061 | -0.0061 [-0.0076, -0.0046] | 0.28x |
| `geo2_replay` (3 seeds) | -0.0042 | -0.0041 | -0.0036 | -0.0045 | -0.0069 | -0.0047 | -0.0047 [-0.0055, -0.0037] | 0.31x |

Guard (`ladder3`, five manuscripts, 1-3 pages, change from control):

| Variant | 1 | 2 | 3 | worst manuscript-depth vs untuned |
| --- | ---: | ---: | ---: | ---: |
| `geo2_replay_lmlocal` | -0.0074 | -0.0061 | -0.0066 | -0.0220 |
| `geo2_replay` | -0.0051 | -0.0050 | -0.0051 | -0.0178 |

Per manuscript (Page CER of `geo2_replay_lmlocal` at 1, 2, 3 pages; change from control):

| Manuscript | 1 | 2 | 3 |
| --- | --- | --- | --- |
| `moderate_layout` | 0.1797 (-0.0148) | 0.1363 (-0.0123) | 0.1187 (-0.0136) |
| `circular_layout` | 0.3342 (-0.0128) | 0.3189 (-0.0089) | 0.2989 (-0.0107) |
| `dense_layout` | 0.1984 (-0.0058) | 0.1704 (-0.0075) | 0.1548 (-0.0081) |
| `mahavakyartha` | 0.1017 (-0.0067) | 0.1001 (-0.0021) | 0.0959 (-0.0036) |
| `dvadasha_mahavakyartha_vicara` | 0.0768 (-0.0045) | 0.0736 (-0.0038) | 0.0703 (-0.0035) |

Every manuscript is better than control at every depth. `circular_layout`, where
`geo2_replay` alone was +0.0007 at 1-2 pages, gains 0.009-0.013 from the decoder.

**Accepted: `geo2_replay_lmlocal` = `improved_recipe_5`** (both finalists pass all four
criteria; the largest seed-averaged gain wins, -0.0061 against -0.0047). On top of recipe 4:
each training draw is, with probability 0.8, a random affine variant of its line (vertical
shift up to 4% of the height, vertical scale 0.88-1.06, horizontal scale 0.85-1.15, shear up
to 0.15; widened, background-filled); every line of the corrected pages is replayed, the
newest page's lines replicated to about half the draws; no validation pass (the iterate
average needs none); and predictions are decoded by CTC prefix beam search (beam 16) with a
6-gram character model (interpolated Witten-Bell) of the corrected pages' text, LM weight
0.5, length bonus 1 (greedy before the first correction).

`OCR_RECIPE_REVISIONS["improved_recipe_5"]` adds `validate_at_checks: False`,
`augmentation_policy: "random_affine"`, `replay_all_history: True`,
`newest_page_share: 0.5` and `decoder: "char_lm_beam"` to recipe 4, with the mechanisms in
`app/recognition` (`dataset.RandomLineAffine` applied by the training loader;
`train.py` skipping the validation pass and cuDNN benchmarking with online augmentation;
`active_learning.py` replay, replication and `decoder_text_lines`; `ocr_defaults.py` and the
new `ctc_lm_decoder.py` for decoding); the harness (`experiments/downstream_ocr/runners.py`)
passes the options and each depth's corrected text. The GUI default is
unchanged; the GUI wiring is `gui_recipe_5.patch` in this directory, for review, applied
after iteration 4's `gui_served_checkpoint.patch` (both apply in that order to the
repository as it now is, and 87 OCR tests pass with them). (Applied on 2026-10-28, when the user made `improved_recipe_6` the GUI default; see `PRODUCTION.md`, "OCR runtime recipe".)

**For the user to decide, not part of recipe 5: the mixed language model.** Decoding with a
0.4 / 0.6 mix of the corrected text and the base model's training text (vadakautuhala's
711 lines; `geo2_replay_lm`) gains more than the corrected text alone at every depth and on
every guard manuscript (one seed; screening -0.0117, -0.0108, -0.0087, -0.0093, -0.0111;
guard -0.0133, -0.0101, -0.0099 pooled, `moderate_layout` 0.1688 at 1 page against 0.1797).
But a large part of that is not data efficiency: with no corrected page at all, the same
decoder takes the untuned model on Figure 3's folds from 0.1030 to 0.0935 (measured with
`run.py`'s `lm_decoding`, empty history, around the base checkpoint's predictions). Like test-time augmentation in
iteration 4, it would lower the whole figure, the untuned point included; whether to adopt
it as an inference option (and ship that text with the base checkpoint) is the user's call.

Harness equivalence smoke (`app/tests/logs/_smoke_improved5_dvadasha_ext24_fold1`, fold 1,
no GNN fine-tuning): Page CER 0.0968 untuned, 0.0731 at 1 page and 0.0697 at 2, against
`run.py`'s three seeds 0.0731, 0.0711, 0.0734 and 0.0683, 0.0747, 0.0676. Its steps replayed
every history line, augmented online, skipped the validation pass, averaged 36 iterates, and
predicted with the served half-update and the language-model decoder; a step took 25-28 s.
Paper runs launched 2026-10-27 23:41, both on GPU 0 as for recipe 4, so that GPU 1 can take
iteration 6's search jobs; GPU 2 was another user's.

**Paper runs** (finished 2026-10-28 04:26, both exit 0; bundle
`results/oct2026_improved_recipe_5/`, outputs re-rendered): on Figure 3's folds recipe 5
minus recipe 4, perfect layout, at 1, 2, 3, 4, 8, 16, 24 pages: -0.0063, -0.0050, -0.0056,
-0.0071, -0.0104, -0.0093, -0.0090 (0.0796 at 1 page, 0.0501 at 24); predicted layout
-0.0064, -0.0051, -0.0057, -0.0074, -0.0107, -0.0096, -0.0091 (0.0804 at 1 page, 0.0509 at
24). The gain grows with depth, as the screening's 8-page column did, and Figure 3's six
curves are ordered at every depth. Experiment A (5 manuscripts, 1-3 pages) is lower at every
manuscript and depth in both layouts, `moderate_layout` at 1 page included (-0.0199 perfect
layout): recipe 4's cost there (+0.0161) is more than recovered.

`moderate_layout`, the out-of-domain manuscript, gains 0.014, 0.012 and 0.013 at 1-3 pages
(0.1802, 0.1366, 0.1189 against 0.1945, 0.1485, 0.1323): the augmentation more than
recovers what serving half the update cost it in iteration 4 (+0.011 at 1 page).
`circular_layout`'s first guard runs (of `geo2_replay` and of `geo2_replay_lmlocal`) ran out
of GPU memory with five jobs on one card and were rerun. The cause: `train.py` sets
`cudnn.benchmark = True`, and with fresh widths at almost every draw cuDNN benchmarks each new
shape, which reserved up to 34 GB in one job (and costs time: 60 distinct widths took 33 s
with benchmarking against 5 s without, on one GPU). From 22:20 on 2026-10-27, `run.py`'s
augmented jobs run without benchmarking, as the production code for `random_affine` does;
that changes only which convolution algorithm runs (the jobs started earlier, including all
seeds above, used it).
