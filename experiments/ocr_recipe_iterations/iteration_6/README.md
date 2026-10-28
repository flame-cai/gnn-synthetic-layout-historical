# Iteration 6: on top of `improved_recipe_5`

Protocol: `../README.md` (as in iterations 2-5, with `improved_recipe_5` as base and
reference; the 3x time limit relative to recipe 4's step, since recipe 5's own step is 0.28x).
Outputs: `app/tests/logs/recipe_iterations/iteration_6/`. Started 2026-10-27 late evening,
while recipe 5's paper runs use GPU 0; search jobs on GPU 1.

`control` (= `improved_recipe_5`) is iteration 5's `geo2_replay_lmlocal` (`run.py` knobs);
`run.py` now reaches it through the production code (`augmentation_policy:
"random_affine"`, `replay_all_history`, `newest_page_share`, `validate_at_checks`,
`decoder: "char_lm_beam"`). Its three seeds and its guard are reused (`iteration_6/control*`
link to `iteration_5/geo2_replay_lmlocal*`) once `control_equiv` (the same recipe through the
production path) reproduces them. Differences between the two paths that should not matter:
the augmentation's random stream is seeded differently, the replayed history lines come in
page order instead of a random order (the loader shuffles them either way), and cuDNN
benchmarking is off from the first iteration (iteration 5's seeds ran with it on).

## Where the error is (before this iteration)

Recipe 5 (iteration 5, `run.py`, 3 seeds; pooled Page CER on Figure 3's folds): 0.103
untuned, then 0.0807, 0.0764, 0.0730, 0.0685, 0.0591 at 1, 2, 3, 4, 8 pages (recipe 4:
0.0866, 0.0826, 0.0783, 0.0739, 0.0676).

Evidence from iteration 5's round 3 (one seed, on top of `geo2_replay`, i.e. recipe 5
without its decoder; see `../iteration_5/README.md`):

1. *Local shape variation helps where geometry alone stops.* Adding a random grid distortion
   after the affine, in the same augmented draw (control points every 0.45 x height, each
   moved by N(0, (0.02 h)^2), clipped at 2.5 sigma), lowered Page CER by 0.0032, 0.0024,
   0.0035, 0.0027 at 1-4 pages and left 8 pages unchanged. The augmentation review measured
   that it keeps anusvara dots (0% erased, <=1.4% merged with the headline); 0.035 h visibly
   deforms conjuncts. The errors it targets (consonant and conjunct half-form substitutions)
   are the largest class left.
2. *Deep steps are under-fitted.* With augmentation and full replay, the training loss over
   the averaged tail stays at 0.004-0.021 at 4-8 pages (recipe 4: under 0.001), and history
   lines get ~180 / H draws per step (2 each at 8 pages, 0.6 at 24). Iterations growing with
   the history (10 per history line, between 360 and 2880) lowered 8 pages by 0.0022 more on
   top of the warp, and by nothing (0.0004) without it. Figure 3 runs to 24 pages, where
   this matters most, but screening sees only 8.
3. *Not promising:* ink contrast and brightness (no gain on top of the warp); stroke width,
   blur, rotation (not label-preserving at 50 px: the augmentation review's measurements).

## Candidates (written before any of their results)

| Variant | Change on top of `improved_recipe_5` | Why |
| --- | --- | --- |
| `warp` | grid distortion after the random affine, in the same draw (as above) | evidence 1 |
| `warp_h10` | `warp` + num_iter = clamp(10 x history lines, rounded up to 5, 360, 2880) | evidence 2: recipe 5 with the warp has more variety to fit at depth |
| `h10` | iterations growing with the history alone | separates evidence 2 from 1 (at 1-3 pages it changes nothing for dvadasha, so its screen is decided by noise there; it is a diagnostic) |

## Results

### Screening (one seed; change in pooled Page CER from control's 3-seed mean)

| Variant | 1 | 2 | 3 | 4 | 8 | mean | every depth | time (x recipe 5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `warp` | -0.0034 | -0.0015 | -0.0020 | -0.0020 | -0.0014 | -0.0020 | yes | 1.05x |
| `warp_h10` | -0.0034 | -0.0016 | -0.0020 | -0.0021 | -0.0004 | -0.0019 | yes | 2.36x |
| `h10` | -0.0011 | +0.0002 | +0.0003 | -0.0006 | -0.0007 | -0.0004 | no | 2.34x |
| `control_equiv` | -0.0011 | -0.0002 | +0.0013 | +0.0003 | -0.0011 | -0.0002 | no | 1.09x |

`control_equiv` (recipe 5 through the production path) is within one seed's noise of the
`run.py` seeds it links to, so they are the reference. The warp helps at every depth on top
of recipe 5 too, less than on top of `geo2_replay` without the decoder (iteration 5:
-0.0024 to -0.0035 at 1-4 pages), possibly because the decoder already fixes some of the
same errors. The
extra iterations add nothing here, at 8 pages either (`warp_h10` -0.0004 against `warp`
-0.0014), unlike iteration 5's one seed (-0.0022): single-seed differences of 0.001-0.002
at one depth are noise. Both warp variants go to the finalist runs (3 seeds, guard).

### Finalists (3 seeds; change in pooled Page CER from control's 3-seed mean)

| Variant | 1 | 2 | 3 | 4 | 8 | mean | gate (95% CI) | guard pooled 1/2/3 | worst vs untuned | time (x recipe 5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `warp_h10` | -0.0025 | -0.0017 | -0.0010 | -0.0015 | -0.0011 | -0.00153 | [-0.0025, -0.0006] | -0.0026, -0.0019, -0.0029 | -0.0220 | 2.77x |
| `warp` | -0.0024 | -0.0015 | -0.0014 | -0.0016 | -0.0006 | -0.00151 | [-0.0024, -0.0007] | -0.0029, -0.0020, -0.0026 | -0.0220 | 1.13x |

Seed-averaged pooled Page CER: control (recipe 5) 0.0806, 0.0763, 0.0730, 0.0685, 0.0591;
`warp` 0.0782, 0.0748, 0.0716, 0.0669, 0.0585; `warp_h10` 0.0782, 0.0747, 0.0721, 0.0671,
0.0580 at 1, 2, 3, 4, 8 pages.

Guard per manuscript at 1/2/3 pages (change from control; in brackets from untuned):

| Manuscript | `warp` | `warp_h10` |
| --- | --- | --- |
| circular_layout | +0.0033, -0.0031, -0.0046 (-0.0647 at 1) | +0.0039, -0.0023, -0.0060 (-0.0640 at 1) |
| dense_layout | -0.0011, -0.0006, -0.0016 | -0.0007, +0.0004, -0.0046 |
| dvadasha_mahavakyartha_vicara | -0.0020, -0.0011, -0.0022 | -0.0018, -0.0013, -0.0021 |
| mahavakyartha | +0.0005, +0.0006, +0.0002 (-0.0220 at 1) | +0.0005, +0.0006, +0.0002 (-0.0220 at 1) |
| moderate_layout | -0.0097, -0.0060, -0.0049 | -0.0093, -0.0056, -0.0040 |

Both pass all four criteria: lower at every depth over 3 seeds, the bootstrap interval below
0, the guard (pooled better at every depth; every manuscript at least 0.022 better than
untuned), and the time limit (the time column is the mean step time over depths 1-8;
`warp_h10`'s step grows with the history, to 2880 iterations, 8x recipe 5's, from the
22nd dvadasha page on in the paper runs: 360 at 1-3 pages, 960 at 8, 2120 at 16). Their seed-averaged gains are equal to within 0.00002, far inside
the noise, and the protocol gives the tie to the larger one, the rule applied in iteration
4 (`swa_i360_serve050` over the half-cost `swa_serve050`): **accepted: `warp_h10` =
`improved_recipe_6`**. Its extra iterations are what the deep end of Figure 3 (16 and 24
pages, which screening does not see) would use; at 8 pages it is the lower of the two
(-0.0011 against -0.0006), within noise. `warp` would be the cheaper GUI choice with the
same measured gain; adopting either in the GUI is the user's decision.

Production (`app/recognition`, opt-in, the GUI default unchanged): `augmentation_policy
"random_affine_warp"` (`dataset.RandomLineAffine(warp=True)`, the same draws as `run.py`'s
`affine_extra` warp knob, checked on 20 draws), and `num_iter_per_history_line` /
`max_num_iter` (`active_learning_recipe.history_scaled_num_iter`, the formula of `run.py`'s
`scaled_num_iter`), applied once recipe 5's paper runs had finished.

Applied 2026-10-28 04:28, after recipe 5's paper runs finished (unit tests: 34 recipe tests,
85 harness tests and the app's OCR active-learning suites pass). Harness equivalence smoke
(`app/tests/logs/_smoke_improved6_dvadasha_ext24_fold1`, fold 1, no GNN fine-tuning): Page
CER 0.0968 untuned, 0.0676 at 1 page, the same 0.06760 as `run.py`'s seed 1111 to the last
digit, and 0.0658 at 2 (`run.py`'s three seeds 0.0657, 0.0664, 0.0667). Paper runs launched
2026-10-28 04:34, both on GPU 0 (GPU 1 runs iteration 7's search; GPU 2 is another user's).
GUI wiring: `gui_recipe_6.patch`, on top of iterations 4 and 5's patches. (Applied on 2026-10-28, when the user made `improved_recipe_6` the GUI default; see `PRODUCTION.md`, "OCR runtime recipe".)

Paper runs (finished 2026-10-28 10:11, both exit 0; bundle `results/oct2026_improved_recipe_6/`).
Recipe 6 minus recipe 5, Experiment B (Figure 3), Page CER at 1, 2, 3, 4, 8, 16, 24 pages:
predicted layout -0.0016, -0.0017, -0.0019, -0.0003, -0.0011, -0.0024, -0.0012; perfect
layout -0.0023, -0.0017, -0.0019, -0.0002, -0.0012, -0.0024, -0.0010; lower at every depth,
so recipe 6 is in Figure 3 (0.0496 at 24 pages, predicted layout). Experiment A, all five
pooled, at 1, 2, 3 pages: predicted layout -0.0030, -0.0015, -0.0009; perfect layout -0.0029,
-0.0019, -0.0019 (`mahavakyartha` up to +0.0036, within run-to-run noise). Full record:
`experiments/downstream_ocr/OCTOBER_2026_RUN.md`.
