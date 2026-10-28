from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace


SUPPORTED_SIBLING_CHECKPOINT_STRATEGIES = {
    "page_cer_selector",
    "best_norm_ed",
    "iterate_average",
}


# How predictions turn CTC outputs into text: "greedy" (best class per frame), or
# "char_lm_beam" (ctc_lm_decoder: beam search with a character language model of the
# manuscript's corrected text; greedy until there is corrected text).
SUPPORTED_DECODERS = {"greedy", "char_lm_beam"}


def validate_history_scaled_num_iter(num_iter, num_iter_per_history_line, max_num_iter) -> None:
    if (num_iter_per_history_line is None) != (max_num_iter is None):
        raise ValueError("num_iter_per_history_line and max_num_iter are set together")
    if num_iter_per_history_line is not None and (int(num_iter_per_history_line) <= 0 or int(max_num_iter) < int(num_iter)):
        raise ValueError(
            f"need num_iter_per_history_line > 0 and max_num_iter >= num_iter, got "
            f"{num_iter_per_history_line}, {max_num_iter} (num_iter {num_iter})"
        )


def history_scaled_num_iter(num_iter: int, history_line_count: int, num_iter_per_history_line: int | None,
                            max_num_iter: int | None) -> int:
    """A step's iteration count: num_iter, or with num_iter_per_history_line that many per
    history line, rounded up to a multiple of 5 and clamped to [num_iter, max_num_iter]."""
    if num_iter_per_history_line is None:
        return int(num_iter)
    scaled = 5 * math.ceil(int(num_iter_per_history_line) * int(history_line_count) / 5)
    return max(int(num_iter), min(int(max_num_iter), scaled))


def normalize_sibling_checkpoint_strategy(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in SUPPORTED_SIBLING_CHECKPOINT_STRATEGIES:
        raise ValueError(f"Unsupported sibling checkpoint strategy: {value}")
    return normalized


@dataclass(frozen=True)
class OcrActiveLearningRecipe:
    training_policy: str = "page_plus_random_history"
    history_sample_line_count: int = 10
    width_policy: str = "batch_max_pad"
    oversampling_policy: str = "none"
    augmentation_policy: str = "none"
    lr_scheduler: str = "none"
    optimizer: str = "adadelta"
    lr: float = 0.2
    num_iter: int = 60
    curve_metric: str = "early_weighted_page_cer"
    regression_guard_abs: float = 0.005
    background_plus_rotation_variant_count: int = 10
    shuffle_train_each_epoch: bool = True
    sibling_checkpoint_strategy: str = "page_cer_selector"
    # Keep BatchNorm layers in eval mode while fine-tuning, so their running
    # statistics stay those of the parent checkpoint instead of being re-estimated
    # from one page at batch size 1.
    freeze_batchnorm: bool = False
    # Fraction of each fine-tuning step's weight change that is kept:
    # parent + update_retention * (fine-tuned - parent). 1.0 keeps all of it.
    update_retention: float = 1.0
    # With sibling_checkpoint_strategy "iterate_average", the step's result is the mean
    # of the iterates at the validation checks after this fraction of num_iter.
    average_iterates_from: float = 0.5
    # Fraction of the newest step's update that predictions use: parent +
    # serve_retention * (fine-tuned - parent), while the next step still continues from
    # the update_retention checkpoint. None: predictions use that checkpoint.
    serve_retention: float | None = None
    # Replay every line of the previously corrected pages instead of a sample of
    # history_sample_line_count of them.
    replay_all_history: bool = False
    # When set, the newest page's lines are replicated so that they make up about this
    # share of each step's training draws, however much history is replayed.
    newest_page_share: float | None = None
    # Run the validation pass over the training lines at each check. Only a
    # best-checkpoint strategy needs it; with "iterate_average" the checks just feed the
    # average.
    validate_at_checks: bool = True
    # See SUPPORTED_DECODERS.
    decoder: str = "greedy"
    # When set, a step trains for this many iterations per line of the previously
    # corrected pages (rounded up to a multiple of 5), at least num_iter and at most
    # max_num_iter, so the replayed history keeps getting a few draws per line.
    num_iter_per_history_line: int | None = None
    max_num_iter: int | None = None

    def __post_init__(self):
        object.__setattr__(
            self,
            "sibling_checkpoint_strategy",
            normalize_sibling_checkpoint_strategy(self.sibling_checkpoint_strategy),
        )
        if not 0.0 < float(self.update_retention) <= 1.0:
            raise ValueError(f"update_retention must be in (0, 1], got {self.update_retention}")
        if not 0.0 <= float(self.average_iterates_from) < 1.0:
            raise ValueError(f"average_iterates_from must be in [0, 1), got {self.average_iterates_from}")
        if self.serve_retention is not None and not 0.0 < float(self.serve_retention) <= 1.0:
            raise ValueError(f"serve_retention must be in (0, 1] or None, got {self.serve_retention}")
        if self.newest_page_share is not None and not 0.0 < float(self.newest_page_share) < 1.0:
            raise ValueError(f"newest_page_share must be in (0, 1) or None, got {self.newest_page_share}")
        if self.decoder not in SUPPORTED_DECODERS:
            raise ValueError(f"Unsupported decoder: {self.decoder}")
        if not self.validate_at_checks and self.sibling_checkpoint_strategy != "iterate_average":
            raise ValueError("validate_at_checks=False needs sibling_checkpoint_strategy 'iterate_average'")
        validate_history_scaled_num_iter(self.num_iter, self.num_iter_per_history_line, self.max_num_iter)

    def to_training_overrides(self) -> dict:
        return {
            "lr": float(self.lr),
            "num_iter": int(self.num_iter),
            "adam": str(self.optimizer).strip().lower() == "adam",
        }

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_OCR_ACTIVE_LEARNING_RECIPE = OcrActiveLearningRecipe()


def get_default_ocr_active_learning_recipe() -> OcrActiveLearningRecipe:
    return DEFAULT_OCR_ACTIVE_LEARNING_RECIPE


# Named revisions of the recipe, each a set of field changes applied on top of the
# recipe in use (the GUI runtime recipe, for the experiment harness). Each later
# revision is meant to do better than the one before it; none is the production
# default until explicitly adopted. improved_recipe_1 comes from
# experiments/ocr_recipe_iterations (2026-10-26): one corrected page made the
# current recipe worse on low-error manuscripts.
OCR_RECIPE_REVISIONS = {
    "current_recipe": {},
    "improved_recipe_1": {"freeze_batchnorm": True, "update_retention": 0.75},
    # iteration 2 (experiments/ocr_recipe_iterations/iteration_2, 2026-10-27): with the
    # update stabilised, each page step was under-trained; 180 iterations instead of 60
    "improved_recipe_2": {"freeze_batchnorm": True, "update_retention": 0.75, "num_iter": 180},
    # iteration 3 (experiments/ocr_recipe_iterations/iteration_3, 2026-10-27): at 180
    # iterations a larger learning rate helped where more iterations no longer did
    "improved_recipe_3": {"freeze_batchnorm": True, "update_retention": 0.75, "num_iter": 180, "lr": 0.4},
    # iteration 4 (experiments/ocr_recipe_iterations/iteration_4, 2026-10-27): the kept
    # checkpoint was a noisy draw from the constant-step iterates, and predictions do best
    # with less of the newest update than the training chain keeps. The step's result is
    # the mean of the second half's iterates (360 iterations), and predictions use half
    # of the newest update while training continues from the 75% checkpoint.
    "improved_recipe_4": {
        "freeze_batchnorm": True,
        "update_retention": 0.75,
        "num_iter": 360,
        "lr": 0.4,
        "sibling_checkpoint_strategy": "iterate_average",
        "serve_retention": 0.5,
    },
    # iteration 5 (experiments/ocr_recipe_iterations/iteration_5, 2026-10-28): each step
    # fitted the same ~23 lines over and over, and saw only a sample of the history. Now
    # every draw is a fresh geometric variant of its line with probability 0.8 (random
    # affine, dataset.RandomLineAffine), every corrected line is replayed with the newest
    # page about half the draws, and predictions are decoded by beam search with a
    # character language model of the corrected text (ctc_lm_decoder). The checks only
    # feed the iterate average, so the validation pass is skipped.
    "improved_recipe_5": {
        "freeze_batchnorm": True,
        "update_retention": 0.75,
        "num_iter": 360,
        "lr": 0.4,
        "sibling_checkpoint_strategy": "iterate_average",
        "serve_retention": 0.5,
        "validate_at_checks": False,
        "augmentation_policy": "random_affine",
        "replay_all_history": True,
        "newest_page_share": 0.5,
        "decoder": "char_lm_beam",
    },
    # iteration 6 (experiments/ocr_recipe_iterations/iteration_6, 2026-10-28): the affine
    # variants left the within-scribe shape variation untouched; each augmented draw now
    # also gets a small random grid distortion (dataset.RandomLineAffine warp). A step
    # trains 10 iterations per history line (360 to 2880), so deep steps still fit the
    # augmented history.
    "improved_recipe_6": {
        "freeze_batchnorm": True,
        "update_retention": 0.75,
        "num_iter": 360,
        "lr": 0.4,
        "sibling_checkpoint_strategy": "iterate_average",
        "serve_retention": 0.5,
        "validate_at_checks": False,
        "augmentation_policy": "random_affine_warp",
        "replay_all_history": True,
        "newest_page_share": 0.5,
        "decoder": "char_lm_beam",
        "num_iter_per_history_line": 10,
        "max_num_iter": 2880,
    },
}


def apply_ocr_recipe_revision(recipe: OcrActiveLearningRecipe, name: str) -> OcrActiveLearningRecipe:
    if name not in OCR_RECIPE_REVISIONS:
        raise ValueError(f"Unknown OCR recipe revision {name!r}; known: {sorted(OCR_RECIPE_REVISIONS)}")
    return replace(recipe, **OCR_RECIPE_REVISIONS[name])
