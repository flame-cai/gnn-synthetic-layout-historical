from __future__ import annotations

from dataclasses import asdict, dataclass, replace


SUPPORTED_SIBLING_CHECKPOINT_STRATEGIES = {
    "page_cer_selector",
    "best_norm_ed",
}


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

    def __post_init__(self):
        object.__setattr__(
            self,
            "sibling_checkpoint_strategy",
            normalize_sibling_checkpoint_strategy(self.sibling_checkpoint_strategy),
        )
        if not 0.0 < float(self.update_retention) <= 1.0:
            raise ValueError(f"update_retention must be in (0, 1], got {self.update_retention}")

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
}


def apply_ocr_recipe_revision(recipe: OcrActiveLearningRecipe, name: str) -> OcrActiveLearningRecipe:
    if name not in OCR_RECIPE_REVISIONS:
        raise ValueError(f"Unknown OCR recipe revision {name!r}; known: {sorted(OCR_RECIPE_REVISIONS)}")
    return replace(recipe, **OCR_RECIPE_REVISIONS[name])
