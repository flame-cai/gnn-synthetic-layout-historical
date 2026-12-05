from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields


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


def _only(value):
    """A field the code implements for this one value; the recipe refuses any other."""
    return field(default=value, metadata={"only": True})


@dataclass(frozen=True)
class OcrActiveLearningRecipe:
    """The app's one OCR fine-tuning and recognition configuration (RUNTIME_OCR_RECIPE, named
    RUNTIME_OCR_RECIPE_NAME in benchmark results); job payloads carry it as a dict (``to_dict``)
    and every field records it. Fields declared with ``_only`` accept no other value; the
    numeric ones are checked for range.

    A step continues the parent checkpoint at lr 0.4 (Adadelta, batch size 1, BatchNorm frozen)
    for 360 iterations, or 10 per line of the previously corrected pages up to 2880. It replays
    every corrected line, the newest page's lines replicated to about half the draws, and each
    draw is, with probability 0.8, a random affine + grid-warp variant of its line
    (dataset.RandomLineAffine). The step's result is the mean of the iterates at the checks
    (every 5 iterations) of the second half, with no validation pass; the next step continues
    from parent + 0.75 x the update, and recognition uses parent + 0.5 x the update, decoded by
    beam search with a character language model of the manuscript's corrected text
    (ctc_lm_decoder)."""

    training_policy: str = _only("page_plus_random_history")  # record only
    history_sample_line_count: int = _only(10)  # record only: every history line is replayed
    # dataset.AlignCollate pads each batch to its widest line, in training and recognition.
    width_policy: str = _only("batch_max_pad")
    oversampling_policy: str = _only("none")
    # Drawn online by the training loader; nothing extra is materialized.
    augmentation_policy: str = _only("random_affine_warp")
    lr_scheduler: str = _only("none")
    optimizer: str = _only("adadelta")
    lr: float = 0.4
    num_iter: int = 360
    curve_metric: str = _only("early_weighted_page_cer")  # record only
    regression_guard_abs: float = _only(0.005)  # record only
    background_plus_rotation_variant_count: int = _only(10)  # record only
    shuffle_train_each_epoch: bool = True
    # The step's result: the mean of the late iterates (train.IterateAverage).
    sibling_checkpoint_strategy: str = _only("iterate_average")
    # Keep BatchNorm layers in eval mode while fine-tuning, so their running
    # statistics stay those of the parent checkpoint instead of being re-estimated
    # from one page at batch size 1.
    freeze_batchnorm: bool = True
    # Fraction of each fine-tuning step's weight change that is kept:
    # parent + update_retention * (fine-tuned - parent). 1.0 keeps all of it.
    update_retention: float = 0.75
    # The step's result is the mean of the iterates at the checks after this fraction
    # of num_iter.
    average_iterates_from: float = 0.5
    # Fraction of the newest step's update that predictions use: parent +
    # serve_retention * (fine-tuned - parent), while the next step still continues from
    # the update_retention checkpoint. None: predictions use that checkpoint.
    serve_retention: float | None = 0.5
    # Replay every line of the previously corrected pages.
    replay_all_history: bool = _only(True)
    # When set, the newest page's lines are replicated so that they make up about this
    # share of each step's training draws, however much history is replayed.
    newest_page_share: float | None = 0.5
    # No validation pass at the checks: they only feed the iterate average.
    validate_at_checks: bool = _only(False)
    # CTC beam search with a character language model of the manuscript's corrected text
    # (greedy until some page is committed with text).
    decoder: str = _only("char_lm_beam")
    # When set, a step trains for this many iterations per line of the previously
    # corrected pages (rounded up to a multiple of 5), at least num_iter and at most
    # max_num_iter, so the replayed history keeps getting a few draws per line.
    num_iter_per_history_line: int | None = 10
    max_num_iter: int | None = 2880

    def __post_init__(self):
        for recipe_field in fields(self):
            value = getattr(self, recipe_field.name)
            if recipe_field.metadata.get("only") and (type(value), value) != (type(recipe_field.default), recipe_field.default):
                raise ValueError(
                    f"{recipe_field.name}={value!r} is not supported; the only value is {recipe_field.default!r}"
                )
        if not 0.0 < float(self.update_retention) <= 1.0:
            raise ValueError(f"update_retention must be in (0, 1], got {self.update_retention}")
        if not 0.0 <= float(self.average_iterates_from) < 1.0:
            raise ValueError(f"average_iterates_from must be in [0, 1), got {self.average_iterates_from}")
        if self.serve_retention is not None and not 0.0 < float(self.serve_retention) <= 1.0:
            raise ValueError(f"serve_retention must be in (0, 1] or None, got {self.serve_retention}")
        if self.newest_page_share is not None and not 0.0 < float(self.newest_page_share) < 1.0:
            raise ValueError(f"newest_page_share must be in (0, 1) or None, got {self.newest_page_share}")
        validate_history_scaled_num_iter(self.num_iter, self.num_iter_per_history_line, self.max_num_iter)

    def to_training_overrides(self) -> dict:
        return {
            "lr": float(self.lr),
            "num_iter": int(self.num_iter),
            "adam": str(self.optimizer).strip().lower() == "adam",
        }

    def to_dict(self) -> dict:
        return asdict(self)


RUNTIME_OCR_RECIPE_NAME = "improved_recipe_6"
RUNTIME_OCR_RECIPE = OcrActiveLearningRecipe()
