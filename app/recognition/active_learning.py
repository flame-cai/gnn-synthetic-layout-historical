from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    from .active_learning_recipe import history_scaled_num_iter, validate_history_scaled_num_iter
    from .lmdb_tools import create_lmdb_dataset
    from .ocr_defaults import SANSKRIT_OCR_CHARACTER_SET, _unwrap_checkpoint_payload
    from .pagexml_line_dataset import (
        MIN_FINETUNE_BASELINE_NODE_COUNT,
        PreparedPageDataset,
        baseline_node_count_for_record,
        finetune_skip_reason_for_record,
        prepare_page_line_dataset,
    )
    from .train import train
except ImportError:  # pragma: no cover - script execution fallback
    from active_learning_recipe import history_scaled_num_iter, validate_history_scaled_num_iter
    from lmdb_tools import create_lmdb_dataset
    from ocr_defaults import SANSKRIT_OCR_CHARACTER_SET, _unwrap_checkpoint_payload
    from pagexml_line_dataset import (
        MIN_FINETUNE_BASELINE_NODE_COUNT,
        PreparedPageDataset,
        baseline_node_count_for_record,
        finetune_skip_reason_for_record,
        prepare_page_line_dataset,
    )
    from train import train


def _require(name: str, value, supported) -> None:
    """Refuse a training setting the code does not implement (see OcrActiveLearningRecipe)."""
    if value != supported:
        raise ValueError(f"Unsupported {name}: {value!r} (only {supported!r})")


@dataclass
class FineTuneRunResult:
    step_index: int
    training_page_id: str
    training_page_ids: list[str]
    base_checkpoint: str
    output_checkpoint: str
    experiment_dir: str
    dataset_root: str
    lmdb_root: str
    train_seconds: float
    selected_best_model: str
    sibling_checkpoint_strategy: str
    selector_metrics_path: str
    selector_metrics: dict
    train_sample_count: int
    val_sample_count: int
    validation_ratio: float
    split_seed: int
    width_policy: str
    oversampling_policy: str
    augmentation_policy: str
    lr_scheduler: str
    optimizer_name: str
    background_plus_rotation_variant_count: int
    shuffle_train_each_epoch: bool
    logical_train_sample_count: int
    logical_val_sample_count: int
    train_materialized_count: int
    val_materialized_count: int
    train_variant_labels: list[str]
    val_variant_labels: list[str]
    dataset_manifest_path: str
    dataset_manifest: dict
    train_options: dict
    training_summary: dict
    freeze_batchnorm: bool = False
    update_retention: float = 1.0
    # the selected sibling checkpoint before update_retention scaled it (None at 1.0)
    unscaled_checkpoint: str | None = None
    serve_retention: float | None = None
    # the checkpoint predictions use: output_checkpoint, or with serve_retention the
    # parent plus that share of the update (the next step continues from output_checkpoint)
    served_checkpoint: str | None = None
    replay_all_history: bool = False
    newest_page_share: float | None = None
    validate_at_checks: bool = True
    num_iter_per_history_line: int | None = None
    max_num_iter: int | None = None


def prepare_page_datasets(
    images_dir: str | Path,
    pagexml_dir: str | Path,
    page_ids,
    output_root: str | Path,
    heatmaps_dir: str | Path | None = None,
    geometry_source: str = "pagexml_coords",
    segmentation_args: dict | None = None,
    line_segmentation_strategy_name: str | None = None,
    line_segmentation_metadata_dir: str | Path | None = None,
    line_segmentation_metadata_resolver=None,
):
    images_dir = Path(images_dir)
    pagexml_dir = Path(pagexml_dir)
    heatmaps_dir = Path(heatmaps_dir) if heatmaps_dir is not None else None
    line_segmentation_metadata_dir = (
        Path(line_segmentation_metadata_dir)
        if line_segmentation_metadata_dir is not None
        else None
    )
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    prepared = {}
    for page_id in page_ids:
        xml_path = pagexml_dir / f"{page_id}.xml"
        image_path = images_dir / f"{page_id}.jpg"
        if not image_path.exists():
            matches = list(images_dir.glob(f"{page_id}.*"))
            if not matches:
                raise FileNotFoundError(f"Image not found for page {page_id} in {images_dir}")
            image_path = matches[0]

        heatmap_path = None
        if heatmaps_dir is not None:
            heatmap_path = heatmaps_dir / f"{page_id}.jpg"
            if not heatmap_path.exists():
                matches = list(heatmaps_dir.glob(f"{page_id}.*"))
                if not matches:
                    raise FileNotFoundError(f"Heatmap not found for page {page_id} in {heatmaps_dir}")
                heatmap_path = matches[0]

        metadata_path = None
        if line_segmentation_metadata_resolver is not None:
            metadata_path = line_segmentation_metadata_resolver(page_id)
        elif line_segmentation_metadata_dir is not None:
            candidate = line_segmentation_metadata_dir / f"{page_id}_line_segmentation_metadata.json"
            metadata_path = candidate if candidate.exists() else None

        page_output_root = output_root / page_id
        prepared[page_id] = prepare_page_line_dataset(
            xml_path,
            image_path,
            page_output_root,
            heatmap_path=heatmap_path,
            geometry_source=geometry_source,
            segmentation_args=segmentation_args,
            line_segmentation_strategy_name=line_segmentation_strategy_name,
            line_segmentation_metadata_path=metadata_path,
        )

    return prepared


def _normalize_prepared_pages(prepared_pages) -> list[PreparedPageDataset]:
    if isinstance(prepared_pages, dict):
        return list(prepared_pages.values())
    return list(prepared_pages)


def _build_finetune_options(base_checkpoint, lmdb_root, experiment_dir, **overrides):
    options = {
        "exp_name": experiment_dir.name,
        "experiment_dir": str(experiment_dir.resolve()),
        "train_data": str(lmdb_root.resolve()),
        "valid_data": str((lmdb_root / "val").resolve()),
        "manualSeed": 1111,
        "workers": 0,
        "batch_size": 1,
        "num_iter": 100,
        "valInterval": 5,
        "saved_model": str(Path(base_checkpoint).resolve()),
        "FT": True,
        "adam": False,
        "lr": 0.8,
        "beta1": 0.9,
        "rho": 0.95,
        "eps": 1e-8,
        "grad_clip": 5,
        "baiduCTC": False,
        "select_data": "train",
        "batch_ratio": "1",
        "total_data_usage_ratio": "1.0",
        "batch_max_length": 250,
        "imgH": 50,
        "imgW": 2000,
        "rgb": False,
        "character": SANSKRIT_OCR_CHARACTER_SET,
        "sensitive": False,
        "PAD": True,
        "width_policy": "batch_max_pad",
        "data_filtering_off": True,
        "lr_scheduler": "none",
        "optimizer_name": "adadelta",
        "background_plus_rotation_variant_count": 1,
        "shuffle_train_each_epoch": True,
        "freeze_batchnorm": False,
        "online_augmentation": "random_affine_warp",
        "validate_at_checks": False,
        "Transformation": None,
        "FeatureExtraction": "ResNet",
        "SequenceModeling": "BiLSTM",
        "Prediction": "CTC",
        "num_fiducial": 20,
        "input_channel": 1,
        "output_channel": 512,
        "hidden_size": 512,
    }
    options.update(overrides)
    return SimpleNamespace(**options)


def _collect_finetune_corpus_samples(prepared_pages: list[PreparedPageDataset]) -> tuple[list[dict], list[dict]]:
    samples = []
    skipped = []
    for prepared_page in prepared_pages:
        dataset_root = Path(prepared_page.finetune_dataset_dir)
        for record in prepared_page.records:
            if not record.flat_image_rel_path:
                continue
            source_path = dataset_root / record.flat_image_rel_path
            if not source_path.exists():
                continue
            target_name = f"{prepared_page.page_id}__{Path(record.flat_image_rel_path).name}"
            skip_reason = finetune_skip_reason_for_record(record)
            if skip_reason is not None:
                skipped.append(
                    {
                        "page_id": prepared_page.page_id,
                        "line_id": record.line_id,
                        "line_custom": record.line_custom,
                        "target_name": target_name,
                        "baseline_node_count": baseline_node_count_for_record(record),
                        "reason": skip_reason,
                    }
                )
                continue
            samples.append(
                {
                    "page_id": prepared_page.page_id,
                    "line_id": record.line_id,
                    "line_custom": record.line_custom,
                    "source_path": source_path,
                    "label": record.text,
                    "target_name": target_name,
                    "baseline_node_count": baseline_node_count_for_record(record),
                }
            )
    return samples, skipped


def _select_incremental_training_samples(
    prepared_pages: list[PreparedPageDataset],
    history_source_pages: list[PreparedPageDataset] | None = None,
):
    """The newest page's fine-tuning lines plus every line of the previously corrected pages."""
    current_pages = _normalize_prepared_pages(prepared_pages)
    current_page_samples, current_skipped_samples = _collect_finetune_corpus_samples(current_pages)
    if not current_page_samples:
        raise ValueError(
            "No fine-tuning-eligible prepared line samples were found for current OCR fine-tuning pages "
            f"(skipped {len(current_skipped_samples)} one- or two-node line samples)."
        )
    current_samples = [
        {**sample, "sample_origin": "current_page"}
        for sample in current_page_samples
    ]

    history_pages = _normalize_prepared_pages(history_source_pages or [])
    history_source_samples = []
    history_skipped_samples = []
    if history_pages:
        history_source_samples, history_skipped_samples = _collect_finetune_corpus_samples(history_pages)

    selected_history_samples = [
        {**sample, "sample_origin": "history_sample"}
        for sample in history_source_samples
    ]
    selected_samples = current_samples + selected_history_samples
    if not selected_samples:
        raise ValueError("No prepared line samples were found for OCR fine-tuning.")

    selected_page_ids = list(dict.fromkeys(sample["page_id"] for sample in selected_samples))
    sampled_history_page_ids = list(dict.fromkeys(sample["page_id"] for sample in selected_history_samples))

    return selected_samples, {
        "page_ids": selected_page_ids,
        "current_page_ids": [page.page_id for page in current_pages],
        "current_page_line_count": len(current_samples),
        "current_page_source_line_count": len(current_samples) + len(current_skipped_samples),
        "current_page_skipped_finetune_line_count": len(current_skipped_samples),
        "current_page_skipped_finetune_line_refs": current_skipped_samples,
        "history_source_page_ids": [page.page_id for page in history_pages],
        "history_source_line_count": len(history_source_samples),
        "history_source_total_line_count": len(history_source_samples) + len(history_skipped_samples),
        "history_source_skipped_finetune_line_count": len(history_skipped_samples),
        "history_source_skipped_finetune_line_refs": history_skipped_samples,
        "history_sample_requested_count": len(history_source_samples),
        "history_sample_line_count": len(selected_history_samples),
        "history_sample_seed": None,
        "history_sample_page_ids": sampled_history_page_ids,
        "history_sample_line_refs": [
            {
                "page_id": sample["page_id"],
                "line_id": sample["line_id"],
                "line_custom": sample["line_custom"],
                "target_name": sample["target_name"],
            }
            for sample in selected_history_samples
        ],
        "finetune_line_filter": {
            "min_baseline_node_count": MIN_FINETUNE_BASELINE_NODE_COUNT,
            "current_page_eligible_line_count": len(current_samples),
            "current_page_skipped_line_count": len(current_skipped_samples),
            "history_source_eligible_line_count": len(history_source_samples),
            "history_source_skipped_line_count": len(history_skipped_samples),
            "skipped_line_count": len(current_skipped_samples) + len(history_skipped_samples),
            "skipped_line_refs": current_skipped_samples + history_skipped_samples,
        },
    }


def _split_corpus_samples(samples, validation_ratio, split_seed):
    shuffled = list(samples)
    random.Random(split_seed).shuffle(shuffled)

    if validation_ratio <= 0:
        return shuffled, shuffled

    if len(shuffled) == 1:
        return shuffled, shuffled

    val_count = max(1, int(round(len(shuffled) * validation_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_samples = shuffled[:val_count]
    train_samples = shuffled[val_count:]
    return train_samples, val_samples


def _build_materialized_name(sample, replication_index: int) -> str:
    original = Path(sample["target_name"])
    if replication_index == 0:
        return original.name
    return f"{original.stem}__r{replication_index + 1}{original.suffix or '.png'}"


def _materialize_split_dataset(
    dataset_root: Path,
    split_name: str,
    samples,
    replication_lookup: dict[str, int] | None = None,
):
    """Copy each sample's crop into dataset_root/split_name (replicated per
    replication_lookup) and write its gt_<split_name>.txt. Every copy is the "base" variant:
    augmentation is drawn online by the training loader."""
    split_dir = dataset_root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    gt_lines = []
    count = 0

    for sample in samples:
        replications = int((replication_lookup or {}).get(sample["target_name"], 1))
        replications = max(1, replications)

        for replication_index in range(replications):
            target_rel_path = Path(split_name) / _build_materialized_name(sample, replication_index)
            target_abs_path = dataset_root / target_rel_path
            target_abs_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sample["source_path"], target_abs_path)
            gt_lines.append(f"{target_rel_path.as_posix()}\t{sample['label']}")
            count += 1

    gt_path = dataset_root / f"gt_{split_name}.txt"
    gt_path.write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""), encoding="utf-8")
    return {
        "gt_path": gt_path,
        "count": count,
        "variant_labels": ["base"] if count else [],
        "variant_counts": {"base": count} if count else {},
    }


def _write_selector_metrics(selector_output_path: str | Path | None, payload: dict) -> None:
    if selector_output_path is None:
        return
    selector_output_path = Path(selector_output_path)
    selector_output_path.parent.mkdir(parents=True, exist_ok=True)
    selector_output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def choose_sibling_checkpoint(
    experiment_dir: str | Path,
    selector_output_path: str | Path | None = None,
):
    """The training run's result: the mean of its late iterates (iterate_average.pth, written by
    train.train). Writes the choice to selector_output_path."""
    experiment_dir = Path(experiment_dir)
    chosen_checkpoint = experiment_dir / "iterate_average.pth"
    if not chosen_checkpoint.exists():
        raise FileNotFoundError(f"No iterate average was written to {experiment_dir}")
    payload = {
        "selection_strategy": "iterate_average",
        "selector_metric": None,
        "candidates": {"iterate_average.pth": {"checkpoint_path": str(chosen_checkpoint.resolve())}},
        "chosen_file": "iterate_average.pth",
        "chosen_checkpoint": str(chosen_checkpoint.resolve()),
        "reason": "Configured sibling checkpoint strategy uses the mean of the late iterates.",
    }
    _write_selector_metrics(selector_output_path, payload)
    return chosen_checkpoint, "iterate_average.pth", payload


def prepare_incremental_finetune_dataset(
    prepared_pages: list[PreparedPageDataset],
    output_root: str | Path,
    validation_ratio: float = 0.0,
    split_seed: int = 42,
    oversampling_policy: str = "none",
    augmentation_policy: str = "random_affine_warp",
    background_plus_rotation_variant_count: int = 10,
    shuffle_train_each_epoch: bool = True,
    optimizer_name: str = "adadelta",
    history_source_pages: list[PreparedPageDataset] | None = None,
    replay_all_history: bool = True,
    newest_page_share: float | None = None,
):
    """The step's training (and validation) crops, gt files and manifest under output_root.
    The policy arguments are the recipe's and are recorded in the manifest."""
    _require("oversampling policy", oversampling_policy, "none")
    # applied online by the training loader (dataset.RandomLineAffine); nothing extra is materialized
    _require("augmentation policy", augmentation_policy, "random_affine_warp")
    _require("optimizer", optimizer_name, "adadelta")
    _require("replay_all_history", replay_all_history, True)
    if newest_page_share is not None and not 0.0 < float(newest_page_share) < 1.0:
        raise ValueError(f"newest_page_share must be in (0, 1) or None, got {newest_page_share}")
    background_plus_rotation_variant_count = max(0, int(background_plus_rotation_variant_count))

    output_root = Path(output_root)
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    samples, selection_metadata = _select_incremental_training_samples(
        prepared_pages,
        history_source_pages=history_source_pages,
    )
    replication_lookup = {sample["target_name"]: 1 for sample in samples}

    train_samples, val_samples = _split_corpus_samples(samples, validation_ratio, split_seed)
    newest_page_copies = 1
    if newest_page_share is not None:
        # replicate the newest page's lines so they make up about newest_page_share of the
        # training draws, whatever the amount of replayed history
        newest = [sample for sample in train_samples if sample.get("sample_origin") == "current_page"]
        history_count = len(train_samples) - len(newest)
        share = float(newest_page_share)
        newest_page_copies = max(1, round(share / (1.0 - share) * history_count / max(len(newest), 1)))
        for sample in newest:
            replication_lookup[sample["target_name"]] *= newest_page_copies
    train_materialized = _materialize_split_dataset(
        output_root,
        "train",
        train_samples,
        replication_lookup=replication_lookup,
    )
    val_materialized = _materialize_split_dataset(
        output_root,
        "val",
        val_samples,
        replication_lookup={sample["target_name"]: 1 for sample in val_samples},
    )

    manifest = {
        "page_ids": selection_metadata["page_ids"],
        "current_page_ids": selection_metadata["current_page_ids"],
        "current_page_line_count": selection_metadata["current_page_line_count"],
        "current_page_source_line_count": selection_metadata["current_page_source_line_count"],
        "current_page_skipped_finetune_line_count": selection_metadata["current_page_skipped_finetune_line_count"],
        "current_page_skipped_finetune_line_refs": selection_metadata["current_page_skipped_finetune_line_refs"],
        "history_source_page_ids": selection_metadata["history_source_page_ids"],
        "history_source_line_count": selection_metadata["history_source_line_count"],
        "history_source_total_line_count": selection_metadata["history_source_total_line_count"],
        "history_source_skipped_finetune_line_count": selection_metadata["history_source_skipped_finetune_line_count"],
        "history_source_skipped_finetune_line_refs": selection_metadata["history_source_skipped_finetune_line_refs"],
        "history_sample_requested_count": selection_metadata["history_sample_requested_count"],
        "history_sample_line_count": selection_metadata["history_sample_line_count"],
        "history_sample_seed": selection_metadata["history_sample_seed"],
        "history_sample_page_ids": selection_metadata["history_sample_page_ids"],
        "history_sample_line_refs": selection_metadata["history_sample_line_refs"],
        "replay_all_history": bool(replay_all_history),
        "newest_page_share": newest_page_share,
        "newest_page_copies": newest_page_copies,
        "num_samples": len(samples),
        "logical_train_sample_count": len(train_samples),
        "logical_val_sample_count": len(val_samples),
        "train_sample_count": len(train_samples),
        "val_sample_count": len(val_samples),
        "train_materialized_count": train_materialized["count"],
        "val_materialized_count": val_materialized["count"],
        "effective_train_materialized_count": train_materialized["count"],
        "effective_val_materialized_count": val_materialized["count"],
        "validation_ratio": validation_ratio,
        "split_seed": split_seed,
        "oversampling_policy": oversampling_policy,
        "augmentation_policy": augmentation_policy,
        "background_plus_rotation_variant_count": background_plus_rotation_variant_count,
        "shuffle_train_each_epoch": bool(shuffle_train_each_epoch),
        "optimizer_name": optimizer_name,
        "train_gt_path": str(train_materialized["gt_path"].resolve()),
        "val_gt_path": str(val_materialized["gt_path"].resolve()),
        "train_variant_labels": train_materialized["variant_labels"],
        "val_variant_labels": val_materialized["variant_labels"],
        "train_variant_counts": train_materialized["variant_counts"],
        "val_variant_counts": val_materialized["variant_counts"],
        "difficulty_scores": {},
        "replication_lookup": replication_lookup,
        "finetune_line_filter": selection_metadata["finetune_line_filter"],
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "dataset_root": output_root,
        "manifest_path": manifest_path,
        "train_gt_path": train_materialized["gt_path"],
        "val_gt_path": val_materialized["gt_path"],
        "train_sample_count": train_materialized["count"],
        "val_sample_count": val_materialized["count"],
        "logical_train_sample_count": len(train_samples),
        "logical_val_sample_count": len(val_samples),
        "train_materialized_count": train_materialized["count"],
        "val_materialized_count": val_materialized["count"],
        "train_variant_labels": train_materialized["variant_labels"],
        "val_variant_labels": val_materialized["variant_labels"],
        "manifest": manifest,
    }


def retain_checkpoint_update(
    parent_checkpoint: str | Path,
    tuned_checkpoint: str | Path,
    retention: float,
    output_path: str | Path,
) -> Path:
    """Write parent + retention * (tuned - parent), tensor by tensor.

    Integer buffers (BatchNorm's num_batches_tracked) are copied from the tuned
    checkpoint. Keys are matched with or without the DataParallel "module." prefix,
    and written in the tuned checkpoint's form.
    """
    strip = lambda key: key[len("module."):] if key.startswith("module.") else key  # noqa: E731
    load = lambda path: _unwrap_checkpoint_payload(torch.load(str(path), map_location="cpu"))  # noqa: E731
    parent = {strip(key): value for key, value in load(parent_checkpoint).items()}
    tuned = load(tuned_checkpoint)
    if set(parent) != {strip(key) for key in tuned}:
        raise ValueError(f"{parent_checkpoint} and {tuned_checkpoint} hold different parameters")
    mixed = {}
    for key, value in tuned.items():
        base = parent[strip(key)]
        mixed[key] = base + retention * (value - base) if value.is_floating_point() else value
    output_path = Path(output_path)
    torch.save(mixed, output_path)
    return output_path


def fine_tune_checkpoint_on_pages(
    prepared_pages: list[PreparedPageDataset],
    base_checkpoint: str | Path,
    output_root: str | Path,
    step_index: int,
    validation_ratio: float = 0.0,
    split_seed: int = 42,
    oversampling_policy: str = "none",
    augmentation_policy: str = "random_affine_warp",
    history_source_pages: list[PreparedPageDataset] | None = None,
    sibling_checkpoint_strategy: str = "iterate_average",
    update_retention: float = 1.0,
    average_iterates_from: float = 0.5,
    serve_retention: float | None = None,
    replay_all_history: bool = True,
    newest_page_share: float | None = None,
    validate_at_checks: bool = False,
    num_iter_per_history_line: int | None = None,
    max_num_iter: int | None = None,
    **training_overrides,
):
    """One OCR fine-tuning step from base_checkpoint (see OcrActiveLearningRecipe): prepare the
    dataset, train, keep the iterate average scaled by update_retention (and a served
    checkpoint scaled by serve_retention), and write fine_tune_metadata.json."""
    update_retention = float(update_retention)
    if not 0.0 < update_retention <= 1.0:
        raise ValueError(f"update_retention must be in (0, 1], got {update_retention}")
    if serve_retention is not None and not 0.0 < float(serve_retention) <= 1.0:
        raise ValueError(f"serve_retention must be in (0, 1] or None, got {serve_retention}")
    _require("sibling checkpoint strategy", sibling_checkpoint_strategy, "iterate_average")
    _require("validate_at_checks", validate_at_checks, False)
    _require("oversampling policy", oversampling_policy, "none")
    _require("augmentation policy", augmentation_policy, "random_affine_warp")
    _require("replay_all_history", replay_all_history, True)
    _require("optimizer", training_overrides.get("optimizer_name", "adam" if training_overrides.get("adam") else "adadelta"), "adadelta")
    _require("lr scheduler", training_overrides.get("lr_scheduler", "none"), "none")
    validate_history_scaled_num_iter(training_overrides.get("num_iter", 0), num_iter_per_history_line, max_num_iter)
    output_root = Path(output_root)
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    training_overrides = dict(training_overrides)
    width_policy = training_overrides.get("width_policy", "batch_max_pad")
    lr_scheduler = "none"
    optimizer_name = "adadelta"
    background_plus_rotation_variant_count = max(
        0,
        int(training_overrides.get("background_plus_rotation_variant_count", 1)),
    )
    shuffle_train_each_epoch = bool(training_overrides.get("shuffle_train_each_epoch", True))
    training_overrides["optimizer_name"] = optimizer_name
    training_overrides["adam"] = False
    training_overrides["background_plus_rotation_variant_count"] = background_plus_rotation_variant_count
    training_overrides["shuffle_train_each_epoch"] = shuffle_train_each_epoch
    training_overrides["average_iterates_from"] = float(average_iterates_from)
    training_overrides["validate_at_checks"] = False
    training_overrides["online_augmentation"] = augmentation_policy

    dataset_bundle = prepare_incremental_finetune_dataset(
        prepared_pages,
        output_root / "dataset",
        validation_ratio=validation_ratio,
        split_seed=split_seed,
        oversampling_policy=oversampling_policy,
        augmentation_policy=augmentation_policy,
        background_plus_rotation_variant_count=background_plus_rotation_variant_count,
        shuffle_train_each_epoch=shuffle_train_each_epoch,
        optimizer_name=optimizer_name,
        history_source_pages=history_source_pages,
        replay_all_history=replay_all_history,
        newest_page_share=newest_page_share,
    )
    dataset_root = Path(dataset_bundle["dataset_root"])

    lmdb_root = output_root / "lmdb"
    create_lmdb_dataset(dataset_root, dataset_bundle["train_gt_path"], lmdb_root / "train", check_valid=False)
    create_lmdb_dataset(dataset_root, dataset_bundle["val_gt_path"], lmdb_root / "val", check_valid=False)

    experiment_dir = output_root / "training_run"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    options = _build_finetune_options(base_checkpoint, lmdb_root, experiment_dir, **training_overrides)
    options.num_iter = history_scaled_num_iter(
        options.num_iter,
        dataset_bundle["manifest"]["history_source_line_count"],
        num_iter_per_history_line,
        max_num_iter,
    )

    start_time = time.perf_counter()
    training_summary = train(options)
    train_seconds = time.perf_counter() - start_time

    selector_metrics_path = output_root / "selector_metrics.json"
    selected_checkpoint, selected_best_model, selector_metrics = choose_sibling_checkpoint(
        experiment_dir,
        selector_output_path=selector_metrics_path,
    )
    unscaled_checkpoint = None
    if update_retention < 1.0:
        unscaled_checkpoint = selected_checkpoint
        selected_checkpoint = retain_checkpoint_update(
            base_checkpoint,
            selected_checkpoint,
            update_retention,
            experiment_dir / "retained_update.pth",
        )
    served_checkpoint = selected_checkpoint
    if serve_retention is not None and float(serve_retention) != update_retention:
        served_checkpoint = retain_checkpoint_update(
            base_checkpoint,
            unscaled_checkpoint or selected_checkpoint,
            float(serve_retention),
            experiment_dir / "served_update.pth",
        )

    training_page_ids = list(dataset_bundle["manifest"]["page_ids"])
    metadata = FineTuneRunResult(
        step_index=step_index,
        training_page_id=prepared_pages[-1].page_id,
        training_page_ids=training_page_ids,
        base_checkpoint=str(Path(base_checkpoint).resolve()),
        output_checkpoint=str(selected_checkpoint.resolve()),
        experiment_dir=str(experiment_dir.resolve()),
        dataset_root=str(dataset_root.resolve()),
        lmdb_root=str(lmdb_root.resolve()),
        train_seconds=train_seconds,
        selected_best_model=selected_best_model,
        sibling_checkpoint_strategy=sibling_checkpoint_strategy,
        selector_metrics_path=str(selector_metrics_path.resolve()),
        selector_metrics=selector_metrics,
        train_sample_count=dataset_bundle["train_sample_count"],
        val_sample_count=dataset_bundle["val_sample_count"],
        validation_ratio=validation_ratio,
        split_seed=split_seed,
        width_policy=width_policy,
        oversampling_policy=oversampling_policy,
        augmentation_policy=augmentation_policy,
        lr_scheduler=lr_scheduler,
        optimizer_name=optimizer_name,
        background_plus_rotation_variant_count=background_plus_rotation_variant_count,
        shuffle_train_each_epoch=shuffle_train_each_epoch,
        logical_train_sample_count=dataset_bundle["logical_train_sample_count"],
        logical_val_sample_count=dataset_bundle["logical_val_sample_count"],
        train_materialized_count=dataset_bundle["train_materialized_count"],
        val_materialized_count=dataset_bundle["val_materialized_count"],
        train_variant_labels=dataset_bundle["train_variant_labels"],
        val_variant_labels=dataset_bundle["val_variant_labels"],
        dataset_manifest_path=str(Path(dataset_bundle["manifest_path"]).resolve()),
        dataset_manifest=dataset_bundle["manifest"],
        train_options={key: value for key, value in vars(options).items()},
        training_summary=training_summary,
        freeze_batchnorm=bool(getattr(options, "freeze_batchnorm", False)),
        update_retention=update_retention,
        unscaled_checkpoint=str(unscaled_checkpoint.resolve()) if unscaled_checkpoint else None,
        serve_retention=float(serve_retention) if serve_retention is not None else None,
        served_checkpoint=str(Path(served_checkpoint).resolve()),
        replay_all_history=bool(replay_all_history),
        newest_page_share=float(newest_page_share) if newest_page_share is not None else None,
        validate_at_checks=bool(validate_at_checks),
        num_iter_per_history_line=int(num_iter_per_history_line) if num_iter_per_history_line is not None else None,
        max_num_iter=int(max_num_iter) if max_num_iter is not None else None,
    )

    metadata_path = output_root / "fine_tune_metadata.json"
    metadata_path.write_text(json.dumps(asdict(metadata), indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata
