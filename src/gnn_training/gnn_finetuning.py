"""Manuscript-local GNN fine-tuning for the app's layout active learning.

`app/layout_active_learning_runtime.py` calls this from its isolated job
process: a per-save step (`augment_corrected_graph_page` +
`fine_tune_gnn_checkpoint`) or a pooled backfill/rebase
(`run_pooled_gnn_finetuning`), both configured by
`app/pretrained_gnn/gnn_active_learning.yaml`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import multiprocessing
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import yaml
from torch.optim.lr_scheduler import LambdaLR
from torch_geometric.loader import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
SYNTHETIC_DATA_ROOT = SRC_ROOT / "synthetic_data_gen"
GNN_DATA_PREPARATION_ROOT = SRC_ROOT / "gnn_training" / "gnn_data_preparation"
for import_root in (SRC_ROOT, SYNTHETIC_DATA_ROOT, GNN_DATA_PREPARATION_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from gnn_training.gnn_data_preparation.config_models import DatasetCreationConfig
from gnn_training.gnn_data_preparation.main_create_dataset import process_page
from gnn_training.training.engine import evaluate, train_one_epoch
from gnn_training.training.utils import FocalLoss, get_device, set_seed
from synthetic_data_gen.augment import _augment_single_instance
from synthetic_data_gen.manuscript_generator.configs.augmentation_config import (
    AugmentationConfig,
)


LOGGER = logging.getLogger(__name__)
GNN_FINETUNING_SCHEMA_VERSION = 2
TRAINABLE_SCOPE_FULL_MODEL = "full_model"
TRAINABLE_SCOPE_HEAD_AND_FINAL_GNN_LAYER = (
    "edge_classifier_head_and_final_gnn_layer"
)


@dataclass(frozen=True)
class GNNFineTuningRecipe:
    config_path: Path
    augmentation_config_path: Path
    preprocessing_config_path: Path
    history_replay_ratio: float
    expected_model_class: str
    expected_backbone_class: str
    trainable_scope: str
    deleted_node_supervision: dict
    augmentation_config: AugmentationConfig
    preprocessing_config: DatasetCreationConfig
    training_config: dict

    @property
    def augmentations_per_page(self) -> int:
        return int(self.augmentation_config.general.num_augmentations_per_sample)

    def metadata(self) -> dict:
        return {
            "schema_version": GNN_FINETUNING_SCHEMA_VERSION,
            "config_path": str(self.config_path.resolve()),
            "config_sha256": _sha256(self.config_path),
            "augmentation_config_path": str(self.augmentation_config_path.resolve()),
            "augmentation_config_sha256": _sha256(self.augmentation_config_path),
            "preprocessing_config_path": str(self.preprocessing_config_path.resolve()),
            "preprocessing_config_sha256": _sha256(self.preprocessing_config_path),
            "augmentations_per_page": self.augmentations_per_page,
            "history_replay_ratio": self.history_replay_ratio,
            "expected_model_class": self.expected_model_class,
            "expected_backbone_class": self.expected_backbone_class,
            "trainable_scope": self.trainable_scope,
            "deleted_node_supervision": dict(self.deleted_node_supervision),
            "training_params": dict(self.training_config["training_params"]),
            "checkpoint_metric": self.training_config["checkpoint_metric"],
        }


@dataclass(frozen=True)
class GNNStepResult:
    output_checkpoint: Path
    metadata_path: Path
    selected_epoch: int
    selected_metric: float


@dataclass(frozen=True)
class GNNPooledResult:
    """One checkpoint trained over every supplied page at once.

    When all corrected pages are already in hand -- a backfill or rebase --
    every page contributes all of its augmentations to every epoch and the
    history-replay subsample is not used.
    """

    output_checkpoint: Path
    metadata_path: Path
    summary_path: Path
    selected_epoch: int
    selected_metric: float
    page_ids: tuple[str, ...]
    training_sample_count: int
    recipe: GNNFineTuningRecipe


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _load_yaml_mapping(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return payload


def _resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_gnn_finetuning_recipe(config_path: str | Path) -> GNNFineTuningRecipe:
    path = _resolve_repo_path(config_path)
    payload = _load_yaml_mapping(path)
    schema_version = int(payload.get("schema_version", 0))
    if schema_version != GNN_FINETUNING_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported GNN fine-tuning config schema {schema_version}: {path}"
        )

    augmentation_path = _resolve_repo_path(payload["augmentation_config"])
    preprocessing_path = _resolve_repo_path(payload["preprocessing_config"])
    for referenced_path in (augmentation_path, preprocessing_path):
        if not referenced_path.is_file():
            raise FileNotFoundError(f"GNN fine-tuning config file not found: {referenced_path}")

    augmentation_config = AugmentationConfig(
        **_load_yaml_mapping(augmentation_path)
    )
    preprocessing_config = DatasetCreationConfig(
        **_load_yaml_mapping(preprocessing_path)
    )
    training_config = {
        "device": payload.get("device", "auto"),
        "random_seed": int(payload["random_seed"]),
        "checkpoint_metric": str(payload["checkpoint_metric"]),
        "training_params": dict(payload["training_params"]),
    }
    history_replay_ratio = float(payload["history_replay_ratio"])
    expected_model_class = str(payload["expected_model_class"])
    expected_backbone_class = str(payload["expected_backbone_class"])
    trainable_scope = str(payload["trainable_scope"])
    if bool(dict(payload["deleted_node_supervision"]).get("enabled", False)):
        raise ValueError(
            f"deleted_node_supervision is not supported; set enabled: false in {path}."
        )
    deleted_node_supervision = {"enabled": False}

    if augmentation_config.general.num_augmentations_per_sample != 50:
        raise ValueError(
            "GNN fine-tuning requires exactly 50 "
            f"augmentations per page; {augmentation_path} specifies "
            f"{augmentation_config.general.num_augmentations_per_sample}."
        )
    if not 0.0 <= history_replay_ratio <= 1.0:
        raise ValueError("history_replay_ratio must be between 0.0 and 1.0.")
    if trainable_scope not in {
        TRAINABLE_SCOPE_FULL_MODEL,
        TRAINABLE_SCOPE_HEAD_AND_FINAL_GNN_LAYER,
    }:
        raise ValueError(
            f"Unsupported GNN trainable_scope {trainable_scope!r}."
        )
    required_training_keys = {
        "epochs",
        "batch_size",
        "learning_rate",
        "optimizer",
        "imbalance_handler",
    }
    missing_training_keys = required_training_keys - set(
        training_config.get("training_params") or {}
    )
    if missing_training_keys:
        raise ValueError(
            f"Missing GNN training parameters in {path}: "
            f"{sorted(missing_training_keys)}"
        )

    return GNNFineTuningRecipe(
        config_path=path,
        augmentation_config_path=augmentation_path,
        preprocessing_config_path=preprocessing_path,
        history_replay_ratio=history_replay_ratio,
        expected_model_class=expected_model_class,
        expected_backbone_class=expected_backbone_class,
        trainable_scope=trainable_scope,
        deleted_node_supervision=deleted_node_supervision,
        augmentation_config=augmentation_config,
        preprocessing_config=preprocessing_config,
        training_config=training_config,
    )


def _corrected_graph_source_paths(source_dir: Path, page_id: str) -> dict[str, Path]:
    paths = {
        "dims": source_dir / f"{page_id}_dims.txt",
        "inputs_normalized": source_dir / f"{page_id}_inputs_normalized.txt",
        "inputs_unnormalized": source_dir / f"{page_id}_inputs_unnormalized.txt",
        "labels_textline": source_dir / f"{page_id}_labels_textline.txt",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Corrected GNN supervision is incomplete for page {page_id}: {missing}"
        )
    return paths


def _augmentation_output_is_valid(
    *,
    output_dir: Path,
    manifest_path: Path,
    page_id: str,
    expected_ids: tuple[str, ...],
    recipe: GNNFineTuningRecipe,
    source_hashes: dict[str, str],
) -> bool:
    if not manifest_path.is_file():
        return False
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if payload.get("page_id") != page_id:
        return False
    if payload.get("augmentation_config_sha256") != _sha256(
        recipe.augmentation_config_path
    ):
        return False
    if payload.get("source_sha256") != source_hashes:
        return False
    if tuple(payload.get("augmented_page_ids") or ()) != expected_ids:
        return False
    suffixes = (
        "_dims.txt",
        "_inputs_normalized.txt",
        "_inputs_unnormalized.txt",
        "_labels_textline.txt",
    )
    return all(
        (output_dir / f"{augmented_id}{suffix}").is_file()
        for augmented_id in expected_ids
        for suffix in suffixes
    )


def augment_corrected_graph_page(
    *,
    page_id: str,
    page_index: int,
    source_dir: Path,
    output_dir: Path,
    recipe: GNNFineTuningRecipe,
) -> tuple[str, ...]:
    """Generate the exact 50 configured variants for one corrected training page."""
    source_paths = _corrected_graph_source_paths(source_dir, page_id)
    source_hashes = {
        name: _sha256(path) for name, path in sorted(source_paths.items())
    }
    count = recipe.augmentations_per_page
    expected_ids = tuple(f"{page_id}_{index}" for index in range(count))
    manifest_path = output_dir / "augmentation_manifest.json"
    if output_dir.exists():
        if _augmentation_output_is_valid(
            output_dir=output_dir,
            manifest_path=manifest_path,
            page_id=page_id,
            expected_ids=expected_ids,
            recipe=recipe,
            source_hashes=source_hashes,
        ):
            return expected_ids
        if any(output_dir.iterdir()):
            raise RuntimeError(
                "Refusing to mix stale GNN augmentation artifacts. Use a new "
                f"output root or inspect: {output_dir}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(recipe.augmentation_config.general.base_seed)
    tasks = [
        (
            page_id,
            page_index,
            augmentation_index,
            base_seed + page_index * count + augmentation_index,
            recipe.augmentation_config,
            source_dir,
            output_dir,
        )
        for augmentation_index in range(count)
    ]
    configured_workers = int(recipe.augmentation_config.general.num_workers)
    worker_count = (
        (os.cpu_count() or 1)
        if configured_workers == -1
        else configured_workers
    )
    worker_count = max(1, min(int(worker_count), len(tasks)))
    if worker_count > 1 and multiprocessing.current_process().daemon:
        # The app runs fine-tuning inside the orchestrator's isolated (daemonic)
        # job process, and a daemonic process may not have children. Augmenting
        # one page is sub-second either way -- the pool is overhead at this
        # scale -- so fall back to serial rather than failing the job.
        LOGGER.info(
            "Augmenting page %s serially: a daemonic worker process cannot spawn a pool.",
            page_id,
        )
        worker_count = 1
    if worker_count > 1:
        context = multiprocessing.get_context("spawn" if os.name == "nt" else None)
        with context.Pool(processes=worker_count) as pool:
            results = pool.map(_augment_single_instance, tasks)
    else:
        results = [_augment_single_instance(task) for task in tasks]
    errors = [result for result in results if result is not None]
    if errors:
        raise RuntimeError(
            f"Failed to augment corrected GNN page {page_id}: {errors[:3]}"
        )

    _write_json(
        manifest_path,
        {
            "schema_version": 1,
            "page_id": page_id,
            "page_index": page_index,
            "source_dir": str(source_dir.resolve()),
            "source_sha256": source_hashes,
            "augmentation_config_path": str(
                recipe.augmentation_config_path.resolve()
            ),
            "augmentation_config_sha256": _sha256(
                recipe.augmentation_config_path
            ),
            "base_seed": base_seed,
            "augmentations_per_page": count,
            "augmented_page_ids": list(expected_ids),
        },
    )
    return expected_ids


def select_history_replay_page_ids(
    augmented_page_ids: Iterable[str],
    *,
    replay_ratio: float,
    seed: int,
) -> tuple[str, ...]:
    candidates = tuple(sorted(str(page_id) for page_id in augmented_page_ids))
    if not candidates or replay_ratio <= 0.0:
        return ()
    replay_count = min(
        len(candidates),
        max(1, int(round(len(candidates) * float(replay_ratio)))),
    )
    rng = random.Random(int(seed))
    return tuple(sorted(rng.sample(candidates, replay_count)))


def _process_graph_or_fail(
    page_id: str,
    source_dir: Path,
    preprocessing_config: DatasetCreationConfig,
):
    data = process_page(page_id, source_dir, preprocessing_config)
    if data is None:
        raise ValueError(
            f"Could not create GNN edge-classification data for {page_id} "
            f"from {source_dir}."
        )
    return data


def _loss_function(training_params: dict, training_data: list):
    imbalance_handler = str(training_params["imbalance_handler"])
    if imbalance_handler == "weighted_loss":
        labels = torch.cat([data.edge_y for data in training_data])
        positive_count = int(labels.sum().item())
        negative_count = int(labels.numel() - positive_count)
        if positive_count and negative_count:
            weights = torch.tensor(
                [
                    labels.numel() / (2 * negative_count),
                    labels.numel() / (2 * positive_count),
                ],
                dtype=torch.float32,
            )
        else:
            weights = torch.tensor([1.0, 1.0], dtype=torch.float32)
        return torch.nn.CrossEntropyLoss(weight=weights)
    if imbalance_handler == "focal_loss":
        return FocalLoss(
            alpha=float(training_params["focal_loss_alpha"]),
            gamma=float(training_params["focal_loss_gamma"]),
        )
    if imbalance_handler == "none":
        return torch.nn.CrossEntropyLoss()
    raise ValueError(f"Unknown GNN imbalance handler: {imbalance_handler}")


def _checkpoint_selection_score(value: float, mode: str) -> float:
    if mode == "max":
        return value
    if mode == "min":
        return -value
    raise ValueError(f"Unsupported early stopping mode: {mode}")


def configure_gnn_trainable_parameters(model, trainable_scope: str) -> dict:
    """Freeze the checkpoint except for the requested, architecture-checked scope."""
    if trainable_scope not in {
        TRAINABLE_SCOPE_FULL_MODEL,
        TRAINABLE_SCOPE_HEAD_AND_FINAL_GNN_LAYER,
    }:
        raise ValueError(f"Unsupported GNN trainable_scope: {trainable_scope!r}")

    predictor = getattr(model, "predictor", None)
    backbone = getattr(model, "backbone", None)
    convs = getattr(backbone, "convs", None)
    if not isinstance(predictor, torch.nn.Module):
        raise ValueError("The pretrained GNN checkpoint has no predictor module.")
    if not isinstance(convs, torch.nn.ModuleList) or not convs:
        raise ValueError(
            "The pretrained GNN backbone has no non-empty ModuleList named convs."
        )

    if trainable_scope == TRAINABLE_SCOPE_FULL_MODEL:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        allowed_prefixes = None
        trainable_final_gnn_layer_index = None
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in predictor.parameters():
            parameter.requires_grad_(True)
        for parameter in convs[-1].parameters():
            parameter.requires_grad_(True)
        allowed_prefixes = (
            "predictor.",
            f"backbone.convs.{len(convs) - 1}.",
        )
        trainable_final_gnn_layer_index = len(convs) - 1

    trainable_names = tuple(
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    unexpected_names = tuple(
        name
        for name in trainable_names
        if allowed_prefixes is not None
        and not name.startswith(allowed_prefixes)
    )
    if not trainable_names or unexpected_names:
        raise RuntimeError(
            "The requested GNN freeze scope produced an invalid trainable set: "
            f"{unexpected_names or trainable_names}."
        )
    if (
        trainable_scope == TRAINABLE_SCOPE_HEAD_AND_FINAL_GNN_LAYER
        and not any(name.startswith("predictor.") for name in trainable_names)
    ):
        raise RuntimeError("The GNN predictor has no trainable parameters.")
    if (
        trainable_scope == TRAINABLE_SCOPE_HEAD_AND_FINAL_GNN_LAYER
        and not any(
            name.startswith(allowed_prefixes[1]) for name in trainable_names
        )
    ):
        raise RuntimeError("The final GNN layer has no trainable parameters.")

    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "trainable_scope": trainable_scope,
        "message_passing_layer_count": len(convs),
        "trainable_final_gnn_layer_index": trainable_final_gnn_layer_index,
        "total_parameter_count": total_parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "frozen_parameter_count": total_parameter_count - trainable_parameter_count,
        "trainable_parameter_names": list(trainable_names),
    }


def _save_finetuned_checkpoint(
    *,
    path: Path,
    model,
    optimizer,
    epoch: int,
    metrics: dict,
    fine_tuning_metadata: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "model": model,
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "fine_tuning": fine_tuning_metadata,
        },
        path,
    )


def fine_tune_gnn_checkpoint(
    *,
    base_checkpoint: Path,
    training_data: list,
    validation_data: list,
    output_dir: Path,
    recipe: GNNFineTuningRecipe,
    step_index: int,
    current_page_id: str,
    history_page_ids: tuple[str, ...],
    training_sample_ids: tuple[str, ...],
    validation_page_ids: tuple[str, ...],
) -> GNNStepResult:
    """Continue the unchanged checkpoint model using the checked-in GNN recipe."""
    if not training_data:
        raise ValueError("GNN fine-tuning requires at least one training graph.")
    if not validation_data:
        raise ValueError("GNN fine-tuning requires fold-local validation graphs.")

    config = recipe.training_config
    training_params = config["training_params"]
    set_seed(int(config["random_seed"]) + int(step_index))
    device = get_device(config.get("device", "auto"))
    checkpoint = torch.load(
        base_checkpoint,
        map_location=device,
        weights_only=False,
    )
    model = checkpoint.get("model")
    if not isinstance(model, torch.nn.Module):
        raise ValueError(f"GNN checkpoint has no loadable model object: {base_checkpoint}")
    model_class = f"{model.__class__.__module__}.{model.__class__.__qualname__}"
    if model_class != recipe.expected_model_class:
        raise ValueError(
            "The pretrained GNN checkpoint model class does not match the "
            f"fine-tuning contract: expected {recipe.expected_model_class}, "
            f"got {model_class}."
        )
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        raise ValueError("The pretrained GNN checkpoint has no backbone.")
    backbone_class = (
        f"{backbone.__class__.__module__}.{backbone.__class__.__qualname__}"
    )
    if backbone_class != recipe.expected_backbone_class:
        raise ValueError(
            "The pretrained GNN checkpoint backbone does not match the "
            f"fine-tuning contract: expected {recipe.expected_backbone_class}, "
            f"got {backbone_class}."
        )
    model = model.to(device)
    trainable_parameter_metadata = configure_gnn_trainable_parameters(
        model,
        recipe.trainable_scope,
    )

    sample = training_data[0].to(device)
    try:
        with torch.no_grad():
            logits = model(sample.x, sample.edge_index, sample.edge_attr)
        if logits.ndim != 2 or logits.shape[0] != sample.edge_y.shape[0] or logits.shape[1] != 2:
            raise ValueError(
                f"Unexpected GNN output shape {tuple(logits.shape)} for "
                f"{sample.edge_y.shape[0]} binary edge labels."
            )
    finally:
        sample = sample.cpu()

    batch_size = int(training_params["batch_size"])
    train_loader = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    optimizer_name = str(training_params["optimizer"])
    try:
        optimizer_class = getattr(torch.optim, optimizer_name)
    except AttributeError as exc:
        raise ValueError(f"Unknown GNN optimizer: {optimizer_name}") from exc
    optimizer = optimizer_class(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=float(training_params["learning_rate"]),
    )
    loss_fn = _loss_function(training_params, training_data).to(device)

    warmup_epochs = int(training_params.get("lr_warmup_epochs", 0))
    scheduler = None
    if warmup_epochs > 0:
        scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: (
                float(epoch + 1) / float(warmup_epochs)
                if epoch < warmup_epochs
                else 1.0
            ),
        )

    checkpoint_metric = str(config["checkpoint_metric"])
    validation_metric_key = checkpoint_metric.removeprefix("val_")
    patience = int(training_params.get("early_stopping_patience", 10))
    min_delta = float(training_params.get("early_stopping_min_delta", 0.001))
    selection_mode = str(training_params.get("early_stopping_mode", "max"))
    epochs = int(training_params["epochs"])
    output_checkpoint = output_dir / "best_model.pt"
    epoch_records: list[dict] = []
    best_score = None
    best_value = None
    best_epoch = None
    epochs_without_improvement = 0

    fixed_metadata = {
        "schema_version": 1,
        "kind": "downstream_ocr_fold_local_gnn_finetune",
        "step_index": int(step_index),
        "current_page_id": current_page_id,
        "history_page_ids": list(history_page_ids),
        "training_sample_ids": list(training_sample_ids),
        "validation_page_ids": list(validation_page_ids),
        "parent_checkpoint": str(base_checkpoint.resolve()),
        "parent_checkpoint_sha256": _sha256(base_checkpoint),
        "optimizer_state_reused": False,
        "model_class": model_class,
        "backbone_class": backbone_class,
        "model_parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        **trainable_parameter_metadata,
        "recipe": recipe.metadata(),
    }

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
        )
        validation_metrics, _, _ = evaluate(
            model,
            validation_loader,
            loss_fn,
            device,
        )
        if validation_metric_key not in validation_metrics:
            raise KeyError(
                f"Configured checkpoint metric {checkpoint_metric} is unavailable; "
                f"validation produced {sorted(validation_metrics)}."
            )
        metric_value = float(validation_metrics[validation_metric_key])
        if not math.isfinite(metric_value):
            raise ValueError(
                f"Non-finite GNN checkpoint metric at epoch {epoch}: {metric_value}"
            )
        learning_rate = float(optimizer.param_groups[0]["lr"])
        epoch_records.append(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train": train_metrics,
                "validation": validation_metrics,
            }
        )

        score = _checkpoint_selection_score(metric_value, selection_mode)
        improved = best_score is None or score >= best_score + min_delta
        if improved:
            best_score = score
            best_value = metric_value
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_finetuned_checkpoint(
                path=output_checkpoint,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=validation_metrics,
                fine_tuning_metadata={
                    **fixed_metadata,
                    "selected_metric_name": checkpoint_metric,
                    "selected_metric_value": metric_value,
                },
            )
        else:
            epochs_without_improvement += 1

        if scheduler is not None:
            scheduler.step()
        if epochs_without_improvement >= patience:
            break

    if best_epoch is None or best_value is None or not output_checkpoint.is_file():
        raise RuntimeError(f"GNN fine-tuning did not produce a checkpoint: {output_dir}")
    metadata_path = _write_json(
        output_dir / "fine_tune_metadata.json",
        {
            **fixed_metadata,
            "selected_checkpoint": str(output_checkpoint.resolve()),
            "selected_checkpoint_sha256": _sha256(output_checkpoint),
            "selected_epoch": best_epoch,
            "selected_metric_name": checkpoint_metric,
            "selected_metric_value": best_value,
            "epochs_completed": len(epoch_records),
            "epoch_records": epoch_records,
        },
    )
    return GNNStepResult(
        output_checkpoint=output_checkpoint,
        metadata_path=metadata_path,
        selected_epoch=best_epoch,
        selected_metric=best_value,
    )


def run_pooled_gnn_finetuning(
    *,
    page_graph_dirs: dict,
    base_checkpoint: str | Path,
    output_root: str | Path,
    config_path: str | Path,
    step_index: int = 1,
    kind: str = "pooled_gnn_finetune",
    fine_tune_step_fn: Callable[..., GNNStepResult] | None = None,
) -> GNNPooledResult:
    """Train one checkpoint over every supplied corrected page at once.

    ``page_graph_dirs`` maps each page id to the directory holding that page's
    six ``gnn-format`` files. Pages may come from different directories, which
    is what lets the app train from per-revision snapshots rather than from
    live files a later edit could change underneath the job.

    Every page is augmented as a per-save step augments it, then all
    augmentations are pooled into a single training set and the un-augmented
    originals become the validation set. Hyperparameters are untouched: this
    changes the data schedule, not the recipe.
    """
    ordered_pages = tuple(str(page_id) for page_id in page_graph_dirs)
    if not ordered_pages:
        raise ValueError("Pooled GNN fine-tuning requires at least one corrected page.")
    base_checkpoint = Path(base_checkpoint)
    output_root = Path(output_root)
    if not base_checkpoint.is_file():
        raise FileNotFoundError(f"Parent GNN checkpoint not found: {base_checkpoint}")

    recipe = load_gnn_finetuning_recipe(config_path)
    training_graph_dirs = {page_id: Path(page_graph_dirs[page_id]) for page_id in ordered_pages}

    augmentations_by_page: dict[str, tuple[str, ...]] = {}
    augmentation_dirs_by_page: dict[str, Path] = {}
    for page_index, page_id in enumerate(ordered_pages):
        augmentation_dir = output_root / "aug" / f"{page_index + 1:02d}"
        augmentation_dirs_by_page[page_id] = augmentation_dir
        augmentations_by_page[page_id] = augment_corrected_graph_page(
            page_id=page_id,
            page_index=page_index,
            source_dir=training_graph_dirs[page_id],
            output_dir=augmentation_dir,
            recipe=recipe,
        )

    training_sample_ids: list[str] = []
    training_data = []
    for page_id in ordered_pages:
        for augmented_id in augmentations_by_page[page_id]:
            training_sample_ids.append(augmented_id)
            training_data.append(
                _process_graph_or_fail(
                    augmented_id,
                    augmentation_dirs_by_page[page_id],
                    recipe.preprocessing_config,
                )
            )
    validation_data = [
        _process_graph_or_fail(page_id, training_graph_dirs[page_id], recipe.preprocessing_config)
        for page_id in ordered_pages
    ]

    if fine_tune_step_fn is None:
        fine_tune_step_fn = fine_tune_gnn_checkpoint
    result = fine_tune_step_fn(
        base_checkpoint=base_checkpoint,
        training_data=training_data,
        validation_data=validation_data,
        output_dir=output_root / "step",
        recipe=recipe,
        step_index=int(step_index),
        current_page_id=",".join(ordered_pages),
        history_page_ids=(),
        training_sample_ids=tuple(training_sample_ids),
        validation_page_ids=ordered_pages,
    )

    summary_path = _write_json(
        output_root / "pooled_summary.json",
        {
            "schema_version": 1,
            "kind": str(kind),
            "training_schedule": "pooled_all_pages",
            "page_ids": list(ordered_pages),
            "page_graph_dirs": {
                page_id: str(Path(page_graph_dirs[page_id]).resolve())
                for page_id in ordered_pages
            },
            "deleted_node_supervision_enabled": False,
            "deleted_node_supervision_by_page": {},
            "augmentations_per_page": recipe.augmentations_per_page,
            "training_sample_count": len(training_sample_ids),
            "validation_page_ids": list(ordered_pages),
            "base_checkpoint": str(base_checkpoint.resolve()),
            "base_checkpoint_sha256": _sha256(base_checkpoint),
            "checkpoint_path": str(Path(result.output_checkpoint).resolve()),
            "checkpoint_sha256": _sha256(Path(result.output_checkpoint)),
            "fine_tune_metadata_path": str(Path(result.metadata_path).resolve()),
            "selected_epoch": result.selected_epoch,
            "selected_metric": result.selected_metric,
            "recipe": recipe.metadata(),
        },
    )
    return GNNPooledResult(
        output_checkpoint=Path(result.output_checkpoint),
        metadata_path=Path(result.metadata_path),
        summary_path=summary_path,
        selected_epoch=int(result.selected_epoch),
        selected_metric=float(result.selected_metric),
        page_ids=ordered_pages,
        training_sample_count=len(training_sample_ids),
        recipe=recipe,
    )
