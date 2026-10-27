"""Fold-local GNN fine-tuning for the downstream-OCR harness.

The implementation moved to ``src/gnn_training/gnn_finetuning.py`` so the
production app can share it: ``experiments/`` is untracked, and production must
not import untracked code. This module re-exports the same names, so
``from experiments.downstream_ocr.gnn_finetuning import ...`` keeps working and
the experiment's behaviour is unchanged.

The app uses the same recipe loader, augmentation, and single-step trainer, but
drives them through ``app/layout_active_learning_runtime.py`` rather than
``run_gnn_finetuning_ladder``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from gnn_training.gnn_finetuning import (  # noqa: F401
    GNN_FINETUNING_SCHEMA_VERSION,
    REPO_ROOT,
    SRC_ROOT,
    process_page,
    GNNFineTuningRecipe,
    GNNLadderResult,
    GNNPooledResult,
    GNNStepResult,
    TRAINABLE_SCOPE_FULL_MODEL,
    TRAINABLE_SCOPE_HEAD_AND_FINAL_GNN_LAYER,
    _augmentation_output_is_valid,
    _checkpoint_selection_score,
    _corrected_graph_source_paths,
    _load_points,
    _loss_function,
    _match_raw_to_corrected_nodes,
    _process_graph_or_fail,
    _raw_graph_source_paths,
    _save_finetuned_checkpoint,
    _sha256,
    _write_json,
    augment_corrected_graph_page,
    configure_gnn_trainable_parameters,
    fine_tune_gnn_checkpoint,
    load_gnn_finetuning_recipe,
    prepare_deleted_node_supervision_page,
    run_gnn_finetuning_ladder,
    run_pooled_gnn_finetuning,
    select_history_replay_page_ids,
)
