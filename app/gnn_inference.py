import sys
import torch
import numpy as np
import yaml
import logging
import shutil
from pathlib import Path
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from torch_geometric.data import Data
import cv2
from datetime import datetime

import os
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

from recognition.line_segmentation import apply_text_line_segmentation_strategy
from recognition.line_segmentation.geometry import normalize_baseline_topology
from recognition.line_segmentation.ocr_crops import (
    crop_line_record_for_ocr,
    load_line_segmentation_metadata_by_numeric_id,
    load_line_segmentation_strategy_name,
)
from recognition.line_segmentation.reading_direction import (
    build_reading_direction_metadata_payload,
    default_reading_direction_metadata_path,
    write_reading_direction_metadata,
)
from recognition.line_segmentation.runtime_config import get_strategy_runtime_config
from recognition.line_segmentation.strategy_config import get_production_strategy_name
from recognition.pagexml_line_dataset import (
    _encode_like_app_jpg,
    _load_processing_image,
    load_pagexml_lines,
    sort_lines_for_page_level_cer,
)
from profiling import create_layout_save_timing_recorder
from layout_node_boxes import load_node_boxes_sidecar, write_node_boxes_sidecar

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gnn_training.gnn_data_preparation.utils import setup_logging
from gnn_training.gnn_data_preparation.config_models import DatasetCreationConfig
from gnn_training.gnn_data_preparation.graph_constructor import create_input_graph_edges
from gnn_training.gnn_data_preparation.feature_engineering import (
    get_edge_features,
    get_node_features,
)

# Global Cache
LOADED_MODEL = None
LOADED_CONFIG = None
LOADED_MODEL_KEY = None
DEVICE = None
LOGGER = logging.getLogger(__name__)

# Frontend nodes (and drawn node boxes) are in resized-image pixels; the saved
# gnn-format files are in heatmap pixels, which are half that.
FRONTEND_IMAGE_TO_HEATMAP_SCALE = 0.5


def _character_boxes_by_line_id(gnn_format_dir, page_id, points_unnormalized, structural_labels) -> dict[int, list]:
    """``{line numeric id: [[x0, y0, x1, y1], ...]}`` in page-image pixels, from the node boxes sidecar
    (heatmap pixels; boxes that no longer contain their node are dropped by the loader)."""
    points = np.asarray(points_unnormalized, dtype=float).reshape(-1, 3) if len(points_unnormalized) else np.zeros((0, 3))
    heatmap_boxes = load_node_boxes_sidecar(gnn_format_dir, page_id, [(float(x), float(y)) for x, y, _ in points])
    by_line: dict[int, list] = {}
    for node_index, box in heatmap_boxes.items():
        if 0 <= int(node_index) < len(structural_labels):
            by_line.setdefault(int(structural_labels[int(node_index)]), []).append(
                [float(value) / FRONTEND_IMAGE_TO_HEATMAP_SCALE for value in box]
            )
    return by_line


def get_default_text_line_segmentation_strategy() -> str:
    return get_production_strategy_name()


DEFAULT_TEXT_LINE_SEGMENTATION_STRATEGY = get_default_text_line_segmentation_strategy()

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _coerce_textbox_label_array(textbox_labels, num_nodes: int) -> np.ndarray:
    try:
        safe_node_count = max(0, int(num_nodes or 0))
    except (TypeError, ValueError):
        safe_node_count = 0

    labels = np.full(safe_node_count, -1, dtype=int)
    if textbox_labels is None:
        return labels

    try:
        flattened = np.asarray(textbox_labels, dtype=object).reshape(-1)
    except (TypeError, ValueError):
        return labels

    for index, raw_label in enumerate(flattened[:safe_node_count]):
        try:
            label = int(raw_label)
        except (TypeError, ValueError):
            label = -1
        labels[index] = label if label >= 0 else -1
    return labels


def _majority_nonnegative_label(labels: np.ndarray, component: list[int]) -> int | None:
    values = [
        int(labels[node_index])
        for node_index in component
        if 0 <= node_index < len(labels) and int(labels[node_index]) >= 0
    ]
    if not values:
        return None
    counts = Counter(values)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _resolve_textbox_labels_for_components(
    textbox_labels,
    components: list[list[int]],
    num_nodes: int,
) -> np.ndarray:
    labels = _coerce_textbox_label_array(textbox_labels, num_nodes)
    used_labels = {int(label) for label in labels if int(label) >= 0}
    resolved = np.array(labels, dtype=int, copy=True)
    next_default_label = 0

    for line_index, component in enumerate(components):
        label = _majority_nonnegative_label(labels, component)
        if label is None:
            while next_default_label in used_labels:
                next_default_label += 1
            label = next_default_label
        used_labels.add(int(label))
        for node_index in component:
            if 0 <= node_index < len(resolved):
                resolved[node_index] = int(label)
    return resolved


def _components_from_structural_labels(structural_labels: np.ndarray, num_nodes: int) -> list[list[int]]:
    if num_nodes <= 0:
        return []
    grouped = defaultdict(list)
    flattened = np.asarray(structural_labels, dtype=int).reshape(-1)
    for node_index in range(num_nodes):
        if node_index < len(flattened):
            label = int(flattened[node_index])
        else:
            label = node_index
        grouped[label].append(node_index)
    return sorted(grouped.values(), key=lambda component: component[0])


def load_model_once(model_checkpoint_path, config_path):
    """Load and cache the layout GNN, keyed on the resolved checkpoint path.

    Layout active learning promotes manuscript-local checkpoints, so the key
    includes the path: promoting a new checkpoint changes the key and the next
    page load transparently picks the new model up.
    """
    global LOADED_MODEL, LOADED_CONFIG, LOADED_MODEL_KEY, DEVICE
    model_key = (
        str(Path(model_checkpoint_path).resolve()),
        str(Path(config_path).resolve()),
    )
    if LOADED_MODEL is None or LOADED_MODEL_KEY != model_key:
        DEVICE = get_device()
        print(f"Loading model from {model_checkpoint_path} on {DEVICE}...")
        checkpoint = torch.load(model_checkpoint_path, map_location=DEVICE, weights_only=False)
        LOADED_MODEL = checkpoint['model']
        LOADED_MODEL.to(DEVICE)
        LOADED_MODEL.eval()

        with open(config_path, 'r') as f:
            LOADED_CONFIG = DatasetCreationConfig(**yaml.safe_load(f))
        LOADED_MODEL_KEY = model_key
    return LOADED_MODEL, LOADED_CONFIG, DEVICE


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _predict_edge_labels(model, node_features, edge_index, edge_features, device, threshold=0.5):
    """Score candidate edges, degrading to CPU rather than failing on OOM.

    Page load must never block or fail because a background layout fine-tune is
    holding GPU memory. Inference here is small (a few thousand nodes, two
    SplineConv layers), so a CPU pass is a slower page load, not a broken one.
    """
    global LOADED_MODEL, DEVICE

    def _run(active_device):
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_features,
        ).to(active_device)
        with torch.no_grad():
            logits = model(data.x, data.edge_index, data.edge_attr)
            probs = F.softmax(logits, dim=1)
            return (probs[:, 1] > threshold).cpu().numpy(), data.edge_index.cpu().numpy()

    try:
        return _run(device)
    except Exception as exc:  # noqa: BLE001 - re-raised unless it is a CUDA OOM
        if not _is_cuda_oom(exc):
            raise
        LOGGER.warning(
            "Layout GNN inference hit CUDA OOM (a background job may hold the GPU); "
            "falling back to CPU for this and subsequent pages until the model reloads."
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cpu_device = torch.device("cpu")
        model.to(cpu_device)
        LOADED_MODEL = model
        DEVICE = cpu_device
        return _run(cpu_device)

def generate_xml_and_images_for_page(
    manuscript_path,
    page_id,
    node_labels,
    graph_edges,
    args_dict,
    textbox_labels=None,
    nodes=None,
    text_content=None,
    reading_direction_annotations=None,
    strategy_name=None,
):
    """
    ``strategy_name``: the text-line strategy to apply; None (the app) is the production one.
    Experiment harnesses pin theirs so their baselines stay reproducible.

    Saves user corrections and regenerates XML.
    Handles coordinate scaling: Frontend (Image Space) -> Storage (Heatmap Space).
    """
    base_path = Path(manuscript_path)
    timing = create_layout_save_timing_recorder(
        base_path,
        page_id=page_id,
        config=args_dict or {},
        metadata={"pipeline_stage": "layout_save_to_page_xml"},
    )
    raw_input_dir = base_path / "gnn-dataset"
    output_dir = base_path / "layout_analysis_output"
    gnn_format_dir = output_dir / "gnn-format"
    with timing.chunk("initialize_output_paths"):
        gnn_format_dir.mkdir(parents=True, exist_ok=True)
    
    # ... [Loading Heatmap Dimensions and Scaling Logic remains exactly the same] ...
    # ... (lines 66-136 in original code) ...
    with timing.chunk("load_heatmap_dimensions"):
        raw_dims_path = raw_input_dir / f"{page_id}_dims.txt"
        if not raw_dims_path.exists():
            raw_dims_path = gnn_format_dir / f"{page_id}_dims.txt"
        dims = np.loadtxt(raw_dims_path) 
        heatmap_w, heatmap_h = dims[0], dims[1]
        max_dim_heatmap = max(heatmap_w, heatmap_h)

    points_unnormalized = []
    points_normalized = []

    with timing.chunk("materialize_graph_points", {"frontend_nodes_provided": nodes is not None}):
        if nodes is not None:
            scale_factor = FRONTEND_IMAGE_TO_HEATMAP_SCALE
            for n in nodes:
                img_x, img_y = float(n['x']), float(n['y'])
                hm_x, hm_y, hm_s = img_x * scale_factor, img_y * scale_factor, 0.0
                points_unnormalized.append([hm_x, hm_y, hm_s])
                norm_x, norm_y = hm_x / max_dim_heatmap, hm_y / max_dim_heatmap
                points_normalized.append([norm_x, norm_y, 0.0])
                
            points_unnormalized = np.array(points_unnormalized)
            points_normalized = np.array(points_normalized)
            np.savetxt(gnn_format_dir / f"{page_id}_inputs_unnormalized.txt", points_unnormalized, fmt='%f')
            np.savetxt(gnn_format_dir / f"{page_id}_inputs_normalized.txt", points_normalized, fmt='%f')
            # Drawn character boxes are indexed by the node rows just written,
            # so they are rewritten (or a stale sidecar removed) with them.
            write_node_boxes_sidecar(gnn_format_dir, page_id, nodes, scale_factor)
            if raw_dims_path.exists():
                # copyfile, not copy: copy() also chmods the destination, and chmod
                # is EPERM when an existing artifact is owned by another user -- a
                # manuscript staged by one account and edited from another. The mode
                # bits are irrelevant here (the tree carries a default ACL), and
                # these are derived files, so contents-only is the correct copy.
                shutil.copyfile(raw_dims_path, gnn_format_dir / f"{page_id}_dims.txt")
        else:
            if not (gnn_format_dir / f"{page_id}_inputs_unnormalized.txt").exists():
                for suffix in ["_inputs_normalized.txt", "_inputs_unnormalized.txt", "_dims.txt"]:
                    src = raw_input_dir / f"{page_id}{suffix}"
                    dst = gnn_format_dir / f"{page_id}{suffix}"
                    if src.exists(): shutil.copyfile(src, dst)
            points_unnormalized = np.loadtxt(gnn_format_dir / f"{page_id}_inputs_unnormalized.txt")
            if points_unnormalized.size == 0:
                points_unnormalized = np.empty((0, 3))
            elif points_unnormalized.ndim == 1: 
                points_unnormalized = points_unnormalized.reshape(1, -1)

    unique_edges = set()
    num_nodes = len(points_unnormalized)
    with timing.chunk("save_edges_and_textline_labels", {"node_count": num_nodes, "input_edge_count": len(graph_edges or [])}):
        for e in graph_edges:
            if 'source' in e and 'target' in e:
                u, v = sorted((int(e['source']), int(e['target'])))
                if u < num_nodes and v < num_nodes:
                    unique_edges.add((u, v))
                
        edges_save_path = gnn_format_dir / f"{page_id}_edges.txt"
        if unique_edges:
            np.savetxt(edges_save_path, list(unique_edges), fmt='%d')
        else:
            open(edges_save_path, 'w').close()

        if unique_edges:
            row, col = zip(*unique_edges)
            data = np.ones(len(row) + len(col))
            adj = csr_matrix((data, (list(row)+list(col), list(col)+list(row))), shape=(num_nodes, num_nodes))
        else:
            adj = csr_matrix((num_nodes, num_nodes))

        n_components, final_structural_labels = connected_components(csgraph=adj, directed=False, return_labels=True)
        np.savetxt(gnn_format_dir / f"{page_id}_labels_textline.txt", final_structural_labels, fmt='%d')

    structural_components = _components_from_structural_labels(final_structural_labels, num_nodes)
    final_textbox_labels = _resolve_textbox_labels_for_components(
        textbox_labels,
        structural_components,
        num_nodes,
    )
    with timing.chunk("save_textbox_labels", {"textbox_labels_provided": textbox_labels is not None}):
        np.savetxt(gnn_format_dir / f"{page_id}_labels_textbox.txt", final_textbox_labels, fmt='%d')
    with timing.chunk("prepare_pagexml_directories"):
        xml_output_dir = output_dir / "page-xml-format"
        xml_output_dir.mkdir(exist_ok=True)
        baseline_xml_output_dir = output_dir / "_baseline_page_xml"
        baseline_xml_output_dir.mkdir(exist_ok=True)

    with timing.chunk("resolve_reading_direction_annotations", {"annotation_count": len(reading_direction_annotations or [])}):
        reading_direction_metadata_path = default_reading_direction_metadata_path(xml_output_dir / f"{page_id}.xml")
        reading_direction_metadata = build_reading_direction_metadata_payload(
            page_id=page_id,
            annotations=reading_direction_annotations or [],
            final_structural_labels=final_structural_labels,
            num_nodes=num_nodes,
        )
        write_reading_direction_metadata(reading_direction_metadata_path, reading_direction_metadata)
        reading_direction_annotations_by_line_id = {
            int(item["resolved_line_numeric_id"]): dict(item)
            for item in reading_direction_metadata.get("line_annotations", [])
        }
    
    # --- NEW: Prepare Images Directory ---
    with timing.chunk("prepare_image_output_dir"):
        images_output_dir = output_dir / "image-format" / page_id
        if images_output_dir.exists():
            shutil.rmtree(images_output_dir)
        images_output_dir.mkdir(parents=True, exist_ok=True)

    # 6. Generate baseline PAGE-XML, then let the shared strategy write final Coords.
    baseline_xml_path = baseline_xml_output_dir / f"{page_id}.xml"
    final_xml_path = xml_output_dir / f"{page_id}.xml"
    with timing.chunk("write_baseline_page_xml", {"node_count": num_nodes, "unique_edge_count": len(unique_edges)}):
        create_page_xml(
            page_id,
            unique_edges,
            points_unnormalized,
            {'width': heatmap_w, 'height': heatmap_h}, 
            baseline_xml_path,
            final_structural_labels, 
            {},
            textbox_labels=final_textbox_labels,
            image_path=base_path / "images_resized" / f"{page_id}.jpg",
            images_output_dir=None,
            save_vis=False,
            text_content=text_content,
            reading_direction_annotations_by_line_id=reading_direction_annotations_by_line_id,
        )
    with timing.chunk("load_production_strategy_config"):
        strategy_name = strategy_name or get_default_text_line_segmentation_strategy()
        strategy_config = get_strategy_runtime_config(
            strategy_name,
            overrides=args_dict or {},
            include_empty_text_lines=True,
        )
        if strategy_config.get("debug_point_baseline_coords_enabled"):
            strategy_config["debug_point_baseline_coords_dir"] = str(
                base_path / "logging" / "layout_coords" / page_id
            )
        strategy_config["reading_direction_annotations_by_line_id"] = reading_direction_annotations_by_line_id
        # The character boxes drawn in Layout Mode, per text line, in page-image pixels: the validated
        # sidecar this save wrote (or the saved one). A strategy with character_box_mode (v3) builds
        # the boxed characters' polygons from them; other strategies ignore them.
        strategy_config["character_boxes_by_line_id"] = _character_boxes_by_line_id(
            gnn_format_dir, page_id, points_unnormalized, final_structural_labels
        )
    LOGGER.info(
        "Applying text-line segmentation strategy strategy=%s manuscript=%s page_id=%s",
        strategy_name,
        base_path.name,
        page_id,
    )
    with timing.chunk("apply_text_line_segmentation_strategy", {"strategy_name": strategy_name}):
        strategy_result = apply_text_line_segmentation_strategy(
            page_image_path=base_path / "images_resized" / f"{page_id}.jpg",
            heatmap_path=base_path / "heatmaps" / f"{page_id}.jpg",
            source_pagexml_path=baseline_xml_path,
            output_pagexml_path=final_xml_path,
            strategy_name=strategy_name,
            strategy_config=strategy_config,
            metadata_path=output_dir / "page-xml-format" / f"{page_id}_line_segmentation_metadata.json",
        )
    with timing.chunk("write_app_line_images", {"prepared_line_count": strategy_result.prepared_line_count}):
        written_line_images = _write_app_line_images_from_pagexml(
            final_xml_path,
            base_path / "images_resized" / f"{page_id}.jpg",
            images_output_dir,
            strategy_name=strategy_result.strategy_name,
            strategy_metadata_path=strategy_result.metadata_path,
            strategy_config=strategy_config,
        )

    with timing.chunk("copy_resized_page_image"):
        resized_images_dst_dir = output_dir / "images_resized"
        resized_images_dst_dir.mkdir(exist_ok=True)
        src_img = base_path / "images_resized" / f"{page_id}.jpg"
        if src_img.exists():
            shutil.copyfile(src_img, resized_images_dst_dir / f"{page_id}.jpg")

    line_count = strategy_result.prepared_line_count
    import gc
    with timing.chunk("garbage_collect"):
        gc.collect()

    timing.finish(
        "success",
        {
            "node_count": num_nodes,
            "unique_edge_count": len(unique_edges),
            "component_count": int(n_components),
            "strategy_name": strategy_result.strategy_name,
            "line_count": int(line_count),
            "written_line_image_count": int(written_line_images),
        },
    )

    return {"status": "success", "lines": line_count}


def _write_app_line_images_from_pagexml(
    xml_path: Path,
    image_path: Path,
    images_output_dir: Path,
    strategy_name: str | None = None,
    strategy_metadata_path: str | Path | None = None,
    strategy_config: dict | None = None,
) -> int:
    if images_output_dir.exists():
        shutil.rmtree(images_output_dir)
    images_output_dir.mkdir(parents=True, exist_ok=True)
    _, records = load_pagexml_lines(xml_path, include_empty_text_lines=True)
    processing_image = _load_processing_image(image_path)
    crop_config = dict(strategy_config or {})
    crop_config.setdefault("page_median_color", int(np.median(processing_image)))
    metadata_by_numeric_id = load_line_segmentation_metadata_by_numeric_id(strategy_metadata_path)
    effective_strategy_name = strategy_name or load_line_segmentation_strategy_name(strategy_metadata_path)
    written = 0
    for record in sort_lines_for_page_level_cer(records):
        crop_result = crop_line_record_for_ocr(
            processing_image,
            record,
            strategy_name=effective_strategy_name,
            strategy_line_metadata=metadata_by_numeric_id.get(int(record.line_numeric_id)),
            crop_config=crop_config,
        )
        raw_crop = crop_result.image
        jpg_bytes, _ = _encode_like_app_jpg(raw_crop)
        output_path = images_output_dir / record.region_custom / f"line_{record.line_numeric_id}.jpg"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(jpg_bytes)
        written += 1
    return written



# ===================================================================
#           UTILITY, METRIC, AND VISUALIZATION FUNCTIONS
# ===================================================================

def fit_robust_line_and_extend(points: np.ndarray, extend_percentage: float = 0.05, robust_method: str = 'huber'):
    """
    Fits a robust line to a set of 2D points, extends it, and returns the new endpoints.

    Args:
        points (np.ndarray): A NumPy array of shape (N, 2) with the [x, y] coordinates.
        extend_percentage (float): The percentage to extend the line by on each end.
        robust_method (str): The robust regression method to use ('huber' or 'ransac').

    Returns:
        tuple: A tuple containing two points, ((x1, y1), (x2, y2)), representing the
               start and end of the extended best-fit line.
    """
    if len(points) < 2:
        return None  # Cannot fit a line to less than two points

    x = points[:, 0].reshape(-1, 1)
    y = points[:, 1]

    # 1. Fit a robust regression model
    if robust_method.lower() == 'ransac':
        # RANSAC is excellent for significant outliers but computationally more expensive.
        model = RANSACRegressor(min_samples=2, residual_threshold=5.0, max_trials=100)
    elif robust_method.lower() == 'huber':
        # Huber is a good default, less sensitive to outliers than OLS.
        model = HuberRegressor(epsilon=1.35)
    else:
        raise ValueError("robust_method must be either 'ransac' or 'huber'")

    try:
        model.fit(x, y)
        y_pred = model.predict(x)
    except Exception:
        return None # Could not fit a model

    # 2. Determine the endpoints of the fitted line on the original data range
    x_min, x_max = np.min(x), np.max(x)
    y_min_pred = model.predict([[x_min]])[0]
    y_max_pred = model.predict([[x_max]])[0]

    p1 = np.array([x_min, y_min_pred])
    p2 = np.array([x_max, y_max_pred])

    # 3. Extend the line by the specified percentage
    direction_vector = p2 - p1
    line_length = np.linalg.norm(direction_vector)
    
    if line_length == 0:
      return ( (p1[0], p1[1]), (p2[0],p2[1]) )

    unit_vector = direction_vector / line_length

    # Calculate the new endpoints
    p1_extended = p1 - unit_vector * (line_length * extend_percentage)
    p2_extended = p2 + unit_vector * (line_length * extend_percentage)

    return ((p1_extended[0], p1_extended[1]), (p2_extended[0], p2_extended[1]))

def find_connected_components(positive_edges: set, num_nodes: int) -> list[list[int]]:
    """
    Finds all connected components (groups of nodes) in the graph.
    This version is guaranteed to be stateless and work correctly in a loop.
    """
    # --- THIS IS THE FIX ---
    # All state variables are defined here, inside the function call,
    # ensuring they are brand new for every page.
    adj = defaultdict(list)
    for u, v in positive_edges:
        adj[u].append(v)
        adj[v].append(u)

    components = []
    visited = set()
    # --- END FIX ---

    if not positive_edges:
        return [[i] for i in range(num_nodes)]

    for i in range(num_nodes):
        if i not in visited:
            component = []
            q = [i]
            visited.add(i)
            while q:
                u = q.pop(0)
                component.append(u)
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        q.append(v)
            components.append(component)
            
    return components

def trace_component_with_backtracking(component: list[int], adj: defaultdict) -> list[int]:
    """
    Traces a single, continuous path that covers every edge of a component using a
    clean, standard, non-recursive DFS algorithm. This is guaranteed to terminate and is
    robust to any graph structure, including those with cycles.
    """
    if not component:
        return []

    visited_edges = set()
    path = []

    # A good starting point is a leaf node (degree 1) if one exists.
    start_node = component[0]
    for node in component:
        # We need to check if the node is actually in the adjacency list,
        # as a component could be a single isolated node.
        if node in adj and len(adj[node]) == 1:
            start_node = node
            break

    # Handle the edge case of a single, isolated node with no edges.
    if not adj.get(start_node):
        return [start_node]

    stack = [start_node]
    path.append(start_node)

    while stack:
        u = stack[-1]  # Peek at the top of the stack

        # Find the next unvisited neighbor to travel to.
        next_neighbor = None
        # Sort neighbors for a consistent traversal order.
        for v in sorted(adj[u]):
            edge = tuple(sorted((u, v)))
            if edge not in visited_edges:
                next_neighbor = v
                break

        if next_neighbor is not None:
            # If we found an unvisited neighbor, we go down that branch.
            v = next_neighbor
            visited_edges.add(tuple(sorted((u, v))))
            stack.append(v)
            path.append(v)
        else:
            # If there are no unvisited neighbors, we are at a dead end. Backtrack.
            stack.pop()
            if stack:
                # The new top of the stack is the parent, so we add it to the path
                # to represent the pen moving back.
                parent = stack[-1]
                path.append(parent)

    # The final backtrack might add the start node again. Let's clean it up.
    if len(path) > 1 and path[0] == path[-1]:
       return path[:-1]
       
    return path

# def get_node_labels_from_edge_labels(edge_index, pred_edge_labels, num_nodes):
#     """Computes node clusters from predicted edge labels via connected components."""
#     if isinstance(edge_index, torch.Tensor):
#         edge_index = edge_index.cpu().numpy()
#     positive_edges = edge_index[:, pred_edge_labels == 1]
#     pred_edges_undirected = {tuple(sorted(e)) for e in positive_edges.T}
#     if not pred_edges_undirected:
#         return np.arange(num_nodes)
#     row, col = zip(*pred_edges_undirected)
#     adj = csr_matrix((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes))
#     n_components, node_labels = connected_components(csgraph=adj, directed=False, return_labels=True)
#     return node_labels

def get_node_labels_from_edge_labels(edge_index, pred_edge_labels, num_nodes):
    """Computes node clusters from predicted edge labels via connected components."""
    logging.debug("=== get_node_labels_from_edge_labels called ===")
    logging.debug(f"Input num_nodes: {num_nodes}")
    logging.debug(f"edge_index type: {type(edge_index)}, shape: {edge_index.shape if hasattr(edge_index, 'shape') else 'N/A'}")
    logging.debug(f"pred_edge_labels type: {type(pred_edge_labels)}, shape: {pred_edge_labels.shape if hasattr(pred_edge_labels, 'shape') else 'N/A'}")
    
    # Convert tensors to numpy
    if isinstance(edge_index, torch.Tensor):
        logging.debug("Converting edge_index from torch.Tensor to numpy")
        edge_index = edge_index.cpu().numpy()
    if isinstance(pred_edge_labels, torch.Tensor):
        logging.debug("Converting pred_edge_labels from torch.Tensor to numpy")
        pred_edge_labels = pred_edge_labels.cpu().numpy()

    # Normalize shapes
    edge_index = np.atleast_2d(edge_index)
    logging.debug(f"After atleast_2d, edge_index shape: {edge_index.shape}")
    
    if edge_index.shape[0] != 2:
        logging.debug(f"Reshaping edge_index from {edge_index.shape} to (2, -1)")
        edge_index = edge_index.reshape(2, -1)
    
    pred_edge_labels = np.atleast_1d(pred_edge_labels)
    logging.debug(f"After atleast_1d, pred_edge_labels shape: {pred_edge_labels.shape}")

    # Handle trivial graph
    if edge_index.shape[1] == 0 or pred_edge_labels.size == 0:
        logging.info(f"Trivial graph detected: edge_index.shape[1]={edge_index.shape[1]}, "
                    f"pred_edge_labels.size={pred_edge_labels.size}. Returning isolated nodes.")
        return np.arange(num_nodes)

    # Select only positive edges
    mask = (pred_edge_labels == 1)
    logging.debug(f"Positive edge mask shape: {mask.shape}, sum: {np.sum(mask)}")
    
    if mask.ndim > 1:
        logging.debug(f"Flattening mask from shape {mask.shape}")
        mask = mask.flatten()
    
    positive_edges = edge_index[:, mask]
    logging.debug(f"positive_edges shape after masking: {positive_edges.shape}")

    # Handle case of no positive edges
    if positive_edges.size == 0:
        logging.info(f"No positive edges found. Returning {num_nodes} isolated nodes.")
        return np.arange(num_nodes)

    # Ensure shape is (2, N)
    if positive_edges.ndim == 1:
        logging.debug(f"Reshaping positive_edges from 1D (size={positive_edges.size}) to (2, 1)")
        positive_edges = positive_edges.reshape(2, 1)
    
    logging.debug(f"Final positive_edges shape: {positive_edges.shape} "
                 f"({positive_edges.shape[1]} edge(s))")

    # Convert to undirected edges - iterate by column index to avoid .T issues
    logging.debug("Building undirected edge set...")
    pred_edges_undirected = {
        tuple(sorted(positive_edges[:, i])) 
        for i in range(positive_edges.shape[1])
    }
    logging.debug(f"Created {len(pred_edges_undirected)} undirected edge(s)")
    
    if not pred_edges_undirected:
        logging.warning("pred_edges_undirected is empty after deduplication. Returning isolated nodes.")
        return np.arange(num_nodes)

    # Build adjacency and find connected components
    logging.debug("Building sparse adjacency matrix...")
    row, col = zip(*pred_edges_undirected)
    adj = csr_matrix((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes))
    
    logging.debug(f"Running connected_components on {num_nodes} nodes with {len(row)} edges...")
    n_components, node_labels = connected_components(csgraph=adj, directed=False, return_labels=True)
    
    logging.info(f"Found {n_components} connected component(s) for {num_nodes} nodes")
    logging.debug(f"Node label distribution: {np.bincount(node_labels)}")
    logging.debug("=== get_node_labels_from_edge_labels finished ===")
    
    return node_labels

def run_gnn_prediction_for_page(
    manuscript_path,
    page_id,
    model_path,
    config_path,
    force_regenerate_edges=False,
):
    """Return the page's working graph, predicting edges only when needed.

    A page with a saved graph is returned from disk: human layout corrections
    are ground truth and are never silently overwritten by an improved model.

    ``force_regenerate_edges`` is the explicit "Replace With New Layout" path.
    It re-runs the GNN over the page's *current* node set -- so manual node
    additions and deletions survive -- and returns fresh edges without writing
    anything. The caller decides whether to keep them by saving.
    """
    print(f"Fetching data for page: {page_id}")

    base_path = Path(manuscript_path)
    raw_input_dir = base_path / "gnn-dataset"
    history_dir = base_path / "layout_analysis_output" / "gnn-format"

    # --- 1. Load Node Data (Prioritize Modified History) ---
    modified_norm_path = history_dir / f"{page_id}_inputs_normalized.txt"
    modified_dims_path = history_dir / f"{page_id}_dims.txt"

    nodes_from_saved_corrections = modified_norm_path.exists() and modified_dims_path.exists()
    if nodes_from_saved_corrections:
        print(f"--> Loading USER-MODIFIED node definitions from {history_dir}")
        file_path = modified_norm_path
        dims_path = modified_dims_path
    else:
        print(f"--> Loading RAW CRAFT node definitions from {raw_input_dir}")
        file_path = raw_input_dir / f"{page_id}_inputs_normalized.txt"
        dims_path = raw_input_dir / f"{page_id}_dims.txt"

    if not file_path.exists():
        raise FileNotFoundError(f"Data for page {page_id} not found.")

    # Handle empty files (if user deleted all nodes previously)
    try:
        points_normalized = np.loadtxt(file_path)
    except UserWarning:
        points_normalized = np.array([])

    if points_normalized.size == 0:
        points_normalized = np.empty((0, 3))
    elif points_normalized.ndim == 1: 
        points_normalized = points_normalized.reshape(1, -1)
    
    dims = np.loadtxt(dims_path)
    full_width = dims[0] * 2
    full_height = dims[1] * 2
    max_dimension = max(full_width, full_height)
    
    nodes_payload = [
        {
            "x": float(p[0]) * max_dimension, 
            "y": float(p[1]) * max_dimension, 
            "s": 0.0
        } 
        for p in points_normalized
    ]
    if nodes_from_saved_corrections:
        # Boxes drawn in Layout Mode index the saved node rows; reattach them so
        # they survive reloads and the next save rewrites them unchanged.
        heatmap_max_dimension = float(max(dims[0], dims[1]))
        node_boxes = load_node_boxes_sidecar(
            history_dir,
            page_id,
            [(float(p[0]) * heatmap_max_dimension, float(p[1]) * heatmap_max_dimension) for p in points_normalized],
        )
        for node_index, heatmap_box in node_boxes.items():
            nodes_payload[node_index]["box"] = [
                value / FRONTEND_IMAGE_TO_HEATMAP_SCALE for value in heatmap_box
            ]

    response = {
        "nodes": nodes_payload,
        "edges": [],
        "textline_labels": [-1] * len(points_normalized),
        "textbox_labels": [],
        "dimensions": [full_width, full_height],
        # True when the graph came straight from the human's saved corrections
        # rather than the model. The GUI uses it to decide whether "Replace
        # With New Layout" has anything to replace.
        "from_saved_graph": False,
    }

    # --- 2. Check for Saved Topology (Edges/Labels) ---
    saved_edges_path = history_dir / f"{page_id}_edges.txt"
    saved_labels_path = history_dir / f"{page_id}_labels_textline.txt"
    saved_textbox_path = history_dir / f"{page_id}_labels_textbox.txt"
    
    if saved_edges_path.exists() and not force_regenerate_edges:
        print(f"Found saved edge topology...")
        saved_edges = []
        try:
            if saved_edges_path.stat().st_size > 0:
                raw_edges = np.loadtxt(saved_edges_path, dtype=int, ndmin=2)
                if raw_edges.ndim == 1 and raw_edges.size >= 2:
                    raw_edges = raw_edges.reshape(1, -1)
                
                for row in raw_edges:
                    if len(row) >= 2:
                        saved_edges.append({
                            "source": int(row[0]),
                            "target": int(row[1]),
                            "label": 1
                        })
        except Exception as e:
            print(f"Warning reading edges: {e}")
            
        response["edges"] = saved_edges
        response["from_saved_graph"] = True

        if saved_labels_path.exists():
            try:
                labels = np.loadtxt(saved_labels_path, dtype=int, ndmin=1)
                if labels.size == len(points_normalized):
                     response["textline_labels"] = labels.tolist()
            except Exception: pass 
        
        if saved_textbox_path.exists():
            try:
                tb_labels = np.loadtxt(saved_textbox_path, dtype=int, ndmin=1)
                if tb_labels.size == len(points_normalized):
                    response["textbox_labels"] = tb_labels.tolist()
            except Exception: pass

        return response

    if force_regenerate_edges and saved_textbox_path.exists():
        # Region labels are per node and the node set is unchanged, so they
        # survive a relayout. Text-line labels do not: they are the components
        # of the edge set the GNN is about to replace.
        try:
            tb_labels = np.loadtxt(saved_textbox_path, dtype=int, ndmin=1)
            if tb_labels.size == len(points_normalized):
                response["textbox_labels"] = tb_labels.tolist()
        except Exception as e:
            print(f"Warning reading textbox labels for relayout: {e}")

    # --- 3. Run GNN (no saved history, or an explicit relayout request) ---
    if len(points_normalized) == 0:
        return response

    print(f"Running GNN Inference...")
    model, d_config, device = load_model_once(model_path, config_path)
    
    page_dims_norm = {'width': 1.0, 'height': 1.0}
    input_graph_data = create_input_graph_edges(points_normalized, page_dims_norm, d_config.input_graph)
    input_edges_set = input_graph_data["edges"]

    if not input_edges_set:
        return response

    edge_index_undirected = torch.tensor(list(input_edges_set), dtype=torch.long).t().contiguous()
    if d_config.input_graph.directionality == "bidirectional":
        edge_index = torch.cat([edge_index_undirected, edge_index_undirected.flip(0)], dim=1)
    else:
        edge_index = edge_index_undirected

    node_features = get_node_features(points_normalized, input_graph_data["heuristic_degrees"], d_config.features)
    edge_features = get_edge_features(edge_index, node_features, input_graph_data["heuristic_edge_counts"], d_config.features)

    pred_edge_labels, edge_index_cpu = _predict_edge_labels(
        model, node_features, edge_index, edge_features, device
    )

    model_positive_edges = set()

    for idx, is_pos in enumerate(pred_edge_labels):
        if is_pos:
            u, v = edge_index_cpu[:, idx]
            model_positive_edges.add(tuple(sorted((u, v))))

    final_edges = []
    for u, v in input_edges_set:
        if tuple(sorted((u, v))) in model_positive_edges:
            final_edges.append({"source": int(u), "target": int(v), "label": 1})

    response["edges"] = final_edges
    return response


def create_page_xml(
    page_id,
    model_positive_edges,
    points_unnormalized,
    page_dims,
    output_path: Path,
    pred_node_labels: np.ndarray,
    polygons_data: dict,
    textbox_labels: np.ndarray = None,
    use_best_fit_line: bool = False,
    extend_percentage: float = 0.01,
    image_path: Path = None,
    save_vis: bool = True,
    images_output_dir: Path = None,
    text_content: dict = None,
    reading_direction_annotations_by_line_id: dict | None = None,
):
    """
    Generates a PAGE XML file with reading order and textregions (textboxes).
    Also saves line images organized by textbox folder.
    """
    PAGE_XML_NAMESPACE = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"
    ET.register_namespace('', PAGE_XML_NAMESPACE)

    num_nodes = len(points_unnormalized)

    # Build Adjacency List
    adj = defaultdict(list)
    for u, v in model_positive_edges:
        adj[u].append(v)
        adj[v].append(u)

    # Find Connected Components (Text Lines)
    components = find_connected_components(model_positive_edges, num_nodes)
    resolved_textbox_labels = _resolve_textbox_labels_for_components(
        textbox_labels,
        components,
        num_nodes,
    )

    # -- Data Structure Preparation --
    regions = defaultdict(list)

    for i, component in enumerate(components):
        if not component: continue

        comp_tb_labels = []
        for node_idx in component:
            if 0 <= node_idx < len(resolved_textbox_labels):
                comp_tb_labels.append(int(resolved_textbox_labels[node_idx]))

        if comp_tb_labels:
            tb_id = _majority_nonnegative_label(resolved_textbox_labels, component)
            if tb_id is None:
                tb_id = i
        else:
            tb_id = i

        regions[tb_id].append(component)

    # -- PAGE XML Setup --
    pc_gts = ET.Element(f"{{{PAGE_XML_NAMESPACE}}}PcGts")
    metadata = ET.SubElement(pc_gts, "Metadata")
    ET.SubElement(metadata, "Creator").text = "GNN-Layout-Analysis"
    ET.SubElement(metadata, "Created").text = datetime.now().isoformat()
    

    final_w = int(page_dims['width'] * 2)
    final_h = int(page_dims['height'] * 2)

    page = ET.SubElement(pc_gts, "Page", attrib={
        "imageFilename": f"{page_id}.jpg",
        "imageWidth": str(final_w),
        "imageHeight": str(final_h)
    })

    # -- Visualization Setup --
    vis_img = None
    if save_vis:
        if image_path and image_path.exists():
            vis_img = cv2.imread(str(image_path))
            if vis_img is not None and (vis_img.shape[0] != final_h or vis_img.shape[1] != final_w):
                vis_img = cv2.resize(vis_img, (final_w, final_h))
        if vis_img is None:
            vis_img = np.zeros((final_h, final_w, 3), dtype=np.uint8)

    def get_centroid(comp_nodes):
        xs = [points_unnormalized[n][0] * 2 for n in comp_nodes]
        ys = [points_unnormalized[n][1] * 2 for n in comp_nodes]
        return np.mean(xs), np.mean(ys)

    # 1. Sort Regions
    region_centroids = []
    for tb_id, comps in regions.items():
        all_nodes = [n for comp in comps for n in comp]
        if not all_nodes: continue
        cx, cy = get_centroid(all_nodes)
        region_centroids.append({'id': tb_id, 'cx': cx, 'cy': cy})
    
    region_centroids.sort(key=lambda r: (r['cy'], r['cx']))

    # -- Construct XML Hierarchy --
    for r_idx, region_info in enumerate(region_centroids):
        tb_id = region_info['id']
        comps = regions[tb_id]
        
        # --- NEW: Create Directory for this Textbox ---
        current_tb_dir = None
        if images_output_dir:
            current_tb_dir = images_output_dir / f"textbox_label_{tb_id}"
            current_tb_dir.mkdir(exist_ok=True)
        # ---------------------------------------------

        # --- FIXED AREA CALCULATION ---
        region_xs = []
        region_ys = []
        
        for comp in comps:
            line_label = pred_node_labels[comp[0]]
            
            # --- MODIFIED: Access Logic for new Polygons Data Structure ---
            if line_label in polygons_data:
                # === RED TEAM FIX START ===
                # We need to extract the raw list of points from the new dictionary structure
                data_obj = polygons_data[line_label]
                poly_pts = []
                
                # Check: Is this the new format (Dict) or old format (List)?
                if isinstance(data_obj, dict) and 'points' in data_obj:
                    poly_pts = data_obj['points'] # Extract the list
                else:
                    poly_pts = data_obj # Fallback for safety
                # === RED TEAM FIX END ===
                
                if len(poly_pts) > 0:
                    for p in poly_pts:
                        region_xs.append(p[0])
                        region_ys.append(p[1])
            else:
                # Fallback: If no polygon exists, use node centers
                for n in comp:
                    region_xs.append(points_unnormalized[n][0] * 2)
                    region_ys.append(points_unnormalized[n][1] * 2)
        
        if not region_xs: 
            continue 

        min_x, max_x = min(region_xs), max(region_xs)
        min_y, max_y = min(region_ys), max(region_ys)
        
        region_elem = ET.SubElement(page, "TextRegion", id=f"region_{r_idx}", custom=f"textbox_label_{tb_id}")
        region_coords_str = f"{int(min_x)},{int(min_y)} {int(max_x)},{int(min_y)} {int(max_x)},{int(max_y)} {int(min_x)},{int(max_y)}"
        ET.SubElement(region_elem, "Coords", points=region_coords_str)

        if save_vis and vis_img is not None:
            cv2.rectangle(vis_img, (int(min_x), int(min_y)), (int(max_x), int(max_y)), (0, 255, 255), 2)
            cv2.putText(vis_img, f"R{r_idx}", (int(min_x), int(min_y)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # 2. Sort Lines within Region
        comp_centroids = []
        for comp in comps:
            cx, cy = get_centroid(comp)
            comp_centroids.append({'comp': comp, 'cx': cx, 'cy': cy})
        
        comp_centroids.sort(key=lambda c: c['cy'])

        for l_idx, line_info in enumerate(comp_centroids):
            component = line_info['comp']
            line_label = pred_node_labels[component[0]] 
            
            # --- MODIFIED: Add 'custom' attribute to store the integer ID ---
            text_line = ET.SubElement(
                region_elem, 
                "TextLine", 
                id=f"region_{r_idx}_line_{l_idx}",
                custom=f"structure_line_id_{line_label}" # <--- CRITICAL ADDITION
            )

            # === VERIFY THIS BLOCK EXISTS ===
            if text_content and str(line_label) in text_content:
                rec_text = text_content[str(line_label)]
                # Ensure we don't write "None" or null
                if rec_text: 
                    text_equiv = ET.SubElement(text_line, "TextEquiv")
                    unicode_elem = ET.SubElement(text_equiv, "Unicode")
                    unicode_elem.text = str(rec_text)
            # ================================
            
            # --- Baseline Calculation ---
            baseline_points_str = ""
            baseline_vis = []
            
            path_indices = trace_component_with_backtracking(component, adj)
            if len(path_indices) >= 1:
                ordered_points = [points_unnormalized[idx] for idx in path_indices]
                baseline_vis = [[int(p[0] * 2), int(p[1] * 2)] for p in ordered_points]
                reading_annotation = (reading_direction_annotations_by_line_id or {}).get(int(line_label))
                topology = normalize_baseline_topology(
                    baseline_vis,
                    reading_direction=(reading_annotation or {}).get("reading_direction"),
                    reading_cut_point=(reading_annotation or {}).get("cut_midpoint"),
                )
                if topology.normalized_points:
                    baseline_vis = [
                        [int(round(point[0])), int(round(point[1]))]
                        for point in topology.normalized_points
                    ]
                baseline_points_str = " ".join([f"{p[0]},{p[1]}" for p in baseline_vis])
            
            ET.SubElement(text_line, "Baseline", points=baseline_points_str)

            # --- Polygon Coords AND Image Saving ---
            polygon_vis = []
            if line_label in polygons_data:
                data = polygons_data[line_label]
                polygon_points = []
                
                # Check format and extract Image/Points
                if isinstance(data, dict):
                    polygon_points = data.get('points', [])
                    line_img = data.get('image', None)
                    
                    # --- NEW: Save Image to Textbox Folder ---
                    if current_tb_dir is not None and line_img is not None:
                        # e.g., line_005.jpg
                        # Note: line_label is an integer, typically 0-indexed relative to graph
                        img_save_path = current_tb_dir / f"line_{line_label}.jpg"
                        cv2.imwrite(str(img_save_path), line_img)
                    # ------------------------------------------
                else:
                    polygon_points = data # Old format fallback
                
                if polygon_points:
                    coords_str = " ".join([f"{p[0]},{p[1]}" for p in polygon_points])
                    ET.SubElement(text_line, "Coords", points=coords_str)
                    polygon_vis = polygon_points

            # Visualize Line
            if save_vis and vis_img is not None:
                if len(polygon_vis) > 0:
                    pts = np.array(polygon_vis, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(vis_img, [pts], True, (0, 255, 0), 2)
                if len(baseline_vis) > 0:
                    pts = np.array(baseline_vis, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(vis_img, [pts], False, (0, 0, 255), 2)

    # Save XML
    tree = ET.ElementTree(pc_gts)
    if hasattr(ET, 'indent'):
        ET.indent(tree, space="\t", level=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding='UTF-8', xml_declaration=True)

    # Save Visualization
    if save_vis and vis_img is not None:
        vis_output_path = output_path.parent / f"{output_path.stem}_viz.jpg"
        cv2.imwrite(str(vis_output_path), vis_img)
