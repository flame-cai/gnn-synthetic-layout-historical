from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class BaselineTopology:
    original_points: list[list[float]]
    normalized_points: list[list[float]]
    original_point_count: int
    normalized_point_count: int
    split_index: int | None
    mirror_pair_count: int | None
    mirror_match_tolerance: float
    mean_mirror_distance: float | None
    max_mirror_distance: float | None
    was_out_and_back: bool
    out_and_back_detection: str | None
    short_tail_trimmed: bool
    dominant_axis_deduped: bool
    dominant_axis: str | None
    repeated_near_point_count: int
    normalization_actions: list[str]
    is_closed: bool
    closed_path_tolerance: float
    cut_index: int | None
    baseline_length: float
    line_kind: str
    orientation_action: str
    reading_direction: list[float] | None = None
    reading_cut_point: list[float] | None = None

    def to_metadata(self) -> dict:
        payload = asdict(self)
        payload.pop("original_points", None)
        payload.pop("normalized_points", None)
        return payload


@dataclass(frozen=True)
class NearestPoint:
    distance: float
    point: tuple[float, float]
    segment_index: int
    ratio: float
    tangent: tuple[float, float]
    arc_length: float


def as_float_points(points: Iterable[Iterable[float]]) -> list[list[float]]:
    return [[float(point[0]), float(point[1])] for point in points]


def distance(point_a: Iterable[float], point_b: Iterable[float]) -> float:
    ax_val, ay_val = point_a
    bx_val, by_val = point_b
    return math.hypot(float(ax_val) - float(bx_val), float(ay_val) - float(by_val))


def polyline_length(points: list[list[float]]) -> float:
    if len(points) < 2:
        return 0.0
    return sum(distance(points[index], points[index + 1]) for index in range(len(points) - 1))


def signed_area(points: list[list[float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        total += point[0] * next_point[1] - next_point[0] * point[1]
    return total / 2.0


def _unit(vector_x: float, vector_y: float) -> tuple[float, float]:
    length = math.hypot(vector_x, vector_y)
    if length <= 1e-6:
        return 1.0, 0.0
    return vector_x / length, vector_y / length


def _detect_out_and_back_split(
    points: list[list[float]],
    mirror_match_tolerance: float,
    min_mirror_pairs: int,
) -> tuple[int | None, float | None, float | None, int | None]:
    best: tuple[int, int, float, float] | None = None
    point_count = len(points)
    for split_index in range(1, point_count - 1):
        pair_count = min(split_index, point_count - split_index - 1)
        if pair_count < min_mirror_pairs:
            continue
        distances = [
            distance(points[split_index + offset], points[split_index - offset])
            for offset in range(1, pair_count + 1)
        ]
        max_distance = max(distances)
        if max_distance > mirror_match_tolerance:
            continue
        mean_distance = sum(distances) / len(distances)
        candidate = (pair_count, split_index, mean_distance, max_distance)
        if best is None or candidate[0] > best[0] or (
            candidate[0] == best[0] and candidate[2] < best[2]
        ):
            best = candidate
    if best is None:
        return None, None, None, None
    _, split_index, mean_distance, max_distance = best
    return split_index, mean_distance, max_distance, best[0]


def _near_unique_points(points: list[list[float]], tolerance: float) -> tuple[list[list[float]], int]:
    unique_points: list[list[float]] = []
    repeated_count = 0
    for point in points:
        if any(distance(point, unique_point) <= tolerance for unique_point in unique_points):
            repeated_count += 1
            continue
        unique_points.append(list(point))
    return unique_points, repeated_count


def _short_tail_creates_fake_closed_loop(
    points: list[list[float]],
    split_index: int,
    *,
    closed_path_tolerance: float,
    mirror_match_tolerance: float,
    min_closed_unique_points: int = 4,
) -> bool:
    candidate_points = points[: split_index + 1]
    if (
        len(candidate_points) < 3
        or distance(candidate_points[0], candidate_points[-1]) > closed_path_tolerance
    ):
        return False
    ring_points = candidate_points[:-1]
    unique_ring_points, _ = _near_unique_points(ring_points, mirror_match_tolerance)
    return len(unique_ring_points) < min_closed_unique_points


def _dominant_axis_dedupe(
    points: list[list[float]],
    *,
    mirror_match_tolerance: float,
    horizontal_angle_degrees: float,
) -> tuple[list[list[float]] | None, str | None, int]:
    unique_points, repeated_count = _near_unique_points(points, mirror_match_tolerance)
    if repeated_count <= 0 or len(unique_points) < 2:
        return None, None, repeated_count

    x_values = [point[0] for point in unique_points]
    y_values = [point[1] for point in unique_points]
    x_span = max(x_values) - min(x_values)
    y_span = max(y_values) - min(y_values)
    angle_allowance = math.tan(math.radians(horizontal_angle_degrees))

    if x_span >= y_span and x_span > 1e-6:
        allowed_y_span = max(mirror_match_tolerance, x_span * angle_allowance)
        if y_span <= allowed_y_span:
            return sorted(unique_points, key=lambda point: (point[0], point[1])), "horizontal", repeated_count
    elif y_span > 1e-6:
        allowed_x_span = max(mirror_match_tolerance, y_span * angle_allowance)
        if x_span <= allowed_x_span:
            return sorted(unique_points, key=lambda point: (point[1], point[0])), "vertical", repeated_count

    return None, None, repeated_count


def _cut_closed_path_at_top(
    points: list[list[float]],
    *,
    closed_path_tolerance: float,
) -> tuple[list[list[float]], int | None]:
    if len(points) < 2:
        return points, None
    ring_points = list(points)
    if distance(ring_points[0], ring_points[-1]) <= closed_path_tolerance:
        ring_points = ring_points[:-1]
    if not ring_points:
        return points, None
    cut_index = min(range(len(ring_points)), key=lambda idx: (ring_points[idx][1], ring_points[idx][0]))
    cut_points = ring_points[cut_index:] + ring_points[:cut_index] + [ring_points[cut_index]]
    return cut_points, cut_index


def _normalize_optional_vector(value: Iterable[float] | None) -> list[float] | None:
    if value is None:
        return None
    values = list(value)
    if len(values) < 2:
        return None
    x_val = float(values[0])
    y_val = float(values[1])
    length = math.hypot(x_val, y_val)
    if length <= 1e-6:
        return None
    return [x_val / length, y_val / length]


def _normalize_optional_point(value: Iterable[float] | None) -> list[float] | None:
    if value is None:
        return None
    values = list(value)
    if len(values) < 2:
        return None
    return [float(values[0]), float(values[1])]


def _dot(vector_a: Iterable[float], vector_b: Iterable[float]) -> float:
    ax_val, ay_val = vector_a
    bx_val, by_val = vector_b
    return float(ax_val) * float(bx_val) + float(ay_val) * float(by_val)


def _first_tangent(points: list[list[float]]) -> tuple[float, float]:
    if len(points) < 2:
        return 1.0, 0.0
    return _unit(points[1][0] - points[0][0], points[1][1] - points[0][1])


def _nearest_ring_vertex_index(points: list[list[float]], target: list[float] | None) -> int:
    if not points:
        return 0
    if target is None:
        return min(range(len(points)), key=lambda idx: (points[idx][1], points[idx][0]))
    return min(range(len(points)), key=lambda idx: distance(points[idx], target))


def _orient_closed_path_to_reading_direction(
    points: list[list[float]],
    *,
    reading_direction: list[float],
    reading_cut_point: list[float] | None,
    closed_path_tolerance: float,
) -> tuple[list[list[float]], int | None, str]:
    ring = list(points)
    if len(ring) >= 2 and distance(ring[0], ring[-1]) <= closed_path_tolerance:
        ring = ring[:-1]
    if len(ring) < 2:
        return points, None, "preserved"

    candidates = []
    for candidate_ring in (ring, list(reversed(ring))):
        cut_index = _nearest_ring_vertex_index(candidate_ring, reading_cut_point)
        ordered = candidate_ring[cut_index:] + candidate_ring[:cut_index] + [candidate_ring[cut_index]]
        score = _dot(_first_tangent(ordered), reading_direction)
        area = signed_area(ordered[:-1] if len(ordered) > 1 else ordered)
        candidates.append((score, ordered, cut_index, area))

    score, ordered, cut_index, area = max(candidates, key=lambda item: item[0])
    direction_label = "clockwise" if area > 0 else "counterclockwise"
    action = f"annotated_cut_{direction_label}"
    if score < 0:
        action = f"{action}_weak_alignment"
    return ordered, cut_index, action


def _orient_open_path_to_reading_direction(
    points: list[list[float]],
    *,
    reading_direction: list[float],
    reading_cut_point: list[float] | None,
) -> tuple[list[list[float]], str]:
    if len(points) < 2:
        return points, "preserved"
    if reading_cut_point is not None:
        tangent = nearest_point_on_polyline(reading_cut_point, points).tangent
    else:
        tangent = _unit(points[-1][0] - points[0][0], points[-1][1] - points[0][1])
    if _dot(tangent, reading_direction) < 0:
        return list(reversed(points)), "reversed_to_annotated_reading_direction"
    return points, "preserved_annotated_reading_direction"


def _orient_open_path_to_script_default(points: list[list[float]]) -> tuple[list[list[float]], str]:
    if len(points) < 2:
        return points, "preserved"
    dx_val = points[-1][0] - points[0][0]
    dy_val = points[-1][1] - points[0][1]
    if abs(dx_val) >= abs(dy_val):
        if dx_val < 0:
            return list(reversed(points)), "reversed_to_left_to_right"
        return points, "preserved_left_to_right"
    if dy_val < 0:
        return list(reversed(points)), "reversed_to_top_to_bottom"
    return points, "preserved_top_to_bottom"


def _line_kind(points: list[list[float]], closed: bool, straightness_chord_ratio: float, horizontal_angle_degrees: float) -> str:
    if closed:
        return "closed_circular"
    length = polyline_length(points)
    if len(points) < 2 or length <= 1e-6:
        return "point"
    chord = distance(points[0], points[-1])
    is_straight = chord / max(length, 1e-6) >= straightness_chord_ratio
    dx_val = points[-1][0] - points[0][0]
    dy_val = points[-1][1] - points[0][1]
    angle = abs(math.degrees(math.atan2(dy_val, dx_val)))
    horizontal_angle = min(angle, abs(180.0 - angle))
    vertical_angle = abs(90.0 - angle)
    if is_straight and horizontal_angle <= horizontal_angle_degrees:
        return "horizontal_straight"
    if is_straight and vertical_angle <= horizontal_angle_degrees:
        return "vertical_straight"
    return "curved_open"




def topology_repair_kwargs(config) -> dict:
    """The baseline-topology repairs a strategy or crop config asks for (``baseline_single_pass``,
    ``ring_close_min_turns``, ``ring_check_closed``), as keyword arguments of
    ``normalize_baseline_topology``, so the line-segmentation strategy and the unwrap normalise every
    baseline the same way."""
    config = config or {}
    kwargs = {}
    if config.get("baseline_single_pass"):
        kwargs["baseline_single_pass"] = True
    if config.get("ring_close_min_turns"):
        kwargs["ring_close_min_turns"] = float(config["ring_close_min_turns"])
    if config.get("ring_check_closed"):
        kwargs["ring_check_closed"] = True
    return kwargs

def _ring_fit(points, *, min_points: int = 8, max_residual: float = 0.10, min_turns: float = 0.75,
                       max_turns: float = 1.15):
    """A least-squares circle through the points; None
    unless the radial residual's 90th percentile is at most ``max_residual`` x R, the angle around
    the centre sweeps monotonically (90% of the steps one way) and covers ``min_turns`` to
    ``max_turns`` turns. Returns (unwrapped angles, turns)."""
    import numpy as np

    pts = np.asarray([[float(p[0]), float(p[1])] for p in points], dtype=np.float64).reshape(-1, 2)
    if len(pts) < min_points:
        return None
    lhs = np.c_[2.0 * pts, np.ones(len(pts))]
    sol = np.linalg.lstsq(lhs, (pts ** 2).sum(axis=1), rcond=None)[0]
    centre = sol[:2]
    radius = float(np.sqrt(max(sol[2] + centre @ centre, 1e-9)))
    residual = np.abs(np.linalg.norm(pts - centre, axis=1) - radius) / radius
    if float(np.percentile(residual, 90)) > max_residual:
        return None
    theta = np.unwrap(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))
    steps = np.diff(theta)
    if not len(steps) or float(np.mean(np.sign(steps) == np.sign(np.median(steps)))) < 0.9:
        return None
    turns = abs(float(theta[-1] - theta[0])) / (2.0 * math.pi)
    if turns < min_turns or turns > max_turns:
        return None
    return theta, turns


def _close_ring(points, *, min_turns: float):
    """Repair ``ring_close_min_turns``: an open walk that is a near-complete ring (see
    ``_ring_fit``, at least 8 points) is closed along its circle (points beyond one full
    turn dropped), so the closed-ring code cuts it at the top. None if it does not qualify."""
    fit = _ring_fit(points, min_points=8, min_turns=min_turns)
    if fit is None:
        return None
    theta, _ = fit
    kept = [list(points[i]) for i in range(len(points)) if abs(float(theta[i] - theta[0])) < 2.0 * math.pi - 1e-6]
    if len(kept) < 3:
        return None
    return kept + [list(kept[0])]


def _spine(points, tolerance: float, *, force: bool = False):
    """Repair ``baseline_single_pass``: a walk that re-traverses itself (the GNN export's
    backtracking trace of a line with a spur: near-duplicate vertices, and a walk more than 1.3 x the
    minimum spanning tree of its distinct vertices) is replaced by its longest simple path through
    the walk's own edges (the diameter of their minimum spanning tree). ``force`` skips the
    re-traversal test. None when nothing changes."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
    from scipy.spatial.distance import pdist, squareform

    pts = [[float(p[0]), float(p[1])] for p in points]
    if len(pts) < 3:
        return None
    unique: list[list[float]] = []
    index: list[int] = []
    for point in pts:
        found = next((k for k, q in enumerate(unique) if distance(point, q) <= tolerance), None)
        if found is None:
            unique.append(point)
            found = len(unique) - 1
        index.append(found)
    if len(unique) < 3:
        return None
    if not force:
        if len(pts) - len(unique) < 2:
            return None
        tree_length = float(minimum_spanning_tree(squareform(pdist(np.asarray(unique)))).sum())
        if polyline_length(pts) <= 1.3 * max(tree_length, 1e-6):
            return None
    rows, cols, weights = [], [], []
    for a, b in zip(index[:-1], index[1:]):
        if a != b:
            rows.append(a)
            cols.append(b)
            weights.append(max(distance(unique[a], unique[b]), 1e-6))
    if not rows:
        return None
    graph = coo_matrix((weights, (rows, cols)), shape=(len(unique), len(unique))).tocsr()
    graph = graph.maximum(graph.T)
    tree = minimum_spanning_tree(graph)
    tree = tree.maximum(tree.T)
    first = dijkstra(tree, directed=False, indices=0)
    far = int(np.argmax(np.where(np.isfinite(first), first, -1.0)))
    dist, pred = dijkstra(tree, directed=False, indices=far, return_predecessors=True)
    end = int(np.argmax(np.where(np.isfinite(dist), dist, -1.0)))
    path = [end]
    while path[-1] != far and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    if len(path) < 2:
        return None
    return [list(unique[k]) for k in reversed(path)]

def normalize_baseline_topology(
    points: Iterable[Iterable[float]],
    *,
    mirror_match_tolerance: float = 4.0,
    closed_path_tolerance: float = 12.0,
    min_mirror_pairs: int = 3,
    straightness_chord_ratio: float = 0.985,
    horizontal_angle_degrees: float = 12.0,
    reading_order: str = "left_to_right",
    circular_direction: str = "clockwise",
    reading_direction: Iterable[float] | None = None,
    reading_cut_point: Iterable[float] | None = None,
    baseline_single_pass: bool = False,
    ring_close_min_turns: float = 0.0,
    ring_check_closed: bool = False,
) -> BaselineTopology:
    original_points = as_float_points(points)
    normalized_reading_direction = _normalize_optional_vector(reading_direction)
    normalized_reading_cut_point = _normalize_optional_point(reading_cut_point)
    normalization_actions: list[str] = []
    split_index, mean_mirror_distance, max_mirror_distance, mirror_pair_count = _detect_out_and_back_split(
        original_points,
        mirror_match_tolerance=mirror_match_tolerance,
        min_mirror_pairs=min_mirror_pairs,
    )
    out_and_back_detection = "mirror_pairs" if split_index is not None else None
    short_tail_trimmed = False
    dominant_axis_deduped = False
    dominant_axis = None
    repeated_near_point_count = 0

    if split_index is None:
        (
            short_split_index,
            short_mean_mirror_distance,
            short_max_mirror_distance,
            short_mirror_pair_count,
        ) = _detect_out_and_back_split(
            original_points,
            mirror_match_tolerance=mirror_match_tolerance,
            min_mirror_pairs=1,
        )
        if (
            short_split_index is not None
            and (short_mirror_pair_count or 0) < min_mirror_pairs
            and not _short_tail_creates_fake_closed_loop(
                original_points,
                short_split_index,
                closed_path_tolerance=closed_path_tolerance,
                mirror_match_tolerance=mirror_match_tolerance,
            )
        ):
            split_index = short_split_index
            mean_mirror_distance = short_mean_mirror_distance
            max_mirror_distance = short_max_mirror_distance
            mirror_pair_count = short_mirror_pair_count
            out_and_back_detection = "short_tail"
            short_tail_trimmed = True
            normalization_actions.append("short_tail_trimmed")

    if split_index is not None:
        normalized_points = original_points[: split_index + 1]
        if out_and_back_detection == "mirror_pairs":
            normalization_actions.append("out_and_back")
    else:
        normalized_points = list(original_points)

    is_closed = (
        len(normalized_points) >= 3
        and distance(normalized_points[0], normalized_points[-1]) <= closed_path_tolerance
    )
    if not is_closed:
        deduped_points, deduped_axis, repeated_count = _dominant_axis_dedupe(
            original_points,
            mirror_match_tolerance=mirror_match_tolerance,
            horizontal_angle_degrees=horizontal_angle_degrees,
        )
        repeated_near_point_count = repeated_count
        if deduped_points is not None:
            normalized_points = deduped_points
            dominant_axis_deduped = True
            dominant_axis = deduped_axis
            normalization_actions.append("dominant_axis_deduped")
            is_closed = (
                len(normalized_points) >= 3
                and distance(normalized_points[0], normalized_points[-1]) <= closed_path_tolerance
            )
    else:
        _, repeated_near_point_count = _near_unique_points(original_points, mirror_match_tolerance)

    # Baseline-topology repairs (see topology_repair_kwargs); off by default. Lines with a reading
    # annotation are never touched. The action names are part of the stored line metadata.
    if normalized_reading_direction is None:
        if ring_check_closed and is_closed and _ring_fit(normalized_points[:-1], min_points=4) is None:
            # a closed walk that is not ring-like (e.g. a GNN cycle over a few collinear nodes): read it as an open line
            normalized_points = _spine(normalized_points, mirror_match_tolerance, force=True) or normalized_points[:-1]
            is_closed = False
            normalization_actions.append("research_ring_check_opened")
        if baseline_single_pass and not is_closed:
            spine = _spine(normalized_points, mirror_match_tolerance)
            if spine is not None:
                normalized_points = spine
                normalization_actions.append("research_single_pass_spine")
        if ring_close_min_turns > 0 and not is_closed:
            ring = _close_ring(normalized_points, min_turns=float(ring_close_min_turns))
            if ring is not None:
                normalized_points = ring
                is_closed = True
                normalization_actions.append("research_ring_closed")

    cut_index = None
    orientation_action = "preserved"

    if is_closed:
        if normalized_reading_direction is not None:
            normalized_points, cut_index, orientation_action = _orient_closed_path_to_reading_direction(
                normalized_points,
                reading_direction=normalized_reading_direction,
                reading_cut_point=normalized_reading_cut_point,
                closed_path_tolerance=closed_path_tolerance,
            )
            normalization_actions.append(orientation_action)
        else:
            normalized_points, cut_index = _cut_closed_path_at_top(
                normalized_points,
                closed_path_tolerance=closed_path_tolerance,
            )
            if cut_index is not None:
                normalization_actions.append("cut_at_top")
            area_points = (
                normalized_points[:-1]
                if (
                    len(normalized_points) >= 2
                    and distance(normalized_points[0], normalized_points[-1]) <= closed_path_tolerance
                )
                else normalized_points
            )
            area = signed_area(area_points)
            wants_clockwise = circular_direction == "clockwise"
            is_clockwise_in_image_space = area > 0
            if wants_clockwise != is_clockwise_in_image_space and len(normalized_points) > 2:
                ring = (
                    normalized_points[:-1]
                    if distance(normalized_points[0], normalized_points[-1]) <= closed_path_tolerance
                    else normalized_points
                )
                reversed_ring = list(reversed(ring))
                cut_index = min(range(len(reversed_ring)), key=lambda idx: (reversed_ring[idx][1], reversed_ring[idx][0]))
                normalized_points = reversed_ring[cut_index:] + reversed_ring[:cut_index] + [reversed_ring[cut_index]]
                orientation_action = "reversed_to_clockwise" if wants_clockwise else "reversed_to_counterclockwise"
                normalization_actions.append(orientation_action)
            elif cut_index is not None:
                orientation_action = "cut_at_top"
    elif normalized_reading_direction is not None and len(normalized_points) >= 2:
        normalized_points, orientation_action = _orient_open_path_to_reading_direction(
            normalized_points,
            reading_direction=normalized_reading_direction,
            reading_cut_point=normalized_reading_cut_point,
        )
        normalization_actions.append(orientation_action)
    elif normalized_reading_direction is not None and len(normalized_points) == 1:
        orientation_action = "annotated_point_direction"
        normalization_actions.append(orientation_action)
    elif reading_order == "left_to_right" and len(normalized_points) >= 2:
        normalized_points, orientation_action = _orient_open_path_to_script_default(normalized_points)
        if orientation_action != "preserved":
            normalization_actions.append(orientation_action)

    kind = _line_kind(
        normalized_points,
        is_closed,
        straightness_chord_ratio=straightness_chord_ratio,
        horizontal_angle_degrees=horizontal_angle_degrees,
    )
    return BaselineTopology(
        original_points=original_points,
        normalized_points=normalized_points,
        original_point_count=len(original_points),
        normalized_point_count=len(normalized_points),
        split_index=split_index,
        mirror_pair_count=mirror_pair_count,
        mirror_match_tolerance=float(mirror_match_tolerance),
        mean_mirror_distance=mean_mirror_distance,
        max_mirror_distance=max_mirror_distance,
        was_out_and_back=split_index is not None,
        out_and_back_detection=out_and_back_detection,
        short_tail_trimmed=short_tail_trimmed,
        dominant_axis_deduped=dominant_axis_deduped,
        dominant_axis=dominant_axis,
        repeated_near_point_count=repeated_near_point_count,
        normalization_actions=normalization_actions,
        is_closed=is_closed,
        closed_path_tolerance=float(closed_path_tolerance),
        cut_index=cut_index,
        baseline_length=polyline_length(normalized_points),
        line_kind=kind,
        orientation_action=orientation_action,
        reading_direction=normalized_reading_direction,
        reading_cut_point=normalized_reading_cut_point,
    )


def nearest_point_on_polyline(point: Iterable[float], points: list[list[float]]) -> NearestPoint:
    px_val, py_val = float(point[0]), float(point[1])
    if not points:
        return NearestPoint(float("inf"), (px_val, py_val), -1, 0.0, (1.0, 0.0), 0.0)
    if len(points) == 1:
        only = points[0]
        return NearestPoint(distance((px_val, py_val), only), (only[0], only[1]), 0, 0.0, (1.0, 0.0), 0.0)

    # The best segment's values are kept as a tuple and its NearestPoint (and tangent) built once at
    # the end: this loop runs for every contour point of every component, once per segment.
    best_values = None  # (distance, nearest_x, nearest_y, index, ratio, vx_val, vy_val, arc_length)
    arc_before = 0.0
    for index in range(len(points) - 1):
        start = points[index]
        end = points[index + 1]
        vx_val = end[0] - start[0]
        vy_val = end[1] - start[1]
        segment_length_sq = vx_val * vx_val + vy_val * vy_val
        if segment_length_sq <= 1e-9:
            arc_before += math.sqrt(segment_length_sq)
            continue
        ratio = ((px_val - start[0]) * vx_val + (py_val - start[1]) * vy_val) / segment_length_sq
        ratio = max(0.0, min(1.0, ratio))
        nearest_x = start[0] + ratio * vx_val
        nearest_y = start[1] + ratio * vy_val
        segment_length = math.sqrt(segment_length_sq)
        item_distance = math.hypot(px_val - nearest_x, py_val - nearest_y)
        if best_values is None or item_distance < best_values[0]:
            best_values = (item_distance, nearest_x, nearest_y, index, ratio, vx_val, vy_val,
                           arc_before + ratio * segment_length)
        arc_before += segment_length
    best: NearestPoint | None = None
    if best_values is not None:
        item_distance, nearest_x, nearest_y, index, ratio, vx_val, vy_val, arc_length = best_values
        best = NearestPoint(
            distance=item_distance,
            point=(nearest_x, nearest_y),
            segment_index=index,
            ratio=ratio,
            tangent=_unit(vx_val, vy_val),
            arc_length=arc_length,
        )
    return best if best is not None else NearestPoint(float("inf"), (px_val, py_val), -1, 0.0, (1.0, 0.0), 0.0)


def sample_polyline(points: list[list[float]], sample_count: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]], float]:
    total_length = polyline_length(points)
    if not points:
        return [], [], 0.0
    if len(points) == 1 or total_length <= 1e-6 or sample_count <= 1:
        return [(points[0][0], points[0][1])], [(1.0, 0.0)], total_length

    segment_lengths = [distance(points[index], points[index + 1]) for index in range(len(points) - 1)]
    centers: list[tuple[float, float]] = []
    tangents: list[tuple[float, float]] = []
    segment_index = 0
    arc_before = 0.0
    for sample_index in range(sample_count):
        target = min(total_length, sample_index * total_length / max(sample_count - 1, 1))
        while segment_index < len(segment_lengths) - 1 and arc_before + segment_lengths[segment_index] < target:
            arc_before += segment_lengths[segment_index]
            segment_index += 1
        segment_length = max(segment_lengths[segment_index], 1e-6)
        ratio = max(0.0, min(1.0, (target - arc_before) / segment_length))
        start = points[segment_index]
        end = points[segment_index + 1]
        center_x = start[0] + ratio * (end[0] - start[0])
        center_y = start[1] + ratio * (end[1] - start[1])
        centers.append((center_x, center_y))
        tangents.append(_unit(end[0] - start[0], end[1] - start[1]))
    return centers, tangents, total_length
