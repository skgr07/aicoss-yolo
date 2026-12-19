"""Canny + radial-band point alignment; no learned segmentation or smoothing.

The full-ray mode preserves the algorithm in historical notebook cell 11.
The near-boundary mode preserves the alternative in cells 9/12. Input validation,
configurable constants, clipping, and a NumPy-only result interface are new.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RefinementConfig:
    canny_low: int = 100
    canny_high: int = 200
    band_width: int = 2
    step_r: float = 1.0
    extra_margin: float = 5.0
    start_mode: str = "full"
    near_distance: float = 10.0

    def __post_init__(self):
        if not 0 <= self.canny_low <= self.canny_high:
            raise ValueError("Canny thresholds must satisfy 0 <= low <= high")
        if not isinstance(self.band_width, int) or self.band_width < 0:
            raise ValueError("band_width must be a nonnegative integer")
        if not np.isfinite(self.step_r) or self.step_r <= 0:
            raise ValueError("step_r must be finite and positive")
        if not np.isfinite(self.extra_margin) or self.extra_margin < 0:
            raise ValueError("extra_margin must be finite and nonnegative")
        if not np.isfinite(self.near_distance) or self.near_distance < 0:
            raise ValueError("near_distance must be finite and nonnegative")
        if self.start_mode not in {"full", "near"}:
            raise ValueError("start_mode must be 'full' or 'near'")

    def to_dict(self):
        return asdict(self)


@dataclass
class RefinedDetection:
    original_box: np.ndarray
    refined_box: np.ndarray
    center: np.ndarray
    polygon_before: np.ndarray
    polygon_after: np.ndarray
    point_displacements: np.ndarray

    def to_dict(self):
        return {name: value.tolist() for name, value in vars(self).items()}


def bbox_to_corners_center(box):
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float32)
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
    return corners, center


def corners_to_12pts(corners):
    # Three samples per side. These are NOT twelve equally spaced angles.
    return np.array(
        [corners[i] * (1 - t) + corners[(i + 1) % 4] * t
         for i in range(4) for t in (0.25, 0.5, 0.75)],
        dtype=np.float32,
    )


def sort_points_around_center(boundary, center):
    vectors = boundary - center[None, :]
    return boundary[np.argsort(np.arctan2(vectors[:, 1], vectors[:, 0]))]


def refine_points_far_edge_with_band(edge_map, points, config=None):
    """Keep the last nonzero edge encountered while advancing along each ray.

    `band_width=2` checks five transverse samples at each radial step. This is
    not a strongest-gradient argmax. No edge means the original point is kept.
    """
    config = config or RefinementConfig()
    if edge_map.ndim != 2 or min(edge_map.shape) == 0:
        raise ValueError("edge_map must be a nonempty 2-D array")
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (13, 2) or not np.isfinite(points).all():
        raise ValueError("points must contain 12 boundary points and one center")
    height, width = edge_map.shape
    center = points[-1].copy()
    refined = []
    for point in points[:-1]:
        direction = point - center
        radius = np.linalg.norm(direction)
        if radius < 1e-3:
            refined.append(point)
            continue
        unit = direction / radius
        normal = np.array([-unit[1], unit[0]], dtype=np.float32)
        radius_max = radius + config.extra_margin
        radius_at = 0.0 if config.start_mode == "full" else max(radius - config.near_distance, 0)
        candidate = None
        while radius_at <= radius_max:
            base = center + radius_at * unit
            base_x, base_y = int(round(base[0])), int(round(base[1]))
            if base_x < 0 or base_x >= width or base_y < 0 or base_y >= height:
                break
            for offset in range(-config.band_width, config.band_width + 1):
                query = base + offset * normal
                x, y = int(round(query[0])), int(round(query[1]))
                if 0 <= x < width and 0 <= y < height and edge_map[y, x] > 0:
                    candidate = query
            radius_at += config.step_r
        refined.append(point if candidate is None else candidate)
    return np.concatenate([np.stack(refined), center[None, :]], axis=0)


def refine_boxes(boxes, image_rgb, config=None):
    """Return refined polygons, enclosing HBBs, and the shared Canny edge map."""
    config = config or RefinementConfig()
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("image_rgb must be uint8 H x W x 3")
    height, width = image_rgb.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("image must be at least 2 x 2")
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if not np.isfinite(boxes).all():
        raise ValueError("boxes must be finite")
    if len(boxes) and ((boxes[:, 2:] - boxes[:, :2]) <= 0).any():
        raise ValueError("boxes must have positive width and height")
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, config.canny_low, config.canny_high)
    output = []
    for original in boxes:
        box = original.copy()
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)
        corners, center = bbox_to_corners_center(box)
        boundary = corners_to_12pts(corners)
        points = np.vstack([boundary, center])
        refined = refine_points_far_edge_with_band(edges, points, config)
        displacement = np.linalg.norm(refined[:-1] - boundary, axis=1)
        after = sort_points_around_center(refined[:-1], center)
        after[:, 0] = np.clip(after[:, 0], 0, width - 1)
        after[:, 1] = np.clip(after[:, 1], 0, height - 1)
        refined_box = np.array([*after.min(axis=0), *after.max(axis=0)], dtype=np.float32)
        output.append(RefinedDetection(
            box, refined_box, center, sort_points_around_center(boundary, center), after, displacement,
        ))
    return output, edges


def classwise_nms(boxes, scores, classes, iou_threshold=0.5):
    """Deterministic NumPy HBB NMS; polygon overlap is not evaluated here."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes)
    if not (len(boxes) == len(scores) == len(classes)):
        raise ValueError("boxes, scores, classes must have equal lengths")
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    kept = []
    for class_id in np.unique(classes):
        indices = np.flatnonzero(classes == class_id)
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        while len(indices):
            first = indices[0]
            kept.append(int(first))
            rest = indices[1:]
            if not len(rest):
                break
            low = np.maximum(boxes[first, :2], boxes[rest, :2])
            high = np.minimum(boxes[first, 2:], boxes[rest, 2:])
            intersection = np.maximum(high - low, 0).prod(axis=1)
            area_first = np.maximum(boxes[first, 2:] - boxes[first, :2], 0).prod()
            area_rest = np.maximum(boxes[rest, 2:] - boxes[rest, :2], 0).prod(axis=1)
            union = area_first + area_rest - intersection
            overlap = intersection / np.maximum(union, 1e-12)
            indices = rest[overlap <= iou_threshold]
    return np.array(sorted(kept, key=lambda i: (-float(scores[i]), i)), dtype=int)
