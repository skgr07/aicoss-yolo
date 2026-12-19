"""Seeded, deliberately small synthetic probes with exact object masks.

These are controlled geometry probes, not samples from an aerial benchmark.
The protocol is fixed: four shapes x four conditions x eight seeds.
"""

import cv2
import numpy as np

SHAPES = ("ellipse", "rotated_rectangle", "airplane_proxy", "concave_star")
CONDITIONS = ("clean", "clutter", "low_contrast", "missing_boundary")


def make_case(shape, condition, seed, size=192):
    if shape not in SHAPES or condition not in CONDITIONS:
        raise ValueError("Unknown shape or condition")
    rng = np.random.default_rng(seed)
    mask = np.zeros((size, size), np.uint8)
    center = np.array([size * 0.5, size * 0.5], dtype=np.float32)
    angle = float(rng.uniform(-65, 65))
    if shape == "ellipse":
        cv2.ellipse(mask, tuple(center.astype(int)), (54, 30), angle, 0, 360, 1, -1)
    elif shape == "rotated_rectangle":
        cv2.fillPoly(mask, [np.rint(cv2.boxPoints((tuple(center), (105, 49), angle))).astype(np.int32)], 1)
    else:
        if shape == "airplane_proxy":
            vertices = np.array([
                [0, -62], [9, -19], [57, 9], [55, 20], [10, 8],
                [9, 40], [24, 52], [22, 59], [0, 51], [-22, 59],
                [-24, 52], [-9, 40], [-10, 8], [-55, 20], [-57, 9], [-9, -19],
            ], dtype=np.float32)
        else:
            theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
            radius = np.where(np.arange(12) % 2 == 0, 59, 25)
            vertices = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)]).astype(np.float32)
        rotation = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
        vertices = vertices @ rotation.T + center
        cv2.fillPoly(mask, [np.rint(vertices).astype(np.int32)], 1)
    image = np.full((size, size, 3), 32, dtype=np.uint8)
    image[mask > 0] = (205, 215, 225)
    ys, xs = np.nonzero(mask)
    pad = rng.integers(3, 12, size=4)
    box = np.array([xs.min() - pad[0], ys.min() - pad[1], xs.max() + pad[2], ys.max() + pad[3]], np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, size - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, size - 1)
    if condition == "clutter":
        # Foreground-independent strokes may intersect the object and its search band.
        for _ in range(14):
            a, b = rng.integers(5, size - 5, size=(2, 2))
            cv2.line(image, tuple(a), tuple(b), (240, 240, 240), int(rng.integers(1, 3)))
    elif condition == "low_contrast":
        image[:] = 90
        image[mask > 0] = (107, 107, 107)
        image = cv2.GaussianBlur(image, (9, 9), 2)
    elif condition == "missing_boundary":
        image[:, size // 2 - 9:size // 2 + 9] = 32
    return image, mask.astype(bool), box
