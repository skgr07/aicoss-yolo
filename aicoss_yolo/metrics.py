"""Rasterized toy-mask overlap. These metrics are not detection mAP."""

import cv2
import numpy as np


def polygon_mask(points, shape):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    vertices = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [vertices], 1)
    return mask.astype(bool)


def box_mask(box, shape):
    x1, y1, x2, y2 = np.rint(box).astype(int)
    return polygon_mask([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], shape)


def mask_iou(predicted, target):
    predicted, target = np.asarray(predicted, bool), np.asarray(target, bool)
    intersection = np.logical_and(predicted, target).sum()
    union = np.logical_or(predicted, target).sum()
    return float(intersection / union) if union else 1.0
