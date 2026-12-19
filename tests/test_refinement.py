import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np

from aicoss_yolo.metrics import mask_iou
from aicoss_yolo.refinement import (
    RefinementConfig, bbox_to_corners_center, classwise_nms, corners_to_12pts,
    refine_boxes, refine_points_far_edge_with_band,
)


class RefinerTests(unittest.TestCase):
    def test_parity_with_original_notebook_function(self):
        path = Path(__file__).resolve().parents[1] / "archive/notebook_refinement.py"
        spec = importlib.util.spec_from_file_location("legacy", path)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        rng = np.random.default_rng(20261219)
        for _ in range(12):
            edges = (rng.random((96, 96)) > 0.87).astype(np.uint8) * 255
            corners, center = bbox_to_corners_center([18, 21, 74, 78])
            points = np.vstack([corners_to_12pts(corners), center])
            expected = legacy.refine_points_far_edge_with_band(edges, points, band_width=2, step_r=1.0)
            actual = refine_points_far_edge_with_band(edges, points)
            np.testing.assert_array_equal(actual, expected)

    def test_no_edges_preserves_points_and_box(self):
        image = np.zeros((64, 64, 3), np.uint8)
        rows, edges = refine_boxes([[10, 12, 40, 46]], image)
        self.assertFalse(edges.any())
        np.testing.assert_array_equal(rows[0].polygon_before, rows[0].polygon_after)
        np.testing.assert_array_equal(rows[0].refined_box, [10, 12, 40, 46])

    def test_last_edge_not_strongest_edge(self):
        edges = np.zeros((80, 80), np.uint8)
        edges[40, 45] = 255
        edges[40, 55] = 1
        points = np.vstack([np.tile([60, 40], (12, 1)), [40, 40]]).astype(np.float32)
        actual = refine_points_far_edge_with_band(edges, points, RefinementConfig(band_width=0))
        np.testing.assert_array_equal(actual[0], [55, 40])

    def test_output_is_clipped_at_image_border(self):
        image = np.zeros((48, 48, 3), np.uint8)
        cv2.rectangle(image, (1, 1), (46, 46), (255, 255, 255), 1)
        rows, _ = refine_boxes([[-10, -4, 60, 55]], image)
        self.assertTrue(np.isfinite(rows[0].polygon_after).all())
        self.assertTrue((rows[0].polygon_after >= 0).all())
        self.assertTrue((rows[0].polygon_after <= 47).all())

    def test_invalid_steps_and_boxes_are_rejected(self):
        with self.assertRaises(ValueError):
            RefinementConfig(step_r=0)
        with self.assertRaises(ValueError):
            RefinementConfig(step_r=float("nan"))
        with self.assertRaises(ValueError):
            refine_boxes([[4, 4, 2, 8]], np.zeros((10, 10, 3), np.uint8))

    def test_empty_detection_batch(self):
        rows, edges = refine_boxes([], np.zeros((10, 10, 3), np.uint8))
        self.assertEqual(rows, [])
        self.assertEqual(edges.shape, (10, 10))

    def test_nms_keeps_other_classes(self):
        keep = classwise_nms([[0, 0, 10, 10]] * 3, [0.9, 0.8, 0.7], [0, 0, 1])
        self.assertEqual(keep.tolist(), [0, 2])

    def test_mask_overlap_known_value(self):
        a = np.array([[1, 1], [0, 0]], bool)
        b = np.array([[1, 0], [1, 0]], bool)
        self.assertAlmostEqual(mask_iou(a, b), 1 / 3)


if __name__ == "__main__":
    unittest.main()
