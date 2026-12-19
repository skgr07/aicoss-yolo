"""Run controlled probes and real YOLO inference, then write honest evidence."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from .metrics import box_mask, mask_iou, polygon_mask
from .refinement import RefinementConfig, classwise_nms, refine_boxes
from .synthetic import CONDITIONS, SHAPES, make_case
from .visuals import save_real_comparison, save_real_detail, save_summary_chart, save_synthetic_case


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    versions = {}
    for name in ("numpy", "opencv-python", "matplotlib", "Pillow", "torch", "torchvision", "ultralytics"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def summarize(rows):
    keys = ("hbb_iou_before", "sampled_iou_before", "polygon_iou_after", "hbb_iou_after")
    groups = {}
    for condition in ("all", *CONDITIONS):
        selected = rows if condition == "all" else [r for r in rows if r["condition"] == condition]
        groups[condition] = {
            "n": len(selected),
            **{key: float(np.mean([r[key] for r in selected])) for key in keys},
            "improved_vs_input_hbb": sum(r["polygon_iou_after"] > r["hbb_iou_before"] + 1e-9 for r in selected),
            "degraded_vs_input_hbb": sum(r["polygon_iou_after"] < r["hbb_iou_before"] - 1e-9 for r in selected),
            "improved_vs_sampled_polygon": sum(r["polygon_iou_after"] > r["sampled_iou_before"] + 1e-9 for r in selected),
            "degraded_vs_sampled_polygon": sum(r["polygon_iou_after"] < r["sampled_iou_before"] - 1e-9 for r in selected),
        }
    return groups


def run_synthetic(output, config):
    images = output / "figures"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()
    for shape in SHAPES:
        for condition in CONDITIONS:
            for seed in range(8):
                image, target, box = make_case(shape, condition, seed)
                result, edges = refine_boxes([box], image, config)
                result = result[0]
                row = {
                    "shape": shape, "condition": condition, "seed": seed,
                    "hbb_iou_before": mask_iou(box_mask(result.original_box, target.shape), target),
                    "sampled_iou_before": mask_iou(polygon_mask(result.polygon_before, target.shape), target),
                    "polygon_iou_after": mask_iou(polygon_mask(result.polygon_after, target.shape), target),
                    "hbb_iou_after": mask_iou(box_mask(result.refined_box, target.shape), target),
                    "mean_point_displacement_px": float(result.point_displacements.mean()),
                }
                rows.append(row)
                # Predeclared examples: no best-case search or post-hoc selection.
                if seed == 0 and shape == "ellipse":
                    save_synthetic_case(images / f"synthetic_{condition}.png", image, target,
                                        result, edges, f"ellipse / {condition} / seed 0", row)
    with (output / "synthetic_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_summary_chart(images / "synthetic_summary.png", rows)
    summary = {
        "scope": "Controlled toy geometry probes; not real-data accuracy, not detection mAP",
        "protocol": "4 shapes x 4 conditions x seeds 0..7; 192x192 RGB; loose GT-derived input HBBs",
        "ground_truth": "Exactly generated binary object masks; NO pretrained detector is involved",
        "figure_selection": "ellipse, seed 0, for every condition (fixed before running)",
        "config": config.to_dict(), "groups": summarize(rows),
    }
    save_json(output / "synthetic_summary.json", summary)
    save_json(output / "synthetic_run.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
        "elapsed_seconds_including_figures": time.perf_counter() - started,
        "config": config.to_dict(), "total_cases": len(rows),
    })
    print(json.dumps({"synthetic": summary["groups"]}, ensure_ascii=False))


def get_detections(args, image):
    if args.detections:
        saved = json.loads(args.detections.read_text(encoding="utf-8"))
        if saved["input_sha256"] != sha256(args.image):
            raise ValueError("Cached detections belong to a different image")
        saved["geometry_replay"] = True
        return saved
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".cache/ultralytics"))
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    detector = YOLO(str(args.model))
    started = time.perf_counter()
    result = detector.predict(image, conf=args.conf, imgsz=args.imgsz, device="cpu", verbose=False)[0]
    oriented = result.obb is not None
    det = result.obb if oriented else result.boxes
    payload = {
        "model": args.model.name, "task": "obb" if oriented else "detect", "conf": args.conf,
        "imgsz": args.imgsz, "device": "cpu", "elapsed_seconds": time.perf_counter() - started,
        "names": detector.names, "boxes_xyxy": det.xyxy.cpu().tolist(),
        "scores": det.conf.cpu().tolist(), "classes": det.cls.cpu().int().tolist(),
        "input_sha256": sha256(args.image), "weights_sha256": sha256(args.model),
        "obb_to_enclosing_hbb": oriented, "historical_coss_weights": False,
    }
    if oriented:
        payload["oriented_corners"] = det.xyxyxyxy.cpu().tolist()
    return payload


def run_real(args, config):
    image_bgr = cv2.imread(str(args.image))
    if image_bgr is None:
        raise ValueError(f"Cannot load image: {args.image}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    detections = get_detections(args, image_bgr)
    results, edges = refine_boxes(detections["boxes_xyxy"], image, config)
    if not results:
        raise ValueError("No detections. Provide a suitable model or saved detection JSON.")
    before = np.stack([r.original_box for r in results])
    after = np.stack([r.refined_box for r in results])
    kept_before = classwise_nms(before, detections["scores"], detections["classes"])
    kept_after = classwise_nms(after, detections["scores"], detections["classes"])
    images = args.output / "figures"
    images.mkdir(parents=True, exist_ok=True)
    save_real_comparison(images / "aerial_before_after.png", image, results)
    chosen = int(np.argmax(detections["scores"]))
    save_real_detail(images / "aerial_detail.png", image, results[chosen], edges)
    cv2.imwrite(str(images / "aerial_edges.png"), edges)
    summary = {
        "scope": "Actual image and YOLO inference; unlabeled qualitative geometry demo",
        "accuracy_claim": "No mask GT or before/after mAP; point movement is not accuracy improvement",
        "detector": detections["model"], "historical_coss_weights": False,
        "obb_to_enclosing_hbb": detections.get("task") == "obb",
        "original_detections": len(results),
        "baseline_nms_kept": kept_before.tolist(), "refined_nms_kept": kept_after.tolist(),
        "geometry_nms_threshold": 0.5,
        "moved_points": int(sum(np.count_nonzero(r.point_displacements > 1e-6) for r in results)),
        "total_boundary_points": 12 * len(results),
        "mean_displacement_px": float(np.concatenate([r.point_displacements for r in results]).mean()),
        "config": config.to_dict(), "detail_selection": "highest confidence detection",
    }
    save_json(args.output / "yolo_detections.json", detections)
    save_json(args.output / "real_refinement.json", [r.to_dict() for r in results])
    save_json(args.output / "real_summary.json", summary)
    save_json(args.output / "real_run.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
        "image": args.image.name, "input_sha256": sha256(args.image),
        "source": "cached geometry replay" if args.detections else "fresh YOLO CPU inference",
    })
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--image", type=Path, default=Path("examples/aerial_dota.png"))
    parser.add_argument("--model", type=Path, default=Path(".cache/yolo11n-obb.pt"))
    parser.add_argument("--detections", type=Path, help="Replay supplied detections without downloading YOLO")
    parser.add_argument("--output", type=Path, default=Path("artifacts/reproduction"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--start-mode", choices=["full", "near"], default="full")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = RefinementConfig(start_mode=args.start_mode)
    if args.synthetic or not args.real:
        run_synthetic(args.output, config)
    if args.real:
        args.model.parent.mkdir(parents=True, exist_ok=True)
        run_real(args, config)


if __name__ == "__main__":
    main()
