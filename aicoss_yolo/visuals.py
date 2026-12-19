"""Figures generated from actual run arrays with consistent colors and scales."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})


def overlay(ax, image, box=None, polygon=None, center=None, rays=False, color="#00d7b4"):
    ax.imshow(image)
    if box is not None:
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor="#ff6262", linewidth=1.5))
    if polygon is not None:
        ax.add_patch(Polygon(polygon, closed=True, fill=False, edgecolor=color, linewidth=1.6))
        ax.scatter(polygon[:, 0], polygon[:, 1], s=11, color=color, zorder=5)
        if center is not None:
            ax.scatter(*center, marker="+", s=45, color="#ffdc80", zorder=6)
            if rays:
                for point in polygon:
                    ax.plot([center[0], point[0]], [center[1], point[1]], color="#ffdc80", alpha=0.6, linewidth=0.7)
    ax.set_axis_off()


def save_synthetic_case(path, image, target, result, edges, title, values):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), constrained_layout=True)
    overlay(axes[0], image, result.original_box)
    axes[0].set_title(f"Input HBB\nMask IoU {values['hbb_iou_before']:.3f}")
    overlay(axes[1], image, polygon=result.polygon_before, center=result.center, rays=True, color="#559dff")
    axes[1].set_title(f"12 side samples\nMask IoU {values['sampled_iou_before']:.3f}")
    axes[2].imshow(edges, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Canny edges\nNo learned mask")
    axes[2].set_axis_off()
    overlay(axes[3], image, polygon=result.polygon_after, center=result.center)
    axes[3].contour(target.astype(float), levels=[0.5], colors=["#ffdc80"], linewidths=0.8)
    axes[3].set_title(f"Edge-refined polygon\nMask IoU {values['polygon_iou_after']:.3f}")
    fig.suptitle(title + " | synthetic probe, known mask; yellow = GT boundary", fontsize=11)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def save_real_comparison(path, image, results, title="Actual YOLO inference + original refinement"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    for ax in axes:
        ax.imshow(image)
        ax.set_axis_off()
    for index, result in enumerate(results):
        x1, y1, x2, y2 = result.original_box
        axes[0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor="#ff6262", linewidth=1.4))
        axes[0].text(x1, max(y1 - 4, 0), str(index), fontsize=8, color="white",
                     bbox={"facecolor": "#222222", "pad": 1, "alpha": 0.7})
        axes[1].add_patch(Polygon(result.polygon_before, fill=False, edgecolor="#559dff", linewidth=1.3))
        axes[2].add_patch(Polygon(result.polygon_after, fill=False, edgecolor="#00d7b4", linewidth=1.5))
        axes[2].scatter(result.polygon_after[:, 0], result.polygon_after[:, 1], s=6, color="#00d7b4")
    axes[0].set_title(f"YOLO detections -> enclosing HBBs ({len(results)})")
    axes[1].set_title("Before: 12 side-sampled polygons")
    axes[2].set_title("After: farthest Canny edge in each band")
    fig.suptitle(title + "\nQualitative only: no ground-truth object masks", fontsize=12)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def save_real_detail(path, image, result, edges):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
    overlay(axes[0], image, result.original_box, result.polygon_before, result.center, True, "#559dff")
    overlay(axes[1], np.repeat(edges[:, :, None], 3, axis=2), polygon=result.polygon_after, center=result.center, rays=True)
    overlay(axes[2], image, result.original_box, result.polygon_after, result.center, True)
    x1, y1, x2, y2 = result.original_box
    pad = 18
    for ax in axes:
        ax.set_xlim(max(x1 - pad, 0), min(x2 + pad, image.shape[1] - 1))
        ax.set_ylim(min(y2 + pad, image.shape[0] - 1), max(y1 - pad, 0))
    for ax, name in zip(axes, ["Before + radial directions", "Canny + selected points", "After + original red HBB"]):
        ax.set_title(name)
    fig.suptitle("Highest-confidence detection | position change is not proof of accuracy gain")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def save_summary_chart(path, rows):
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    keys = ("hbb_iou_before", "sampled_iou_before", "polygon_iou_after", "hbb_iou_after")
    labels = ("Input HBB", "12-point polygon", "Refined polygon", "Refined enclosing HBB")
    colors = ("#e97878", "#649df4", "#16a98e", "#9a8adb")
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    x = np.arange(len(conditions))
    for j, (key, label, color) in enumerate(zip(keys, labels, colors)):
        means = [np.mean([r[key] for r in rows if r["condition"] == c]) for c in conditions]
        ax.bar(x + (j - 1.5) * 0.19, means, 0.18, label=label, color=color)
    ax.set_xticks(x, [c.replace("_", " ") for c in conditions])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean rasterized mask IoU")
    ax.set_title("128 fixed synthetic probes | four shapes x four conditions x eight seeds")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
