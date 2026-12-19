# Provenance and interpretation

## Local historical sources inspected

| Source | Role |
| --- | --- |
| `yolo11_bbnfrez_NMSdisabled_exp.ipynb`, cells 9/11/12 | Working edge-refinement prototypes; cell 11 retained polygon visualization and used full-ray search |
| `2팀_결과보고서.pdf`, pp. 4–9 | Point-Axis extension design, reported detector metrics and limitations |
| `2팀_PPT.pdf`, pp. 17–28 | Architecture and algorithm presentation |
| `제출용그림/P0000__1.0__0___3668.png` | Historical DOTA airport image tile used for the new demo |
| `연구/edge guided.pdf` | EGNet reference, not an implementation of EGNet |
| `1912.04260.pdf` | SABL reference, not an implementation of SABL |

The full notebook is not republished: it mixes server-specific paths, training
setup, installation commands, and embedded outputs. Only relevant function bodies
are preserved. The original reports and other team materials are not bundled.

The image is from the [DOTA dataset](https://captain-whu.github.io/DOTA/), not an
original photograph by the repository maintainer. It is included as one attributed
research demonstration tile. The dataset and its full annotations are not
redistributed. No segmentation mask is available for this image in the repo.

## Report / implementation differences

| Item | Presentation/design | Code confirmed in the surviving notebook |
| --- | --- | --- |
| Inputs | Predicted Point-Axis points and angle | Points sampled from YOLO horizontal boxes; no axis prediction is used |
| 12 boundary points | Polar/query-based description | Three samples per box side; not equally spaced angles |
| Edge choice | Strongest gradient in a ray | Last nonzero Canny edge in a radial band |
| Search | Report describes center to predicted boundary + margin | Cell 11 uses that full range; cells 9/12 start near the boundary |
| Contour stabilization | Polygon smoothing | Angular sorting only; no smoothing kernel or optimization |
| Output | Semi-segmentation | Polygon visualization plus axis-aligned min/max box |

This repository reproduces the **code** and explains the design separately. It
does not claim that a full modified Point-Axis detector is present or executable.

## New real-image run

- Public Ultralytics `yolo11n-obb.pt`, pretrained for oriented aerial detection.
- Model asset URL: `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-obb.pt`.
- The original notebook fine-tuned YOLO11n on VisDrone. That exact checkpoint is
  unavailable, so the new run is **not a historical detector reproduction**.
- The new detector's OBBs are converted to enclosing HBBs solely to exercise the
  historical HBB-based refinement. Dropping angle information is an adapter,
  not a proposed improvement to the OBB detector. Original OBB corners are
  retained in `yolo_detections.json`.
- Standard COCO YOLO11n was also tried on this tile at conf 0.25 / imgsz 1024 and
  produced zero detections. That domain-mismatched model was not used to fabricate
  boxes or claimed results. No training or threshold search was performed.
- There is no independent GT mask, so the figures show geometry changes only.
- All 10 detections remain after the extra class-wise HBB NMS; no duplicate-removal
  improvement is claimed for this image.

## Historical reported metrics

The report gives mAP50/mAP75 values of 0.100/0.0500 at 3 epochs and
0.0701/0.0352 at 9 epochs with a frozen backbone and LR 1e-4. These are the
report's detector-training values, **not a before/after refinement ablation**.
The report identifies missed detections and unsuccessful training stabilization.
No historical mAP improvement or segmentation accuracy is asserted here.

## Synthetic experiment protocol

- Four generated shapes: ellipse, rotated rectangle, airplane-like proxy, concave star.
- Four paired appearance conditions: clean, clutter, low contrast, missing boundary.
- Eight seeds (0–7) per shape/condition, total 128 cases at 192×192.
- Loose input boxes are generated from the known masks with seeded padding.
  These are oracle-derived starting boxes, **not YOLO detections**.
- The same fixed original Canny thresholds and ray parameters are used throughout.
- Compare input HBB, pre-refinement 12-point polygon, refined polygon, and refined
  enclosing HBB. This separates point-sampling effects from edge-refinement effects.
- IoU uses rasterized filled polygons and exactly generated masks. It is not mAP.
- Four main figures always use ellipse/seed 0. A separate explicitly labeled
  worst-delta figure shows the most negative polygon-IoU change across all cases.
- These paired toy inputs are a mechanism check, not evidence of aerial-dataset
  generalization or a statistical significance claim.

## References and corrected bibliography

1. Zhao et al., *Projecting Points to Axes: Oriented Object Detection via Point-Axis
   Representation*, 2024. <https://arxiv.org/abs/2407.08489>.
2. Xie et al., *PolarMask: Single Shot Instance Segmentation with Polar
   Representation*, CVPR 2020. <https://arxiv.org/abs/1909.13226>.
3. Zhao et al., *EGNet: Edge Guidance Network for Salient Object Detection*,
   ICCV 2019. <https://arxiv.org/abs/1908.08297>.
4. Wang et al., *Side-Aware Boundary Localization for More Precise Object
   Detection*, ECCV 2020. <https://arxiv.org/abs/1912.04260>.
5. Bellver et al., *Budget-aware Semi-Supervised Semantic and Instance
   Segmentation*, 2019. <https://arxiv.org/abs/1905.05880>.
6. Xia et al., *DOTA: A Large-scale Dataset for Object Detection in Aerial
   Images*, 2018. <https://arxiv.org/abs/1711.10398>.
7. Ultralytics YOLO11: <https://docs.ultralytics.com/models/yolo11/>.

The report's PolarMask entry incorrectly uses arXiv:1711.10398 (DOTA). The correct
PolarMask identifier is 1909.13226. Point-Axis's two losses and polar query
initialization are prior work. Its original axis target uses a smoothed four-peak
encoding, not the simplified one-hot account in the project report. Label-cost
figures quoted from other work are motivation, not measured project savings.

## Software and asset notices

Original team code, DOTA imagery, and third-party dependencies retain their own
attribution and terms. No blanket license is assigned to those assets here.
Ultralytics code/model terms are available in its upstream repository. This repo
does not include model weights, full datasets, course handouts, or other teams'
submissions.
