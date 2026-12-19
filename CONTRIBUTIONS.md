# Contributions and scope

## Historical AI COSS team project

The historical report lists **Team 2: Im Gayoung, Kim Eunju, Kong Gyurim**.
The report proposes a Point-Axis-based contour-refinement extension. The surviving
YOLO notebook contains an implementation of Canny-based radial-band point
alignment and before/after visualizations.

**The files do not establish which team member authored each function.** This
repository preserves team attribution. Its presence on skgr07's profile does not
assign sole authorship of all historical code to the account owner.

## Historical implementation preserved here

- `archive/notebook_refinement.py`: four unchanged function bodies from cell
  index 11 of `yolo11_bbnfrez_NMSdisabled_exp.ipynb`.
- `archive/source_manifest.json`: notebook/cell checksums and extraction metadata.
- The original fine-tuned VisDrone weights and original server-side data paths
  were unavailable. They are not reconstructed or claimed to have been rerun.

## December 2026 packaging and reproduction

The current cleanup adds a configurable NumPy interface, input checks, CPU demo,
tests against the archived functions, fixed synthetic probes, public pretrained
YOLO inference, raw result files, and explanatory figures/documentation.
These additions were prepared with AI assistance and are separated from the
historical algorithm. New reproduction measurements are dated in their JSONs.

## Prior work

Point-Axis representation, Oriented DETR, max-projection loss, cross-axis loss,
Canny edges, YOLO, and NMS are established work. The project-specific addition
documented here is the integration of side-sampled points, radial-band edge
alignment, and polygon/HBB construction. Global algorithmic novelty has not been
established by a systematic prior-art review.
