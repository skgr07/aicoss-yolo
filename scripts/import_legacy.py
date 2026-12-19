"""Extract only the four original geometry functions, without server paths."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    content = args.notebook.read_bytes()
    notebook = json.loads(content)
    cell = "".join(notebook["cells"][11]["source"])
    wanted = {"bbox_to_corners_center", "corners_to_12pts", "sort_points_around_center",
              "refine_points_far_edge_with_band"}
    functions = [ast.get_source_segment(cell, node) for node in ast.parse(cell).body
                 if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if len(functions) != len(wanted):
        raise ValueError("Expected original geometry functions in cell index 11")
    archive = root / "archive"
    archive.mkdir(exist_ok=True)
    header = (
        '# Unchanged function bodies extracted from historical notebook cell 11.\n'
        '# Model loading, absolute server paths, and execution outputs excluded.\n'
        '# Team project code: individual ownership is not inferred.\n'
        'import numpy as np\n\n'
    )
    (archive / "notebook_refinement.py").write_text(header + "\n\n".join(functions) + "\n", encoding="utf-8")
    manifest = {
        "source_notebook": args.notebook.name,
        "notebook_sha256": hashlib.sha256(content).hexdigest(),
        "cell_index_zero_based": 11,
        "cell_sha256": hashlib.sha256(cell.encode()).hexdigest(),
        "original_execution_count": notebook["cells"][11].get("execution_count"),
        "functions": sorted(wanted),
        "original_cell_outputs": ["Raw boxes (before refinement): 500", "Final boxes after NMS: 189"],
        "historical_outputs_are_not_rerun_results": True,
        "historical_detector": "YOLO11n finetuned on VisDrone; original weights unavailable locally",
    }
    (archive / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(functions)} original functions")


if __name__ == "__main__":
    main()
