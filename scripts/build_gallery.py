"""Build the static results page from measured artifacts, without invented values."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aicoss_yolo.demo import save_json
from aicoss_yolo.refinement import refine_boxes
from aicoss_yolo.synthetic import make_case
from aicoss_yolo.visuals import save_synthetic_case


def main():
    import csv

    artifacts = ROOT / "artifacts/reproduction"
    summary = json.loads((artifacts / "synthetic_summary.json").read_text(encoding="utf-8"))
    real = json.loads((artifacts / "real_summary.json").read_text(encoding="utf-8"))
    groups = summary["groups"]
    rows = list(csv.DictReader((artifacts / "synthetic_metrics.csv").open(encoding="utf-8")))
    worst = min(rows, key=lambda r: float(r["polygon_iou_after"]) - float(r["sampled_iou_before"]))
    image, target, box = make_case(worst["shape"], worst["condition"], int(worst["seed"]))
    results, edges = refine_boxes([box], image)
    values = {key: float(worst[key]) for key in ["hbb_iou_before", "sampled_iou_before", "polygon_iou_after"]}
    save_synthetic_case(artifacts / "figures/synthetic_worst_delta.png", image, target, results[0], edges,
                        f"Worst delta vs sampled polygon: {worst['shape']} / {worst['condition']} / seed {worst['seed']}", values)
    save_json(artifacts / "failure_selection.json", {
        "selection": "Minimum after-minus-sampled-polygon IoU across all 128 fixed probes",
        "case": worst,
    })
    labels = {"all": "전체", "clean": "깨끗한 경계", "clutter": "배경 선·텍스처", "low_contrast": "저대비", "missing_boundary": "일부 경계 소실"}
    table = "".join(
        f"<tr><td>{labels[key]}</td><td>{g['n']}</td><td>{g['hbb_iou_before']:.3f}</td>"
        f"<td>{g['sampled_iou_before']:.3f}</td><td class='accent'>{g['polygon_iou_after']:.3f}</td>"
        f"<td>{g['hbb_iou_after']:.3f}</td></tr>" for key, g in groups.items()
    )
    content = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI COSS YOLO · 실행 결과</title><style>
:root{--ink:#142735;--muted:#61717d;--teal:#087f75;--line:#dce5e5;--paper:#f3f6f5}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:'Malgun Gothic','Segoe UI',sans-serif;line-height:1.65}main{max-width:1240px;margin:auto;padding:42px 36px 70px}.eyebrow{letter-spacing:2px;font-size:12px;font-weight:800;color:var(--teal)}h1{font-size:42px;line-height:1.2;letter-spacing:-2px;margin:18px 0}h2{font-size:24px;margin:0 0 8px;letter-spacing:-.7px}.intro{max-width:880px;color:var(--muted);font-size:16px}.meta{font-size:12px;color:var(--muted)}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:26px 0}.kpi{background:#fff;border:1px solid var(--line);padding:18px 20px;border-radius:12px}.number{font-size:29px;font-weight:800;letter-spacing:-1px}.small{font-size:12px;color:var(--muted)}.card{background:#fff;border:1px solid var(--line);padding:24px;border-radius:14px;margin-top:20px}.tag{display:inline-block;font-size:11px;font-weight:700;padding:3px 9px;border-radius:20px;background:#e8f5f1;color:var(--teal);margin-bottom:10px}.figure{width:100%;display:block;margin-top:14px}.caption{font-size:12px;color:var(--muted);margin:12px 0 0}.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:20px}.step{padding:15px;background:#f3f7f7;border-radius:9px;font-size:13px}.step b{display:block;margin-bottom:6px;color:var(--teal)}.notice{border-left:3px solid #d9a34b;background:#fffbf3;padding:12px 16px;font-size:13px;margin-top:16px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.pair .card{padding:18px}table{width:100%;border-collapse:collapse;font-size:13px;margin-top:18px}th,td{text-align:right;padding:11px 10px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}.accent{font-weight:800;color:var(--teal)}footer{margin-top:28px;font-size:12px;color:var(--muted)}code{font-family:Consolas,monospace;font-size:12px}a{color:var(--teal)}@media(max-width:760px){main{padding:22px 16px}.kpis,.steps{grid-template-columns:1fr 1fr}.pair{grid-template-columns:1fr}h1{font-size:32px}table{font-size:10px}th,td{padding:7px 3px}}
</style></head><body><main>
<div class="eyebrow">AI COSS · COMPUTER VISION · REPRODUCTION</div>
<h1>탐지 박스에서<br>영상 경계를 따르는 점으로.</h1>
<p class="intro">기존 YOLO 실험 노트북의 <b>Canny + 방사 방향 띠 탐색</b> 후처리를 추출해 다시 실행했습니다. 모델의 탐지 결과를 12개 경계점으로 바꾸고, 각 방향에서 마지막으로 만난 엣지로 점을 이동시킵니다.</p>
<div class="meta">2026-12-19 재현 · 원본 함수 비교 포함 8 tests passed · CPU 실행 · 수치는 저장된 CSV/JSON에서 생성</div>
<div class="kpis"><div class="kpi"><div class="number">128</div><div class="small">정답 마스크가 있는 합성 실험</div></div><div class="kpi"><div class="number">__BEFORE__ → __AFTER__</div><div class="small">합성 평균 IoU · 경계점 다각형 전후</div></div><div class="kpi"><div class="number">__DETECTIONS__개</div><div class="small">실제 항공 이미지의 YOLO 검출</div></div><div class="kpi"><div class="number">__MOVED__/__POINTS__</div><div class="small">실제 이미지에서 이동한 경계점</div></div></div>
<section class="card"><span class="tag">실제 이미지 · 새 사전학습 모델 추론</span><h2>검출 위치를 유지하며 경계점 보정</h2><p class="small">왼쪽: YOLO OBB를 감싸는 수평 박스 · 가운데: 변에서 샘플링한 12점 · 오른쪽: 엣지 정렬 결과</p><img class="figure" src="../artifacts/reproduction/figures/aerial_before_after.png" alt="실제 항공 영상의 박스와 보정 전후 다각형"><p class="caption">원본 프로젝트의 DOTA 이미지 타일. 현재 데모는 공개 YOLO11n-OBB를 사용하며 당시 VisDrone 학습 가중치를 재사용하지 않았습니다. OBB의 방향 정보를 제거한 HBB는 원래 후처리 인터페이스 재현을 위한 입력입니다. 원래 OBB 대비 개선을 주장하지 않습니다.</p><div class="notice">이 이미지에는 정답 객체 마스크가 없습니다. 점의 이동과 시각적 변화는 확인할 수 있지만 실제 분할 정확도나 mAP 개선을 입증하지 않습니다.</div></section>
<section class="card"><h2>원본 코드에서 확인한 알고리즘</h2><div class="steps"><div class="step"><b>01 · 점 생성</b>박스의 각 변 25%·50%·75%에 12점 + 중심점</div><div class="step"><b>02 · 엣지 추출</b>Canny 100/200. 별도 마스크 모델 학습 없음</div><div class="step"><b>03 · 방사 탐색</b>반경 1px 간격, 수직 ±2px 띠, 바깥 여유 5px</div><div class="step"><b>04 · 점 정렬</b>마지막 엣지 선택 후 각도순 연결. 엣지가 없으면 원위치</div></div><p class="caption">가장 강한 gradient 선택이나 polygon smoothing을 구현했다고 표기하지 않습니다. Point-Axis 자체와 두 학습 손실함수는 기존 연구입니다.</p></section>
<section class="card"><span class="tag">정량 결과 · 합성 도형 한정</span><h2>윤곽 보정의 효과와 작동 조건</h2><p class="small">4가지 도형 × 4가지 조건 × 8개 seed. GT에서 만든 느슨한 박스로 시작하며, 실제 YOLO 학습·벤치마크 결과가 아닙니다.</p><table><thead><tr><th>조건</th><th>개수</th><th>입력 HBB</th><th>12점 다각형</th><th>보정 다각형</th><th>보정 HBB</th></tr></thead><tbody>__TABLE__</tbody></table><img class="figure" src="../artifacts/reproduction/figures/synthetic_summary.png" alt="모든 합성 조건의 평균 IoU 비교"><div class="notice">저대비에서는 엣지가 없어 추가 보정 효과가 0입니다. 배경이 복잡한 조건에서는 보정 HBB의 평균 IoU가 낮아집니다. 12점 샘플링 효과와 엣지 보정 효과를 구분해 비교했습니다.</div></section>
<div class="pair"><section class="card"><h2>조건이 맞는 예시</h2><p class="small">ellipse · clean · seed 0 (실행 전 고정한 예시)</p><img class="figure" src="../artifacts/reproduction/figures/synthetic_clean.png" alt="깨끗한 합성 경계의 보정"></section><section class="card"><h2>보정이 악화한 예시</h2><p class="small">전체 128개 중 다각형 IoU 변화가 가장 나쁜 사례</p><img class="figure" src="../artifacts/reproduction/figures/synthetic_worst_delta.png" alt="전체 실험 중 가장 나쁜 보정 사례"></section></div>
<footer>실행 코드: <code>python -m aicoss_yolo.demo --synthetic --real</code><br>근거: <a href="../artifacts/reproduction/synthetic_metrics.csv">전체 CSV</a> · <a href="../artifacts/reproduction/real_summary.json">실제 이미지 JSON</a> · <a href="../README.md">README</a><br>2026년 정리·재현 작업과 과거 팀 프로젝트를 구분합니다. 원본 환경·논문·데이터 출처는 README와 provenance 문서에 연결했습니다.</footer>
</main></body></html>"""
    content = (content.replace("__BEFORE__", f"{groups['all']['sampled_iou_before']:.3f}")
               .replace("__AFTER__", f"{groups['all']['polygon_iou_after']:.3f}")
               .replace("__DETECTIONS__", str(real["original_detections"]))
               .replace("__MOVED__", str(real["moved_points"]))
               .replace("__POINTS__", str(real["total_boundary_points"]))
               .replace("__TABLE__", table))
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/demo.html").write_text(content, encoding="utf-8")
    print("Built docs/demo.html and explicit worst-case figure")


if __name__ == "__main__":
    main()
