# AI COSS YOLO · Edge-guided Point Refinement

**탐지 박스의 포인트들을 영상의 엣지에 맞춰 이동시키는 후처리 알고리즘.**

AI COSS 팀 프로젝트의 YOLO 노트북에서 실제 구현을 추출하고, 실행 가능한 Python 모듈·비교 실험·결과 캡처로 정리했습니다. 박스의 각 변에서 12개 점을 샘플링한 뒤, 중심에서 각 점으로 향하는 띠 영역의 Canny 엣지를 탐색해 다각형을 구성합니다.

![실제 항공 이미지에서 실행한 YOLO 검출과 경계점 보정](artifacts/reproduction/figures/aerial_before_after.png)

*실제 DOTA 이미지 타일에서 새로 실행한 결과. 왼쪽은 공개 YOLO11n-OBB의 검출을 감싼 수평 박스, 가운데는 보정 전 12점 다각형, 오른쪽은 엣지 보정 결과입니다. 이 이미지에는 정답 마스크가 없어 시각적 변화만 비교합니다.*

| 구분 | 확인한 결과 | 평가 범위 |
| --- | --- | --- |
| 실제 이미지 실행 | YOLO 검출 **10개**, 경계점 **118/120개** 이동 | 공개 사전학습 모델·항공 이미지 1장, 정확도 평가 아님 |
| 합성 마스크 실험 | 평균 IoU **0.432 → 0.636** | 4도형 × 4조건 × 8 seed, 보정 전후 **다각형** 비교 |
| 재현 검증 | **8 tests passed** | 원본 함수와 출력 일치, 엣지 부재·입력 오류·NMS 등 |

실제 실행 수치와 그림은 [원본 CSV](artifacts/reproduction/synthetic_metrics.csv), [합성 요약](artifacts/reproduction/synthetic_summary.json), [실제 이미지 요약](artifacts/reproduction/real_summary.json)에 연결됩니다. 생성된 결과 페이지는 [docs/demo.html](docs/demo.html)을 내려받아 브라우저에서 열면 볼 수 있습니다. [실제 브라우저 캡처](docs/images/run_capture.png)도 포함했습니다.

## 문제와 접근

객체 탐지 박스는 위치를 표현하지만 비행기·선박처럼 불규칙한 객체에서는 배경도 포함합니다. 픽셀별 마스크 라벨을 추가하지 않고, 이미 얻은 탐지 결과와 영상 경계로 윤곽을 근사할 수 있는지 탐색했습니다.

프로젝트 보고서는 Point-Axis / Oriented DETR를 기반으로 한 **Points-Based Refinement**를 제안합니다. 현재 확보된 실행 코드는 **YOLO의 수평 박스를 입력받는 후처리 프로토타입**입니다. 이 저장소는 확인된 구현을 재현하고, 보고서의 설계와 구분해 설명합니다.

## 알고리즘

```mermaid
flowchart LR
    A[YOLO 수평 박스] --> B[경계점 12개 + 중심점]
    I[입력 RGB 영상] --> C[Canny 엣지]
    B --> D[방사 방향의 띠 탐색]
    C --> D
    D --> E[마지막 엣지로 점 이동]
    E --> F[각도순 정렬 및 다각형]
    F --> G[외접 수평 박스와 NMS]
```

1. **점 생성:** 박스의 각 변 25%·50%·75% 위치에서 3개씩, 총 12개 경계점을 만듭니다. 중심점을 더해 13개 점을 사용합니다.
2. **엣지 추출:** 회색조 영상에 `Canny(100, 200)`을 적용합니다.
3. **띠 탐색:** 중심에서 경계점 방향으로 1픽셀씩 이동하며 수직 방향 ±2픽셀을 검사합니다. 탐색은 경계점 바깥 5픽셀까지 진행합니다.
4. **점 보정:** 바깥으로 탐색하며 마지막으로 발견한 엣지로 점을 이동시킵니다. 엣지가 없으면 기존 점을 유지합니다.
5. **결과 구성:** 중심 기준 각도순으로 연결해 다각형을 만들고, 최소·최대 좌표로 수평 박스를 구성합니다. 클래스별 NMS를 적용할 수 있습니다.

핵심 구현: [`refinement.py`](aicoss_yolo/refinement.py). 원본에서 변경 없이 추출한 함수: [`notebook_refinement.py`](archive/notebook_refinement.py).

**구현상 의미:** 가장 강한 gradient를 선택하는 방식이 아니라 **마지막 nonzero Canny 엣지**를 선택합니다. 12점은 등각도 샘플이 아닌 박스 변의 샘플입니다. 별도의 polygon smoothing이나 학습된 마스크 head는 없습니다. 기본 `full` 모드는 원본 cell 11, `--start-mode near`는 cell 9/12의 경계 주변 탐색 변형에 대응합니다.

## 효과를 어떻게 확인했는가

### 1. 실제 이미지: 위치 변화와 실패 가능성 관찰

![최고 확신도 객체의 엣지 탐색 상세](artifacts/reproduction/figures/aerial_detail.png)

- 공개 **YOLO11n-OBB**, CPU, `imgsz=1024`, `conf=0.25`로 실제 추론했습니다.
- 당시 VisDrone fine-tuned 가중치는 확보되지 않아 사용하지 않았습니다.
- OBB를 감싼 수평 박스는 원래 후처리의 입력 형식을 맞추기 위한 변환입니다. **원래 OBB보다 개선되었다는 의미가 아닙니다.** 원래 OBB 꼭짓점도 [검출 JSON](artifacts/reproduction/yolo_detections.json)에 보존했습니다.
- 후처리 전후 추가 NMS에서 모두 10개가 유지됐습니다. 이 이미지에서 중복 제거 개선을 주장하지 않습니다.
- 정답 마스크·동일 조건의 mAP 비교가 없으므로 실제 검출·분할 정확도 향상 수치는 제시하지 않습니다.

### 2. 합성 실험: 정답 윤곽과 정량 비교

![조건별 전체 합성 실험 결과](artifacts/reproduction/figures/synthetic_summary.png)

정답 마스크를 정확히 생성할 수 있는 도형에서 메커니즘을 점검했습니다. **실제 YOLO 검출이 아닌 GT 기반의 느슨한 박스**에서 시작합니다. 원본 파라미터를 고정하고, 타원·회전 사각형·비행기 모양·오목한 별에 깨끗한 경계·배경 선·저대비·일부 경계 소실 조건을 적용했습니다.

| 조건 | 개수 | 입력 HBB IoU | 보정 전 12점 다각형 | 보정 후 다각형 | 보정 후 외접 HBB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 깨끗한 경계 | 32 | 0.379 | 0.432 | **0.833** | 0.549 |
| 배경 선·텍스처 | 32 | 0.379 | 0.432 | **0.548** | 0.370 |
| 저대비 | 32 | 0.379 | 0.432 | **0.432** | 0.379 |
| 일부 경계 소실 | 32 | 0.379 | 0.432 | **0.732** | 0.453 |
| **전체** | **128** | **0.379** | **0.432** | **0.636** | **0.438** |

**해석:** 12점 샘플링만으로 생기는 변화와 엣지 정렬의 효과를 분리했습니다. 보정 전 다각형 대비 95개가 개선, 1개가 악화, 32개가 동일했습니다. 저대비에서는 엣지가 검출되지 않아 추가 보정 효과가 없었습니다. 배경 선 조건에서는 다각형의 평균 IoU가 증가해도 외접 HBB IoU는 `0.379 → 0.370`으로 낮아졌습니다. 윤곽과 박스의 효과를 동일시할 수 없습니다.

<details>
<summary>예시와 실패 사례</summary>

**고정한 예시 — ellipse / clean / seed 0**

![깨끗한 합성 경계](artifacts/reproduction/figures/synthetic_clean.png)

**전체 128개 중 보정 전 다각형 대비 IoU 변화가 가장 나쁜 사례**

![가장 나쁜 변화 사례](artifacts/reproduction/figures/synthetic_worst_delta.png)

이 실패 사례는 결과를 보고 숨기지 않도록 전체 집합의 최소 Δ로 선택했습니다. 선택 기준과 해당 행은 [failure_selection.json](artifacts/reproduction/failure_selection.json)에 저장했습니다. 일반 예시는 실행 전에 ellipse/seed 0으로 고정했습니다.

</details>

이 실험의 IoU는 **합성 마스크에 대한 raster overlap**입니다. 실제 항공 데이터의 segmentation 성능, detection mAP, 일반화 성능으로 해석하지 않습니다.

## 재현하기

Python 3.10 이상. 이 저장소의 실행 기록은 Windows / Python 3.12.10 / CPU 환경에서 생성했습니다.

```powershell
git clone https://github.com/skgr07/aicoss-yolo.git
cd aicoss-yolo
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux에서는 가상환경 활성화 명령을 `source .venv/bin/activate`로 바꾸면 됩니다.

**정답 마스크 합성 실험 — 모델 다운로드 불필요**

```bash
python -m aicoss_yolo.demo --synthetic
```

**저장된 실제 검출의 후처리 재실행 — PyTorch·YOLO 불필요**

```bash
python -m aicoss_yolo.demo --real --detections artifacts/reproduction/yolo_detections.json --output artifacts/local-replay
```

입력 이미지 SHA-256이 저장된 검출과 일치하는지 확인합니다. 이 명령은 YOLO 추론을 새로 실행하지 않고 저장된 검출에 후처리만 다시 적용합니다.

**공개 모델로 YOLO 추론부터 새로 실행**

```bash
python -m pip install -r requirements-yolo.txt
python -m aicoss_yolo.demo --real --output artifacts/local-inference
```

최초 실행 시 공개 `yolo11n-obb.pt`가 `.cache/`에 다운로드됩니다. 자신의 이미지와 가중치를 사용하려면 `--image path/to/image.png --model path/to/best.pt`를 지정합니다. 0개 검출이면 검출이 없음을 알리고 종료하며 임의 박스를 만들지 않습니다.

**테스트·정적 결과 페이지**

```bash
python -m unittest discover -s tests -v
python scripts/build_gallery.py
```

`docs/demo.html`을 브라우저에서 열면 실제 결과로 생성된 페이지를 볼 수 있습니다. [테스트 기록](artifacts/reproduction/test_results.txt)과 [환경·시각](artifacts/reproduction/real_run.json)을 확인할 수 있습니다.

## 코드와 근거

```text
aicoss_yolo/      설정 가능한 후처리·평가·그림·실행 모듈
archive/          원본 함수 4개와 추출 출처
examples/         출처를 표시한 항공 이미지 타일 1장
tests/            원본 함수 일치 및 경계 조건 검사
artifacts/        전체 CSV·JSON·실행 그림
docs/             결과 페이지·설계와 구현 차이·레퍼런스
scripts/          원본 함수 추출·결과 페이지 생성
```

프로젝트-specific 구현은 `corners_to_12pts` → `refine_points_far_edge_with_band` → 다각형·박스 구성의 연결입니다. **Point-Axis·Oriented DETR·그 손실함수·YOLO·Canny·NMS는 기존 연구와 구현**입니다. 역사적 팀 작업과 이번 정리·재현의 범위는 [CONTRIBUTIONS.md](CONTRIBUTIONS.md)에 구분했습니다.

## 한계와 다음 검증

- 가장 바깥쪽 엣지가 배경·그림자·다른 객체일 수 있습니다.
- 중심이 객체 밖에 있거나 객체가 심하게 오목하면 방사형 표현이 맞지 않을 수 있습니다.
- 12점은 복잡한 윤곽을 표현하기에 부족할 수 있습니다.
- 누락된 객체를 새로 검출하거나 클래스·확신도를 개선하는 알고리즘은 아닙니다.
- 다음 단계는 동일 detector 출력에 후처리 유무만 바꾼 실제 데이터 평가와, 정답 마스크가 있는 표본의 boundary/IoU 평가입니다.

과거 보고서의 낮은 mAP는 검출 모델의 학습 결과이며 이 후처리의 전후 비교가 아닙니다. 관련 수치·문헌 오류·구현 차이는 [상세 provenance](docs/provenance.md)에 기록했습니다.

## 레퍼런스

- [Point-Axis / Oriented DETR](https://arxiv.org/abs/2407.08489): 점·방향 표현과 학습 손실의 기반.
- [PolarMask, CVPR 2020](https://arxiv.org/abs/1909.13226): 중심·방사 방향을 이용한 윤곽 표현 관련 연구.
- [EGNet, ICCV 2019](https://arxiv.org/abs/1908.08297): 객체와 경계 정보의 결합에 관한 관련 연구.
- [SABL, ECCV 2020](https://arxiv.org/abs/1912.04260): 경계 위치 정밀화 관련 연구.
- [Budget-aware Segmentation](https://arxiv.org/abs/1905.05880): 라벨 비용을 고려한 문제 설정의 배경.
- [DOTA](https://captain-whu.github.io/DOTA/): 데모 이미지의 원 데이터셋.
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/): 새 추론 데모에 사용한 공개 모델.

이 저장소는 원본 데이터셋·학습 가중치·타 팀 제출물을 묶어 배포하지 않습니다. 팀 코드와 외부 자산의 출처·범위는 [기여 문서](CONTRIBUTIONS.md)와 [provenance](docs/provenance.md)를 참고하세요.
