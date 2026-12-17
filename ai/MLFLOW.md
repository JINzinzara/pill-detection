# MLflow 실험 기록 · 모델 등록 · 배포 관문 (개인 add-on)

> 팀 프로젝트(알약 탐지) 종료 후 개인적으로 추가한 MLOps 실습입니다.
> 실습용 소규모 데이터(Kaggle 이미지 232장, 56종)로 진행했으며, 앱에 탑재된 최종 모델(YOLO26l, 58종)과는 다른 모델입니다.

## 배경

| 기존 문제 | 추가한 것 |
| --- | --- |
| 실험 결과가 CSV·폴더·노션에 흩어져 어떤 설정이 개선을 만들었는지 다시 확인하기 어려움 | **MLflow Tracking**: 학습 run마다 설정·에폭별 지표·가중치·데이터 버전·클래스 매핑을 함께 기록 |
| 앱에 들어간 모델이 레포·Drive 어디에도 남지 않음 (`*.pt` ignore) | **Model Registry**: `best.pt` + 클래스 매핑을 한 버전으로 묶어 보관, `champion` 이름으로 배포 대상 표시 |
| `model_converter.py`가 '가장 최근에 학습한 best.pt'를 변환 | **배포 관문**: 규칙을 통과한 버전만 `champion`, 변환은 항상 `@champion`에서 시작 |
| 모델 클래스 번호와 앱 `class_mapping.csv`가 어긋나면 다른 약 정보를 보여 줄 위험 | **이름 대조 검사**: 모델 i번 클래스 이름 = 매핑 i번 이름이 아니면 변환 중단 |

## 흐름

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../.images/pill_architecture_dark.svg">
  <img alt="알약 탐지 아키텍처: 팀 프로젝트(실선)와 개인 MLOps add-on(보라 점선)" src="../.images/pill_architecture_light.svg" width="900">
</picture>

실선은 팀 프로젝트, 보라색 점선은 개인적으로 add on한 부분입니다.

```
train_mlflow.py ─▶ register_model.py ─▶ promote.py ─▶ export_coreml.py
 (실험 기록)        (묶음 등록)          (규칙 통과 시      (이름 대조 후
                                         champion 이동)     CoreML + 앱 매핑)
```

## 실행 방법 (`ai` 폴더 기준)

```bash
# 0) MLflow 서버 (터미널 하나에 켜 둠, macOS는 5000번을 AirPlay가 사용)
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5001
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001

# 1) 학습 + 기록 (데이터 버전 태그, mapping/ 산출물 포함)
python src/yolo/train_mlflow.py --name yolo26s-img640 --model yolo26s.pt --imgsz 640

# 1-1) 확신도 기준값별 잘못 표시(FP)·놓침(FN) 비교를 같은 run에 기록
python src/yolo/conf_sweep.py --run-id <RUN_ID> --weights runs/yolo26s-img640/weights/best.pt

# 2) Registry 등록 (best.pt + classes.txt + class_mapping.json 을 pyfunc 모델 하나로)
python src/yolo/register_model.py --run-id <RUN_ID>

# 3) 배포 규칙: mAP50-95 ≥ 0.9, 현재 champion보다 높음, 같은 데이터 버전일 때만 승격
python src/yolo/promote.py --version <N>
python src/yolo/alias.py            # 현재 champion 확인 / alias.py <N> 으로 수동 지정·롤백

# 4) champion → 이름 대조 → CoreML 변환 + 앱 형식 class_mapping.csv
python src/yolo/export_coreml.py                       # → exports/pill-detector-v<N>/
python src/yolo/export_coreml.py --app-mapping ../app/iOS/Pillaw/App/Resources/class_mapping.csv
```

## 결과

### 실험 비교 (10에폭, val 28장 · 정답 박스 93개)

| run | mAP50-95 | 정밀도 | 재현율 |
| --- | --- | --- | --- |
| yolo26s-img640 | **0.958** | 0.85 | 0.95 |
| yolo26n-img640 | 0.657 | 0.55 | 0.55 |
| yolo26n-img960 | 0.587 | 0.87 | 0.41 |

같은 10에폭에서는 입력 크기보다 모델 용량 차이가 컸다. (960은 10에폭으로는 덜 학습된 것으로 보이며, 검증셋이 작아 참고용)

![MLflow mAP50-95 비교](../.images/mlflow_compare.png)

### 앱 표시 기준값 재검증 (yolo26s-img640)

| conf | 잘못 표시(FP) | 놓침(FN) | 정밀도 | 재현율 |
| --- | --- | --- | --- | --- |
| 0.25 | 8 | 4 | 0.918 | 0.957 |
| 0.5 | 3 | 6 | 0.967 | 0.935 |
| **0.6** | **1** | **7** | 0.989 | 0.925 |
| 0.75 (앱 현재값) | 1 | 11 | 0.988 | 0.882 |
| 0.9 | 0 | 19 | 1.0 | 0.796 |

다른 약 정보를 보여 주는 것(FP)이 놓치는 것(FN)보다 위험하므로 'FP 최소 → 그 안에서 FN 최소'로 고르면 이 모델에서는 0.6. 확신도 분포는 모델마다 달라지므로 기준값을 버전마다 다시 계산해 Registry 태그 `recommended_conf`로 기록한다.

### 배포 관문 시연

```
champion = v1 (0.657) 상태에서
promote.py --version 3  → [거부] mAP50-95 0.5872 < 기준값 0.9; 현재 champion v1 (0.6571)보다 높지 않음
promote.py --version 2  → [승격] champion → v2 (0.9577)

export_coreml.py --app-mapping <앱의 118종 매핑>
  → [관문 실패] 57건 불일치 (클래스 수 56 vs 118, 0번 '보령부스파정 5mg' vs '마그밀정') → 변환 중단
export_coreml.py
  → [관문 통과] 56개 이름 순서까지 일치 → yolo.mlpackage + class_mapping.csv(56종)
```

## 참고

- 데이터 준비: Google Drive `data.zip` → `src/util/prepare_raw_from_drive.py`(이미지가 있는 수정본 어노테이션만 `data/raw`로) → `src/util/shared_dataset_composer.py`(v1)
- coremltools 9.0은 numpy 2.5에서 변환에 실패한다(`only 0-dimensional arrays…`). numpy 2.3.5 사용.
- 실험은 지우지 말고 run만 지운다. MLflow는 삭제된 실험 이름을 계속 예약해 같은 이름으로 다시 기록할 수 없다.
