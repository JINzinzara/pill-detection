"""MLflow run을 직접 열고 YOLO 학습 + 데이터 버전 태그 + 클래스 매칭을 한 run에 기록한다."""

import argparse
import os
from pathlib import Path

import mlflow
import yaml
from ultralytics import YOLO

AI_DIR = Path(__file__).resolve().parents[2]

p = argparse.ArgumentParser()
p.add_argument("--model", default="yolo26n.pt")
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--data", default=str(AI_DIR / "data/processed/shared/dataset.yaml"))
p.add_argument("--data-version", default="kaggle232-processed")
p.add_argument("--name", required=True)
a = p.parse_args()

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
mlflow.set_experiment("pill-detection")

data_yaml = Path(a.data)
names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]

with mlflow.start_run(run_name=a.name) as run:
    mlflow.set_tags({"data_version": a.data_version, "num_classes": len(names)})
    YOLO(a.model).train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=8,
        device="mps",
        project=str(AI_DIR / "runs"),
        name=a.name,
        exist_ok=True,
    )
    # 모델과 같은 run에 '이 모델이 아는 클래스 목록'을 함께 남김 -> 3단계 실험에서 앱 매핑과 대조
    for f in ["class_mapping.json", "classes.txt", "dataset.yaml"]:
        mlflow.log_artifact(str(data_yaml.parent / f), artifact_path="mapping")
    print("run_id:", run.info.run_id)
