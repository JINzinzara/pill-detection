"""validation set에서 확신도(confidence) 기준값별 정밀도(precision)·재현율(recall)을 계산해,
MLflow run에 표로 남긴다. 앱처럼 '기준값 이상만 표시'했을 때 잘못 표시(FP)와 놓침(FN)을 측정한다.
(같은 클래스 + IoU 0.5 이상 = 정답)"""

import argparse
import csv
from pathlib import Path

import mlflow
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.engine.results import Results

AI_DIR = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--run-id", required=True)
p.add_argument("--weights", required=True)
p.add_argument("--data", default=str(AI_DIR / "data/processed/shared/dataset.yaml"))
p.add_argument("--confs", default="0.25,0.5,0.6,0.75,0.9")
a = p.parse_args()

cfg = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
img_dir = Path(cfg["path"]) / cfg["val"]
lbl_dir = Path(cfg["path"]) / "labels" / img_dir.name
confs = [float(c) for c in a.confs.split(",")]


def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


# 1. 가장 낮은 기준값으로 한 번만 예측해 두고, 기준값별로 걸러서 측정
preds, gts = [], []
model = YOLO(a.weights)
for r in model.predict(
    source=str(img_dir), conf=min(confs), device="mps", stream=True, verbose=False
):
    r: Results
    h, w = r.orig_shape
    lbl = lbl_dir / f"{Path(r.path).stem}.txt"
    g = (
        np.loadtxt(lbl, ndmin=2)
        if lbl.exists() and lbl.stat().st_size
        else np.zeros((0, 5))
    )
    gts.append(
        np.c_[
            g[:, 0],
            (g[:, 1] - g[:, 3] / 2) * w,
            (g[:, 2] - g[:, 4] / 2) * h,
            (g[:, 1] + g[:, 3] / 2) * w,
            (g[:, 2] + g[:, 4] / 2) * h,
        ]
    )
    b = r.boxes
    preds.append(np.c_[b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()])

# 2. 기준값별 TP / FP / FN
rows = []
for t in confs:
    tp = fp = fn = 0
    for pr, g in zip(preds, gts):
        pr = pr[pr[:, 1] >= t]
        pr = pr[np.argsort(-pr[:, 1])]
        used = np.zeros(len(g), bool)
        for c, s, *box in pr:
            cand = (g[:, 0] == c) & ~used
            if cand.any():
                ious = iou(np.array(box), g[cand, 1:])
                j = ious.argmax()
                if ious[j] >= 0.5:
                    used[np.flatnonzero(cand)[j]] = True
                    tp += 1
                    continue
            fp += 1
        fn += int((~used).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    rows.append(
        {
            "conf": t,
            "TP": tp,
            "FP_잘못표시": fp,
            "FN_놓침": fn,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
        }
    )
    print(rows[-1])

# 3. 표를 학습했던 해당 run을 붙인다
out = AI_DIR / "runs" / "conf_sweep.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)
with mlflow.start_run(run_id=a.run_id):
    mlflow.log_artifact(str(out), artifact_path="conf_sweep")
    for r in rows:
        step = int(r["conf"] * 100)
        mlflow.log_metric("sweep/precision", r["precision"], step=step)
        mlflow.log_metric("sweep/recall", r["recall"], step=step)
        mlflow.log_metric("sweep/FP", r["FP_잘못표시"], step=step)
        mlflow.log_metric("sweep/FN", r["FN_놓침"], step=step)
