"""학습 run의 best.pt와 클래스 매핑을 한 묶음(pyfunc 모델)으로 Registry에 등록한다."""

import argparse
import tempfile
from typing import Any

import mlflow
from mlflow import MlflowClient

MODEL_NAME = "pill-detector"


class PillDetector(mlflow.pyfunc.PythonModel):
    """models:/pill-detector@champion으로 호출하여 바로 추론 가능하게 감싼 클래스"""

    def load_context(self, context):
        from ultralytics import YOLO

        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params: None):
        conf = (params or {}).get("conf", 0.6)
        paths = (
            list(model_input.iloc[:, 0])
            if hasattr(model_input, "iloc")
            else list(model_input)
        )
        out = []
        for r in self.model.predict(paths, conf=conf, verbose=False):
            for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                out.append(
                    {
                        "image": r.path,
                        "class_index": int(c),
                        "name": r.names[int(c)],
                        "conf": s,
                    }
                )
        return out


p = argparse.ArgumentParser()
p.add_argument("--run-id", required=True)
p.add_argument(
    "--conf", type=float, default=0.6, help="conf_sweep에서 고른 추천 확신도 기준값"
)
a = p.parse_args()

client = MlflowClient()
run = client.get_run(a.run_id)
tmp = tempfile.mkdtemp()
weights = mlflow.artifacts.download_artifacts(
    run_id=a.run_id, artifact_path="weights/best.pt", dst_path=tmp
)
mapping = mlflow.artifacts.download_artifacts(
    run_id=a.run_id, artifact_path="mapping", dst_path=tmp
)

with mlflow.start_run(run_id=a.run_id):
    # 학습했던 해당 run에 모델을 붙여서 출처가 이어지게
    info = mlflow.pyfunc.log_model(
        name=MODEL_NAME,
        python_model=PillDetector(),
        artifacts={
            "weights": weights,
            "classes": f"{mapping}/classes.txt",
            "class_mapping": f"{mapping}/class_mapping.json",
        },
        pip_requirements=["ultralytics", "mlflow"],
        registered_model_name=MODEL_NAME,
    )

v = str(info.registered_model_version)
m, t = run.data.metrics, run.data.tags
version_tags = {
    "mAP50-95": round(m["metrics/mAP50-95B"], 4),
    "data_version": t.get("data_version"),
    "num_classes": t.get("num_classes"),
    "recommended_conf": a.conf,
    "train_run": run.info.run_name,
}
for k, val in version_tags.items():
    client.set_model_version_tag(MODEL_NAME, v, k, str(val))
client.update_model_version(
    MODEL_NAME,
    v,
    description=f"{run.info.run_name} | mAP50-95 {version_tags['mAP50-95']} | {version_tags['data_version']} | {version_tags['num_classes']}종",
)
print(f"registered {MODEL_NAME} v{v}: {version_tags}")
