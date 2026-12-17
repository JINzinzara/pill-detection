"""champion 모델을 Registry에서 내려받아 CoreML로 변환하고,
앱용 class_mapping.csv를 같이 내보낸다.
변환 전 관문: 모델의 i번 클래스 이름과 매핑의 i번 이름이 하나라도 다르면 멈춘다."""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from ultralytics import YOLO

from model_converter import convert_to_coreml

AI_DIR = Path(__file__).resolve().parents[2]
NAME = "pill-detector"

p = argparse.ArgumentParser()
p.add_argument(
    "--app-mapping", help="앱에 들어 있는 class_mapping.csv와 대조하려면 경로 지정"
)
p.add_argument(
    "--item-seq-source",
    default=str(AI_DIR / "data/final/pill_detail/class_mapping.csv"),
)
p.add_argument("--imgsz", type=int, default=640)
a = p.parse_args()

client = MlflowClient()
mv = client.get_model_version_by_alias(NAME, "champion")
out_dir = AI_DIR / "exports" / f"{NAME}-v{mv.version}"
local = Path(
    mlflow.artifacts.download_artifacts(
        f"models:/{NAME}@champion", dst_path=str(out_dir / "registry")
    )
)
arts = local / "artifacts"  # best.pt, classes.txt, class_mapping.json

model_names = {i: n.strip() for i, n in YOLO(arts / "best.pt").names.items()}


def check(expected: list[str], label: str) -> None:
    expected = [e.strip() for e in expected]
    problems = []
    if len(expected) != len(model_names):
        problems.append(
            f"클래스 수: 모델 {len(model_names)} vs {label} {len(expected)}"
        )
    for i in range(min(len(expected), len(model_names))):
        if model_names[i] != expected[i]:
            problems.append(
                f"{i}번: 모델 '{model_names[i]}' vs {label} '{expected[i]}'"
            )
    if problems:
        print(f"[관문 실패] {label}와 {len(problems)}건 불일치 -> 변환 중단")
        for x in problems[:5]:
            print(" -", x)
        sys.exit(1)
    print(f"[관문 통과] {label}: {len(expected)}개 이름이 순서까지 일치")


# 관문 1: Registry에 같이 묶인 매핑과 모델이 맞는지
check(
    (arts / "classes.txt").read_text(encoding="utf-8").splitlines(),
    "Registry classes.txt",
)

# 관문 2(선택): 앱에 이미 들어 있는 매핑과 맞는지
if a.app_mapping:
    with open(a.app_mapping, encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["class_index"]))
        check([r["dl_name"] for r in rows], "앱 class_mapping.csv")

# 변환
mlpackage = Path(convert_to_coreml(arts / "best.pt", a.imgsz))
final_pkg = out_dir / "yolo.mlpackage"  # 앱이 찾는 이름
if final_pkg.exists():
    shutil.rmtree(final_pkg)
shutil.move(str(mlpackage), final_pkg)

# 이 모델 전용 앱 매핑 csv 생성 (item_seq는 category_id로 찾아 붙임)
idx_to_cat = {
    v: k for k, v in json.loads((arts / "class_mapping.json").read_text()).items()
}
with open(a.item_seq_source, encoding="utf-8-sig") as f:
    seq = {r["category_id"]: r["item_seq"] for r in csv.DictReader(f)}
with open(out_dir / "class_mapping.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["class_index", "dl_name", "category_id", "item_seq"])
    for i in range(len(model_names)):
        cid = idx_to_cat[i]
        w.writerow([i, model_names[i], cid, seq.get(cid, "")])

client.set_model_version_tag(NAME, mv.version, "coreml_exported", str(final_pkg))
print(f"[완료] v{mv.version} -> {final_pkg} + class_mapping.csv({len(model_names)}종)")
