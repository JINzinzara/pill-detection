"""새 버전이 배포 규칙을 통과할 때만 champion으로 올린다.
규칙:
(1) mAP50-95가 기준값 이상
(2) 현재 championq보다 높음
(3) 같은 데이터 버전으로 평가(다르면 점수 비교 불가)"""

import argparse
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

NAME, ALIAS = "pill-detector", "champion"
p = argparse.ArgumentParser()
p.add_argument("--version", required=True)
p.add_argument("--min-map", type=float, default=0.9)
a = p.parse_args()

c = MlflowClient()
new = c.get_model_version(NAME, a.version)
new_map = float(new.tags["mAP50-95"])
try:
    cur = c.get_model_version_by_alias(NAME, ALIAS)
except MlflowException:
    cur = None  # champion이 없음

reasons = []
if new_map < a.min_map:
    reasons.append(f"mAP50-95 {new_map} < 기준값 {a.min_map}")
if cur is not None:
    if cur.version == new.version:
        reasons.append("이미 champion 존재")
    elif cur.tags.get("data_version") != new.tags.get("data_version"):
        reasons.append(
            f"데이터 버전이 달라 비교 불가 ({cur.tags.get('data_version')} vs {new.tags.get('data_version')})"
        )
    elif new_map <= float(cur.tags["mAP50-95"]):
        reasons.append(
            f"현재 champion v{cur.version} ({cur.tags['mAP50-95']})보다 높지 않음"
        )

if reasons:
    c.set_model_version_tag(
        NAME, a.version, "promotion", "rejected: " + "; ".join(reasons)
    )
    print(f"[거부] v{a.version}: " + "; ".join(reasons))
    sys.exit(1)

c.set_registered_model_alias(NAME, ALIAS, a.version)
c.set_model_version_tag(
    NAME, a.version, "promotion", f"promoted (prev v{cur.version if cur else '-'})"
)
print(f"[승격] champion -> v{a.version} (mAP50-95 {new_map})")
