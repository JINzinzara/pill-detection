"""champion 이름을 지정하고 확인한다.
롤백 = 이름을 이전 버전으로 옮긴다."""

import sys

from mlflow import MlflowClient

NAME = "pill-detector"
c = MlflowClient()
if len(sys.argv) > 1:
    # 버전 번호를 제공하면 champion을 해당 버전으로 옮긴다
    c.set_registered_model_alias(NAME, "champion", sys.argv[1])
mv = c.get_model_version_by_alias(NAME, "champion")
print(
    f"champion -> v{mv.version} ({mv.tags.get('train_run')}, mAP50-95 {mv.tags.get('mAP50-95')})"
)
