"""Google Drive data.zip(final/)을 data/raw 구조로 정리합니다. 이미지가 있는 수정본 어노테이션만 옮깁니다."""

import shutil
from pathlib import Path

SRC = Path("../../data/final")
RAW = Path("../../data/raw")

img_dir = RAW / "train_images"
img_dir.mkdir(parents=True, exist_ok=True)
stems = set()
for p in (SRC / "train_images").glob("*.png"):
    shutil.copy2(p, img_dir / p.name)
    stems.add(p.stem)

n = 0
ann_src = SRC / "train_annotations_processed"
for j in ann_src.rglob("*.json"):
    if j.stem in stems:
        dst = RAW / "train_annotations" / j.relative_to(ann_src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(j, dst)
        n += 1

print(f"images={len(stems)}, annotations={n}")
