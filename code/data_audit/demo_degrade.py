# -*- coding: utf-8 -*-
"""出退化效果网格图，人工检查合成退化是否逼真。

输出：
- data/demo/degrade_grid.png   8 张：1 张干净 + 7 张不同种子的退化
- data/demo/real_vs_ref.png    真实残缺实例 vs 同字参考字形（各 8 张）
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from synth_degrade import degrade

DATA = Path(r"D:\qin_jiandu_restoration\data")
PROC = DATA / "processed"
CLEAN = DATA / "clean"
REAL = DATA / "real"
DEMO = DATA / "demo"
N = 8


def tile(images: list[np.ndarray], cols: int, label_text: list[str] | None = None) -> np.ndarray:
    rows = (len(images) + cols - 1) // cols
    cell = images[0].shape[0] + 24
    board = np.full((rows * cell, cols * cell), 255, np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        board[r * cell + 24:r * cell + 24 + img.shape[0], c * cell:c * cell + img.shape[1]] = img
        if label_text:
            cv2.putText(board, label_text[i], (c * cell, r * cell + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
    return board


def main() -> None:
    DEMO.mkdir(parents=True, exist_ok=True)

    pool = []
    with (CLEAN / "pool_manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            pool.append(json.loads(line))
    if not pool:
        raise SystemExit("参考池为空：先跑 build_patches.py 和 select_reference.py")

    # 选 2 个清晰字形演示退化
    samples = [pool[0], pool[len(pool) // 2]]
    images, labels = [], []
    for s in samples:
        clean = cv2.imread(str(PROC / f"{s['library_id']}.png"), cv2.IMREAD_GRAYSCALE)
        images.append(clean)
        labels.append(f"{s['label']} clean")
        for v in range(1, N):
            deg = degrade(clean, seed=1000 + v)
            images.append(deg)
            labels.append(f"{s['label']} v{v}")
    grid = tile(images, N, labels)
    cv2.imwrite(str(DEMO / "degrade_grid.png"), grid)

    # 真实残缺 vs 同字参考
    rows = []
    with (REAL / "test_manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rows = rows[: N]
    images, labels = [], []
    for r in rows:
        images.append(cv2.imread(str(REAL / "test" / f"{r['library_id']}.png"), cv2.IMREAD_GRAYSCALE))
        labels.append(f"{r['label']} real")
        images.append(cv2.imread(str(REAL / "ref" / f"{r['library_id']}.png"), cv2.IMREAD_GRAYSCALE))
        labels.append(f"{r['label']} ref")
    grid2 = tile(images, 2, labels)
    cv2.imwrite(str(DEMO / "real_vs_ref.png"), grid2)

    print(f"已生成 {DEMO / 'degrade_grid.png'}")
    print(f"已生成 {DEMO / 'real_vs_ref.png'}")


if __name__ == "__main__":
    main()
