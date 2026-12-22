# -*- coding: utf-8 -*-
"""M1-4: 组装最终数据集。

- 合成配对（训练/验证）：参考池里的干净字形 × N 个退化变体 -> (trainA/valA, trainB/valB)
  按 pix2pix 习惯命名：A=退化输入，B=干净目标。
- 真实退化测试集：非参考池的实例按类别抽样（每类最多 --test-per-class 个），
  连同"同字最清晰参考"一起存到 real/test 与 real/ref。
- 汇总写入 data/dataset_manifest.json。
"""
import argparse
import json
import random
import zlib
from pathlib import Path

import cv2

from synth_degrade import degrade

DATA = Path(r"D:\qin_jiandu_restoration\data")
PROC = DATA / "processed"
CLEAN = DATA / "clean"
SYN = DATA / "synthetic"
REAL = DATA / "real"


def save(path: Path, img) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"写图失败: {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=8, help="每个干净字形生成的退化变体数")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="参考池划给验证集的比例")
    ap.add_argument("--test-per-class", type=int, default=5, help="真实测试集每类最多抽样数")
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    pool = []
    with (CLEAN / "pool_manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            pool.append(json.loads(line))
    ref_map = json.loads((CLEAN / "ref_map.json").read_text(encoding="utf-8"))
    proc_rows = {}
    with (PROC / "manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            proc_rows[r["library_id"]] = r
    print(f"参考池 {len(pool)} 张，每张造 {args.variants} 个退化变体")

    # ---- 合成配对：按"字符类别"划分 train/val（避免同字泄漏到验证集） ----
    pool_by_label: dict[str, list[dict]] = {}
    for r in pool:
        pool_by_label.setdefault(r["label"], []).append(r)
    labels = sorted(pool_by_label.keys())
    rng.shuffle(labels)
    n_val_cls = max(1, round(len(labels) * args.val_ratio))
    val_labels = set(labels[:n_val_cls])
    train_pool, val_pool = [], []
    for label, items in pool_by_label.items():
        (val_pool if label in val_labels else train_pool).extend(items)

    splits = {"train": train_pool, "val": val_pool}
    counters = {}
    pair_manifest = []
    for split, items in splits.items():
        a_dir, b_dir = SYN / f"{split}A", SYN / f"{split}B"
        count = 0
        for r in items:
            src = PROC / f"{r['library_id']}.png"
            clean = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if clean is None:
                continue
            for v in range(args.variants):
                # 稳定种子：crc32 与进程无关，保证跨运行可复现
                seed = zlib.crc32(f"{r['library_id']}_{v}_{args.seed}".encode("utf-8")) & 0xFFFFFFFF
                deg = degrade(clean, seed)
                name = f"{r['library_id']}_v{v:02d}"
                save(a_dir / f"{name}.png", deg)
                save(b_dir / f"{name}.png", clean)
                pair_manifest.append({"split": split, "name": name,
                                      "label": r["label"], "library_id": r["library_id"]})
                count += 1
        counters[f"syn_{split}"] = count
        print(f"  {split}: {count} 对")

    with (SYN / "pair_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in pair_manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 真实退化测试集：非参考池实例，每类抽样 ----
    pool_ids = {r["library_id"] for r in pool}
    rest_by_label: dict[str, list[dict]] = {}
    for lid, r in proc_rows.items():
        if lid not in pool_ids:
            rest_by_label.setdefault(r["label"], []).append(r)
    test_rows = []
    for label, items in rest_by_label.items():
        rng.shuffle(items)
        test_rows += items[: args.test_per_class]
    rng.shuffle(test_rows)

    test_manifest = []
    for r in test_rows:
        src = PROC / f"{r['library_id']}.png"
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        save(REAL / "test" / f"{r['library_id']}.png", img)
        ref_id = ref_map[r["label"]]["ids"][0]
        save(REAL / "ref" / f"{r['library_id']}.png",
             cv2.imread(str(PROC / f"{ref_id}.png"), cv2.IMREAD_GRAYSCALE))
        test_manifest.append({"library_id": r["library_id"], "label": r["label"],
                              "reference_id": ref_id, "quality": r["quality"]})
    with (REAL / "test_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in test_manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counters["real_test"] = len(test_manifest)
    print(f"  真实测试集: {len(test_manifest)} 张（含同字参考）")

    summary = {
        "variants": args.variants,
        "val_ratio": args.val_ratio,
        "test_per_class": args.test_per_class,
        "seed": args.seed,
        "counts": counters,
        "dirs": {
            "syn_trainA": str(SYN / "trainA"),
            "syn_trainB": str(SYN / "trainB"),
            "syn_valA": str(SYN / "valA"),
            "syn_valB": str(SYN / "valB"),
            "real_test": str(REAL / "test"),
            "real_ref": str(REAL / "ref"),
        },
    }
    (DATA / "dataset_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("汇总:", json.dumps(summary["counts"], ensure_ascii=False))
    print(f"完成 -> {DATA / 'dataset_manifest.json'}")


if __name__ == "__main__":
    main()
