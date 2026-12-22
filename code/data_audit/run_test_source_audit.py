import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description='Recheck the source split, optionally followed by all 4,592 pixel comparisons.')
parser.add_argument('--arrays-dir', type=Path, help='Directory with test_input_path.npz and test_target_path.npz')
pixels = parser.add_mutually_exclusive_group()
pixels.add_argument('--dataset-root', type=Path, help='Project root containing the relative input_path and target_path from test.jsonl')
pixels.add_argument('--paired-assets', type=Path, help='Directory with 0000_input.png, 0000_target.png, etc.')
parser.add_argument('--out', type=Path, default=ROOT/'recomputed')
args = parser.parse_args()
if bool(args.arrays_dir) != bool(args.dataset_root or args.paired_assets):
    parser.error('supply both --arrays-dir and one original image location for the full pixel check')
args.out.mkdir(parents=True, exist_ok=True)


def rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def source_key(value):
    return value.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


splits = {name: rows(f"{name}.jsonl") for name in ("train", "val", "test")}
expected = {
    "train": (19768, 2471, 1470, 1399),
    "val": (2464, 308, 289, 177),
    "test": (2296, 287, 270, 164),
}
source_sets = {}
summary = {}
for name, items in splits.items():
    pair_count, target_count, label_count, source_count = expected[name]
    assert len(items) == pair_count
    assert len({row["library_id"] for row in items}) == target_count
    assert len({row["label"] for row in items}) == label_count
    assert len({row["name"] for row in items}) == pair_count
    assert [row["name"] for row in items] == sorted(row["name"] for row in items)
    source_sets[name] = {source_key(row["source_image"]) for row in items}
    assert len(source_sets[name]) == source_count
    assert all(row["split"] == name for row in items)
    summary[name] = {
        "pairs": pair_count,
        "target_instances": target_count,
        "labels": label_count,
        "source_images": source_count,
    }

for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
    assert source_sets[left].isdisjoint(source_sets[right]), (left, right)

protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["split_seed"] == 20261022
assert protocol["source_unit"] == "source_image (original annotated image)"
protocol_membership = {}
for name in ("train", "val", "test"):
    for value in protocol["sources"][name]:
        key = source_key(value)
        assert key not in protocol_membership
        protocol_membership[key] = name
for name, items in splits.items():
    assert source_sets[name] <= set(protocol["sources"] and protocol_membership)
    for row in items:
        key = source_key(row["source_image"])
        assert protocol_membership[key] == name, (name, key, protocol_membership.get(key))
for name in splits:
    assert sha256(ROOT / f'{name}.jsonl') == protocol['manifest_sha256'][f'{name}.jsonl']

if args.arrays_dir is None:
    result = dict(counts=summary, pairwise_source_disjoint=True, split_seed=protocol['split_seed'],
                  manifest_hashes_verified=list(splits), pixels_checked_this_run=0)
    (args.out/'manifest_audit.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))
    raise SystemExit(0)

inputs = np.load(args.arrays_dir / "test_input_path.npz", allow_pickle=False)["images"]
targets = np.load(args.arrays_dir / "test_target_path.npz", allow_pickle=False)["images"]
assert inputs.shape == targets.shape == (2296, 128, 128)
assert inputs.dtype == targets.dtype == np.uint8
server_summary = json.loads((ROOT.parent / 'experiment_tables/source_grouped_20261129/raw_per_image/restormer_s20261022/summary.json').read_text())
assert sha256(args.arrays_dir / "test_input_path.npz") == server_summary["test_input_sha256"]
assert sha256(args.arrays_dir / "test_target_path.npz") == server_summary["test_target_sha256"]

csv_rows = []
for index, row in enumerate(splits["test"]):
    def original_image(role):
        path = args.dataset_root / row[role+'_path'] if args.dataset_root else args.paired_assets / f'{index:04d}_{role}.png'
        with Image.open(path) as image:
            return np.array(image)
    input_image = original_image('input')
    target_image = original_image('target')
    assert np.array_equal(input_image, inputs[index]), f"input mismatch: {index}"
    assert np.array_equal(target_image, targets[index]), f"target mismatch: {index}"
    csv_rows.append({
        "index": index,
        "name": row["name"],
        "library_id": row["library_id"],
        "label": row["label"],
        "source_key": source_key(row["source_image"]),
        "source_image": row["source_image"],
        "input_pixel_match": True,
        "target_pixel_match": True,
    })

with (args.out / "test_source_audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)

result = {
    "passed": True,
    "split_seed": protocol["split_seed"],
    "source_unit": protocol["source_unit"],
    "counts": summary,
    "pairwise_source_disjoint": {
        "train_val": True,
        "train_test": True,
        "val_test": True,
    },
    "test_manifest_sha256": sha256(ROOT / "test.jsonl"),
    "test_input_sha256": server_summary["test_input_sha256"],
    "test_target_sha256": server_summary["test_target_sha256"],
    "server_array_hashes_match": True,
    "manifest_order_sorted_and_unique": True,
    "pixel_verified_pairs": len(csv_rows),
    "pixel_verified_images": len(csv_rows) * 2,
    "all_input_and_target_pixels_match_manifest_order": True,
    "note": "input_path/target_path中的trainA/trainB为原始DeepJiandu目录名；revision3的split与protocol按source_image重新划分。",
}
(args.out / "test_source_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

md = f"""# 独立测试集来源与顺序审计

## 结论

审计通过。训练、验证和测试集按原始简牍图像 `source_image` 划分，三个集合的来源两两互斥。测试清单中的 2,296 条记录与冻结测试数组逐图对应，4,592 张输入／目标图像均完成逐像素一致性检查。

## 划分协议

- 划分随机种子：{protocol['split_seed']}。
- 来源单位：原始标注简牍图像 `source_image`。
- 同一原简裁剪出的全部字例及其退化版本只进入一个集合。
- 字符类别可以跨集合出现；本任务评价的是未见原简来源上的恢复，不是未见字符类别识别。
- 清单中的 `trainA`／`trainB` 是原始 DeepJiandu 文件目录名，不代表 revision3 的训练划分；最终集合由协议中的 `split` 和 `source_image` 决定。

| 集合 | 合成配对数 | 目标实例数 | 标签数 | 来源原简数 |
|---|---:|---:|---:|---:|
| 训练 | 19,768 | 2,471 | 1,470 | 1,399 |
| 验证 | 2,464 | 308 | 289 | 177 |
| 测试 | 2,296 | 287 | 270 | 164 |

## 逐图核验

1. `train.jsonl`、`val.jsonl`、`test.jsonl` 的名称均唯一并按名称排序。
2. 三个集合的来源集合两两交集为空。
3. 每条清单记录的来源归属均与 `protocol.json` 中的冻结划分一致；协议还包含未进入合成配对池的原简来源，因此协议来源总数大于表中的实际配对来源数。
4. 本地测试输入、目标数组的 SHA-256 与服务器测试 `summary.json` 记录一致。
5. 按 `test.jsonl` 原始顺序逐条读取配对图像，与两个冻结数组的对应切片执行 `numpy.array_equal`；2,296 张输入和2,296 张目标全部一致。

## 文件

- `test_source_audit.json`：机器可读审计结论与哈希。
- `test_source_audit.csv`：全部2,296条测试记录的索引、名称、字例、标签、原简来源和像素核验结果。
- `paired_assets/`：用于复核的测试配对图像副本。

本审计证明来源隔离、清单顺序和数组一致性，不替代对原始数据授权或合成退化真实性的评价。
"""
(args.out / "测试集来源审计.md").write_text(md, encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
