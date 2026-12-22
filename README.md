# LR-Restormer and Missing-Skeleton Supervision for Qin–Han Bamboo-Slip Glyph Restoration

This repository provides the source-isolated dataset split manifests, aggregated evaluation records, synthetic degradation scripts, and training/evaluation code accompanying the manuscript:

> **Missing-skeleton supervision and local-residual Restormer for faithful glyph restoration of Qin–Han bamboo slips**  
> Peirui Huang, Lei Ding*, and Yuanqiong Chen  
> *School of Computer Science and Engineering, Jishou University, Jishou 416000, Hunan, China*

## Raw Imagery Source (DeepJiandu Dataset)

Raw Qin–Han bamboo-slip images and character annotations are **not** redistributed in this repository. They are publicly available from the open-access **DeepJiandu** dataset (Creative Commons Attribution 4.0 International, CC BY 4.0):

- **Data descriptor paper:** Liu, Y. et al. *DeepJiandu dataset for character detection and recognition on Jiandu manuscript.* *Scientific Data* **12**, 398 (2025). https://doi.org/10.1038/s41597-025-04716-3
- **Repository download (ScienceDB):** https://www.scidb.cn/en/detail?dataSetId=7f627b99d06e4430a5e5d21b20614b46

## Repository Contents

```text
LR-Restormer-Jiandu/
├── manifests/                  # Source-isolated train/val/test split manifests & degradation configs
│   ├── train.jsonl             # 19,768 synthetic pairs (1,399 source slips)
│   ├── val.jsonl               # 2,464 synthetic pairs (177 source slips)
│   ├── test.jsonl              # 2,296 synthetic pairs (164 unseen source slips)
│   ├── test_source_audit.csv   # Per-sample slip-isolation verification record
│   ├── test_source_audit.json  # Summary slip-isolation verification metadata
│   └── degradation_parameters.json
├── evaluation_records/         # Archived per-seed, aggregate, and revision control summaries
│   ├── per_seed.csv
│   ├── summary.csv
│   ├── original_loss_by_seed.csv
│   ├── original_structure_primary_metrics.csv
│   ├── original_validation_curves.csv
│   ├── weight_validation_3seed_aggregate.csv
│   ├── human_review_ratings.csv
│   ├── loss_supervision_controls/
│   └── revision_controls/      # JSON summaries for block scaling, early divergence, 13-threshold sweep,
│                               # feature probing, Sobel alignment, Swin-Tiny downstream, and profiling
└── code/                       # Architecture definitions, degradation, restoration & downstream scripts
    ├── archs/                  # LR-Restormer, Restormer, projection-only control, and baseline networks
    ├── data_audit/             # Dataset construction and deterministic synthetic degradation scripts
    ├── downstream/             # ConvNeXt-Tiny / ResNet-50 / Swin-Tiny evaluator training and scoring
    ├── evaluate_*.py           # Restoration, threshold-sensitivity, and external-slip evaluation scripts
    ├── apply_frozen_equal_error_test.py
    └── compare_*.py
```

## License

Code, split manifests, and evaluation records in this repository are released under the **MIT License** (see [LICENSE](LICENSE)). Any reuse of raw bamboo-slip imagery must cite and comply with the CC BY 4.0 license of the DeepJiandu dataset.
