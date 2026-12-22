# LR-Restormer and Missing-Skeleton Supervision for Qin–Han Bamboo-Slip Glyph Restoration

This repository provides the complete source-isolated dataset split manifests, aggregated evaluation records, synthetic degradation scripts, core training/loss/factory/metric code, Revision 1 control experiments, and MATLAB plotting scripts accompanying the manuscript:

> **Missing-skeleton supervision and local-residual Restormer for faithful glyph restoration of Qin–Han bamboo slips**  
> Peirui Huang, Lei Ding*, and Yuanqiong Chen  
> *School of Computer Science and Engineering, Jishou University, Jishou 416000, Hunan, China*

## Raw Imagery Source (DeepJiandu Dataset)

Raw Qin–Han bamboo-slip images and character annotations are **not** redistributed in this repository (except two $128\times 128$ demonstration crops bundled inside `code/revision_experiments/supp_data.mat` strictly to reproduce Supplementary Fig. 2, attributed under CC BY 4.0 below). The full dataset is publicly available from the open-access **DeepJiandu** dataset released under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license:

- **Dataset DOI (ScienceDB, CC BY 4.0):** https://doi.org/10.57760/sciencedb.08560 (Repository landing page: https://www.scidb.cn/en/detail?dataSetId=7f627b99d06e4430a5e5d21b20614b46)
- **License text (CC BY 4.0):** https://creativecommons.org/licenses/by/4.0/
- **Data descriptor paper:** Liu, Y. et al. *DeepJiandu dataset for character detection and recognition on Jiandu manuscript.* *Scientific Data* **12**, 398 (2025). https://doi.org/10.1038/s41597-025-04716-3

*(Note: While the Scientific Data article text carries its own journal license, the underlying DeepJiandu raw image dataset deposited in ScienceDB under DOI `10.57760/sciencedb.08560` is licensed under **CC BY 4.0**, permitting reuse, adaptation, and redistribution with attribution.)*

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
└── code/                       # Complete training, loss, metric, degradation, evaluation & figure scripts
    ├── train.py                # Core restoration training loop (atomic checkpoints, validation, seed control)
    ├── factory.py              # Model builder, optimizer, LR schedule, SHA-256 hashing & image loader
    ├── losses.py               # L1, missing-skeleton, full-skeleton, and structure-aware composite losses
    ├── metrics.py              # Fracture-centric coverage C, masks, harmonic mean, and validation matching
    ├── archs/                  # LR-Restormer, Restormer, projection-only control, and baseline networks
    ├── configs/                # Frozen model architecture & protocol JSON configs (required by factory.py)
    ├── basicsr/                # Minimal BasicSR utilities required by NAFNet baseline
    ├── official_configs/       # Reference official baseline configuration files
    ├── licenses/               # Third-party upstream baseline licenses (MIRNetv2, MambaIR, NAFNet, etc.)
    ├── data_audit/             # Dataset construction, deterministic synthetic degradation & source audit
    │   ├── build_dataset.py
    │   ├── synth_degrade.py
    │   ├── demo_degrade.py
    │   ├── run_test_source_audit.py
    │   └── protocol.json
    ├── downstream/             # ConvNeXt-Tiny / ResNet-50 / Swin-Tiny evaluator training and scoring
    ├── revision_experiments/   # Revision 1 GPU control runners & MATLAB vector plotting script
    │   ├── srv_stage_b_runner.py
    │   ├── srv_exp_r1_2_early_divergence.py
    │   ├── srv_exp_r1_3_thresholds.py
    │   ├── srv_exp_r1_6_features.py
    │   ├── srv_exp_r1_7_swin_downstream.py
    │   ├── srv_exp_r2_6_profile.py
    │   ├── redraw_all_matlab_figs.m  # Uses relative path to bundled supp_data.mat
    │   └── supp_data.mat             # Aggregated plotting arrays (+ 2 DeepJiandu CC BY 4.0 crops for Supp. Fig. 2)
    ├── evaluate_*.py           # Restoration, threshold-sensitivity, and external-slip evaluation scripts
    ├── run_*.py                # Batch experiment runners (external baselines, K3 closure, NAFNet transfer)
    ├── measure_frozen_efficiency.py
    ├── validate_checkpoint.py
    ├── verify_*.py             # Architectural & ablation verification checks
    ├── audit_data.py
    ├── apply_frozen_equal_error_test.py
    └── compare_*.py
```

## License

Code authored for this study, split manifests, and evaluation records are released under the **MIT License** (see [LICENSE](LICENSE)). Third-party baseline network implementations retain their original upstream licenses listed under `code/licenses/`. Any reuse of raw bamboo-slip imagery must cite and comply with the CC BY 4.0 license of the DeepJiandu dataset (`https://doi.org/10.57760/sciencedb.08560`).
