# Existing data paths

所有路径相对于原 `F:\deepblock_RL` 或新 `F:\BLOCK_HGVAE_RLOO` 根目录。表中仅核对文件名与历史源码引用；没有读取用户本地实际权重字节。

| 原工程来源 | 当前工程目标 | 推理用途 |
|---|---|---|
| data/x_vocab.json | data/block/x_vocab.json | 10701 token ID 映射 |
| data/fragment_embeddings.pt | data/block/fragment_embeddings.pt | VAE/HG/RLOO 共享初始嵌入 |
| result/unconditional_vae_v1/vae_best.pt | data/weights/VAE/vae_best.pt | VAE 基础权重、架构 |
| result/egfr_hg_cvae_v3/hg_cvae_best.pt | data/weights/HG-CVAE/hg_cvae_best.pt | HG 权重与标签标准化参数 |
| result/egfr_hg_cvae_rloo_v1/checkpoints/best_mean.pt | data/weights/RLOO/best_mean.pt | 完整 policy |
| result/EGFR_RAVEN_12head_9expert_v1/frozen_heads/head_00.pt ~ head_11.pt | data/weights/RAVEN/frozen_head/head_00.pt ~ head_11.pt | 12 个固定图编码头 |
| result/EGFR_RAVEN_12head_9expert_v1/experts/normalization.pt | data/weights/RAVEN/experts/normalization.pt | 归一化 |
| result/EGFR_RAVEN_12head_9expert_v1/experts/R_42.pt、R_43.pt、R_44.pt | data/weights/RAVEN/experts/同名 | 3 个 R readout |
| result/EGFR_RAVEN_12head_9expert_v1/experts/J_42.pt、J_43.pt、J_44.pt | data/weights/RAVEN/experts/同名 | 3 个 J readout |
| result/EGFR_RAVEN_12head_9expert_v1/experts/extratrees/ET_42.joblib、ET_43.joblib、ET_44.joblib | data/weights/RAVEN/experts/extratrees/同名 | 3 个 ExtraTrees |
| result/EGFR_RAVEN_12head_9expert_v1/experts/fusion.json | data/weights/RAVEN/experts/fusion.json | 三家族融合权重 |
| data/EGFR/EGFR_SMILES_pIC50.csv | data/EGFR/EGFR_SMILES_pIC50.csv | 默认批量评分输入 |
| processed/EGFR_RAVEN_V1/EGFR_graphs.bin | data/EGFR/EGFR_graphs.bin | 历史图转换（可选） |
| processed/EGFR_RAVEN_V1/EGFR_labels.pt | data/EGFR/EGFR_labels.pt | 图对齐原始 SMILES（可选） |
| data/EGFR/EGFR_fragment_sequences.pt | data/EGFR/EGFR_fragment_sequences.pt | 历史序列解码（可选） |
| result/egfr_hg_cvae_v3/scaffold_split.csv | data/EGFR/scaffold_split.csv | 保存历史划分；推理不读取 |
| data/chembl/chembl_fixed10701_sequences.pt | data/chembl/chembl_fixed10701_sequences.pt | 历史序列解码（可选） |
| data/chembl/chembl_all_smiles.csv | data/chembl/chembl_all_smiles.csv | 原始无标签数据（可选） |

注意 `RAVEN/frozen_head` 在新工程是单数，已在 config.py 中适配。旧工程 R_42_last.pt、R_43_last.pt、J_*_last.pt 等为训练断点；不需要补齐。R_44_last.pt 和 train_complete.json 可以保留，推理不读取。无须迁移 RAVEN cache/、旧 SQLite、metrics/、evaluation/、figures/。
