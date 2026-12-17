# BLOCK_HGVAE_RLOO · EGFR inference release

## 架构总览

![DeepBlock HG-CVAE–RLOO 整体架构](figures/DeepBlock_HGCVAE_RLOO_Architecture.svg)

图 1. 从无标签分子序列预训练、解析活性条件建模到 RLOO 策略优化的整体架构。

## 1. 部署

本仓库包含源码、配置和除模型权重外的数据；受 GitHub 容量限制，`data/weights/` 下的模型权重未纳入版本控制。克隆后请根据 [DATA_MAPPING.md](DATA_MAPPING.md) 将原训练的权重文件放到 `data/weights/` 对应位置。模型权重补齐前可以阅读、检查源码，但不能运行完整推理。

仓库中有三个较大的数据文件通过 Git LFS 存储。首次使用请先安装 Git LFS，并沿用原有 GNN conda 环境；无需重新安装 DGL 或训练网络：

```powershell
git lfs install
git clone https://github.com/DEWSV/BLOCK_HGVAE_RLOO.git
conda activate GNN
cd BLOCK_HGVAE_RLOO
# 按 DATA_MAPPING.md 补齐 data/weights/ 后再运行推理
python main.py
```

所有运行参数在 `config.py`。默认 RLOO 生成，输入条件 10、12、14，各 128 次采样，随后由冻结 RAVEN 评分。可以直接调整采样数和显存相关批大小。所有默认输出均位于 `tables/`。配置中的输出文件同名时会被本次运行覆盖。既有 data/ 全部只读。

## 2. 模型关系

```text
历史训练：
ChEMBL 无标签序列 → 64D VAE
EGFR 分子图与 pIC50 → 12-head / 9-expert RAVEN
VAE 权重 + EGFR 序列/标签 → 65D HG-CVAE
HG-CVAE + 冻结 RAVEN 奖励 → RLOO policy

正式推理：
VAE / HG-CVAE / RLOO (独立生成器选项)
       ↓ 原始 Grammar 约束 + 砌块反序列化
       SMILES → RAVEN → 融合 pIC50 预测
```

三个生成器各自加载权重，不把同一分子依次送入三个生成器。RLOO 不是附加在 HG-CVAE 后面的新网络；`best_mean.pt['policy']` 就是优化后的完整 HG-CVAE 参数。原始 HG-CVAE 仍可独立调用。冻结 RAVEN 作为预测器使用。RLOO 请求 x 是先验导航条件，不是保证达到的实验 pIC50，也不对预测分数作截断。

- VAE：64D 标准高斯自由采样；原始 BiGRU 编码器和因果 Transformer 解码器。原始温度 0.95，Top-K=30。
- HG-CVAE：64D 结构坐标 + 1D 活性坐标；标准化条件 `c=(x-target_mean)/target_std`，解析活性坐标 `A=sqrt(1-0.25**2)*c+0.25*eps`。保留原始 CPU 随机数/配对采样，Top-K=30，温度 0.95。
- RLOO：同一个 65D 结构，严格加载 `policy`。原始 RLOO 温度 1.0，无 Top-K/Top-P，语法约束后全分布采样。
- RAVEN：每 head 输出 384D，拼接为 4608D；另有 1056D 物化特征（1024D Morgan + 32D RDKit descriptors）。保留原始 float16 reservoir 存储，再按原始训练集统计量做 float32 标准化。R/J/ET 各三个专家，家族内均值后读取 fusion.json 加权，不重新拟合融合系数。评分时逐 head 搬运到单卡，防止同时占用大量显存。

## 3. 入口

| MODE | GENERATOR / CONVERT_MODE | 输出 |
|---|---|---|
| generate | vae | 无条件分子 |
| generate | hg_cvae | 原始条件生成 |
| generate | rloo | 优化后的条件生成 |
| generate | all | 三种生成器的结果放在同一 CSV，按 generator 区分 |
| score | INPUT_CSV | raven_scores.csv |
| convert | mol_to_seq | sequences.csv |
| convert | seq_to_mol | converted_molecules.csv，输入 SEQUENCE_INPUT_CSV |
| convert | seq_pack_to_mol | converted_molecules.csv，输入 SEQUENCE_PACK（历史 ragged PT） |
| convert | mol_to_graph | molecules.bin + molecules_metadata.pt + graph_index.csv |
| convert | graph_to_mol | converted_molecules.csv，输入 GRAPH_INPUT、GRAPH_METADATA |

`SCORE_GENERATED=False` 可仅生成；此模式不需要导入 DGL。亦可直接运行 `python script/generate.py`、`python script/score.py` 或 `python script/convert.py`，配置均取根目录 config.py。

生成 CSV 每次尝试占一行，保留重复分子与失败状态。token_ids 为裸核心序列，不含 SOS/EOS/PAD；失败轨迹不作为合法分子评分。RLOO 额外保留采样 logp（含 EOS）。预测字段 raven_score、raven_r、raven_j、raven_et、family_sd、expert_sd；无有效分子时评分留空。

## 4. 工具接口

```python
from utils.sequence_codec import SequenceCodec
codec = SequenceCodec()
ids, status = codec.mol_to_sequence('CCO')
# 是否在原有词表取决于已有词表；未知砌块返回 oov，绝不扩充词表。
if ids is not None:
    mol = codec.sequence_to_mol(ids)
    smiles = codec.sequence_to_smiles(ids)

from utils.graph_codec import mol_to_graph, graph_to_mol
g = mol_to_graph('C[C@H](N)C(=O)O')
mol, status = graph_to_mol(g)

from utils.common import configure_runtime
from models.oracle import RavenOracle
oracle = RavenOracle(configure_runtime())
results = oracle.score(['CCO', 'c1ccccc1'])
```

`utils/serializer.py` 继承 EGFR 原始 BRICS 切分、端口编号、有序 DFS 规则；词表固定 10701，特殊 ID 固定 0–4。保留原有双向结构一致性验证，避免 OOV 被错误映射为普通砌块。新的序列化会要求原始 serializer 与生成器的反序列化都还原同一规范化异构 SMILES。

`utils/graph_features.py` 是原 RAVEN 编码，原节点 x 41D 和边 edge_attr 10D 保持完全相同。`utils/graph_codec.py` 可选增加 codec_atom/codec_bond 数据来恢复原子序号、同位素、显式 H、原子映射、手性和键立体信息。支持常见药物分子的结构往返；非常规立体标记和其他 RDKit 专用属性不保证全部可逆，不存储三维构象。历史 41/10D 图本身丢失了信息，默认要求原始 source_smiles 与图一致后才恢复；不会把近似骨架当作精确分子。需要处理原始 EGFR 图时，设置 `GRAPH_INPUT=EGFR_GRAPH`、`GRAPH_METADATA=EGFR_LABELS`。新图额外元数据不传给 RAVEN 网络。

## 5. 数据与权重迁移

本地原始目录树中推理所需文件已经齐全，无需补充；GitHub 仓库因容量限制未上传 `data/weights/`，克隆后须按 [DATA_MAPPING.md](DATA_MAPPING.md) 的路径补回模型权重。训练数据、scaffold_split.csv、训练完成记录可以保留，但纯生成/评分不依赖它们。历史 RAVEN 缓存、训练优化器断点、图片不需要。

加载时使用 strict=True。词表、VAE、HG-CVAE、RLOO 的已有身份 SHA256 仍校验，防止载入形状相同却词义不同的权重。`models/vae.py` 与 `utils/grammar.py` 是原始源码字节级拷贝；不要随意修改这两个文件的内容或换行格式。HG/RLOO 的相关文件必须来自同一历史运行。原 RLOO 的 RAVEN fingerprint 使用旧绝对路径和文件 mtime；新目录无法直接复算，未把该指纹当成迁移后的校验值。请确保 RAVEN 文件全部取自原始 EGFR 训练结果目录，而非 MolX/NCI60。

## 6. 验证范围

实际回收了 VAE、RLOO、RAVEN 原始源码 ZIP 与 HG-CVAE V3、EGFR serializer 源码。未使用架构猜测代替已知源码。迁移时已完成 Python 语法编译、模拟 checkpoint 严格加载/三个生成器采样、RDKit 真实序列往返测试。图编解码与 RAVEN 张量通路使用 DGL 最小接口替身做了结构测试；尚未执行真实 DGL、真实 checkpoint 或真实 EGFR 分数数值对照。本次 GitHub 发布仅整理并发布代码、数据（权重除外）与文档，不新增推理验证。保留原环境的依赖版本，不要求升级。评分为模型估计，不能当作实验测得活性。
