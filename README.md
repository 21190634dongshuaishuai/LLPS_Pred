# LLPS_Pred

研究一 B0 第二次实验核心代码：在完整作者数据版 LLPSense 与 RNAPSEC 上，使用冻结 ProtT5、氨基酸组成（AAC）、RNA 碱基组成和实验条件进行直接全特征融合预测。

本仓库仅包含代码与测试，不包含作者数据、自建数据、ProtT5 权重、checkpoint 或实验结果。

## 第二版模型

第二版删除蛋白质和 RNA 的独立线性投影，也不输入当前数据下全为零的 Missing Mask。完整特征直接拼接后进入共同的 128 维 MLP：

```text
组件特征 + 条件数值
  → Linear(input, 128)
  → ReLU
  → Dropout(0.1)
  → Linear(128, 1)
  → BCEWithLogitsLoss
```

- 蛋白质：冻结 ProtT5 masked mean 1,024 维 + AAC 21 维（20 种标准氨基酸及未知残基 X）。
- RNA E0：全长核苷酸 One-hot 的均值，即 4 维碱基组成。
- LLPSense：1,045 + 13 = 1,058 维输入，135,681 个可训练参数。
- RNAPSEC：1,045 + 4 + 5 = 1,054 维输入，135,169 个可训练参数。
- LLPSense 使用原始观测等权 BCE：每条原始观测的展开点权重为 `1/K_i`，实现时采用全局缩放权重后取 batch mean。
- RNAPSEC 使用逐记录等权 BCE。

## 代码结构

| 文件 | 职责 |
|---|---|
| `scripts/b0_second_train.py` | 第二次 B0 直接融合训练、验证、checkpoint 与逐记录预测 |
| `scripts/b0_second_verify.py` | 第二次独立复跑验收及与第一次结果的配对比较 |
| `scripts/b0_full_data.py` | 完整作者数据审计、原始展开映射、MMseqs2 联合分组与五折划分 |
| `scripts/b0_full_embed.py` | 使用冻结 ProtT5 缓存逐残基和均值池化特征 |
| `scripts/b0_full_train.py` | 第一次 B0 实现及第二版复用的特征、条件和评价函数 |
| `scripts/b0_train.py` | 第一次模型、原始观测权重及标准化函数 |
| `scripts/b0_data.py` | 作者数据读取、条件展开、同源保护和分组折分函数 |
| `scripts/llpsense_range_sampling.py` | LLPSense 作者区间展开规则 |
| `scripts/rebuild_bertig.py` | 哈希、FASTA、XLSX 等基础读取工具 |
| `tests/` | 条件、序列契约、权重、分组和第二版参数量测试 |

## 已核验环境

| 步骤 | 环境 |
|---|---|
| 第二版训练与验收 | Python 3.11.16；PyTorch 2.5.1+cu121；NumPy 2.4.6；scikit-learn 1.9.1 |
| ProtT5 特征提取 | Python 3.10.20；PyTorch 2.2.1+cu121；Transformers 4.39.2 |
| 蛋白同源分组 | MMseqs2，可执行文件路径通过 `--mmseqs` 指定 |

第二版训练可直接复用已核验的特征缓存，不要求训练环境安装 Transformers。需要重新提取 ProtT5 特征时，可使用单独的 `requirements-embed.txt` 环境。

## 数据前提

运行前需要准备第一次实验冻结的完整作者数据版本及特征缓存。代码会核验：

- 原始记录和模型输入的 SHA-256；
- 蛋白质构建体与特征的对应关系；
- 外层折号及 Train/Validation 角色；
- 条件值有限性和第二版全零 Mask 前提；
- 复跑的预测、训练历史与权重哈希。

作者原始数据及模型权重应由使用者依据原论文、作者仓库和许可要求单独获取。本仓库不提供再分发副本。

## 测试

```bash
PYTHONPATH=scripts python -m unittest discover -s tests -p "test_b0*.py" -v
```

## 第二版训练示例

以下是本次 A100 实验使用的实际入口；在其他机器上运行时需替换数据和特征路径。

```bash
PYTHONPATH=scripts python scripts/b0_second_train.py \
  --data /data/m252202014/LLPS-Pred/b0_20261202_full_author_v4/data \
  --source LLPSense \
  --outer-fold 0 \
  --features /data/m252202014/LLPS-Pred/b0_20261202_full_author_v4/llpsense_features \
  --out /data/m252202014/LLPS-Pred/b0_20261202_full_author_second_v1/llpsense_fit \
  --seed 42 \
  --max-epochs 100
```

RNAPSEC 使用相同协议，将 `--source` 改为 `RNAPSEC`，并指定对应的特征与输出目录。

## 评价边界

- 第二次实验首先用于第 0 外折、seed 42 的开发集工程验收和配对比较。
- 单折单种子结果不能证明架构优劣或跨家族泛化能力。
- LLPSense 的全部展开输入包含派生标签，不能当作新增独立实验证据。
- 外层测试应在模型与配置锁定后评价，不得用于反复选择架构。

## 第三版：LLPSense 步级诊断与训练协议

第三版固定第二版 `B0Direct`，新增以下训练与诊断能力：

- 以 global step 为横坐标，默认每 100 个优化步验证一次；
- 使用 PR 曲线梯形积分 AUPRC 选择 checkpoint，旧 AP 仅作兼容日志；
- step 0 仅诊断未训练模型，不参与 checkpoint 选择；
- 每次中途验证后恢复 `model.train()`，避免意外关闭 Dropout；
- 分别保存 `batch_history.tsv` 与 `eval_history.tsv`；
- 固定 checkpoint 记录 Train/Validation 的真实单点、全部展开和派生点指标；
- 同时记录逐点 BCE 与原始观测等权 BCE，以及 AUPRC、AUROC、Brier、MCC、Accuracy、F1、Precision、Recall、Specificity；
- 保存最佳 global step、停止原因、最佳权重、验证阈值和逐记录 logit/概率。

新增文件：

| 文件 | 职责 |
|---|---|
| `scripts/b0_third_train.py` | 学习率、Dropout、Weight decay、batch size、步数预算和步级早停 |
| `scripts/b0_third_report.py` | 学习率/Dropout/多种子比较及 global-step 诊断图 |
| `scripts/b0_curve_replay.py` | 对既有训练补充逐 epoch 验证 BCE，并核验与原产物一致 |
| `tests/test_b0_third.py` | AUPRC、权重口径、step 0、最佳权重恢复及训练模式测试 |

第三版命令示例：

```bash
PYTHONPATH=scripts python scripts/b0_third_train.py \
  --data /data/m252202014/LLPS-Pred/b0_20261202_full_author_v4/data \
  --source LLPSense \
  --outer-fold 0 \
  --features /data/m252202014/LLPS-Pred/b0_20261202_full_author_v4/llpsense_features \
  --out /data/m252202014/LLPS-Pred/b0_20261202_third_lr/T1 \
  --seed 42 \
  --lr 0.0003 \
  --dropout 0.1 \
  --weight-decay 0.0001 \
  --batch-size 64 \
  --max-steps 6000 \
  --eval-every-steps 100 \
  --patience-checks 20
```

诊断图依赖见 `requirements-report.txt`。实验数据、checkpoint、日志和诊断图不纳入仓库。

## 最终验收与作者基线

新增 seed 2026 的第 0 外折内部开发划分、唯一 B0 验收入口，以及两个作者模型的同划分重训适配：

| 文件 | 职责 |
|---|---|
| `scripts/b0_acceptance_split.py` | 在第 0 外折开发数据内按保护组生成固定 seed 2026 的 Train/Validation 映射 |
| `scripts/author_llpsense_embed.py` | 按作者实现提取包含 EOS 的 ProtT5 均值特征 |
| `scripts/author_baselines.py` | Author-LLPSense XGBoost 固定配置重训、Author-RNAPSEC AdaBoost 分组内层选择 |
| `scripts/b0_acceptance_verify.py` | 验收学习轨迹、常数参考、预算、逐记录配对及训练曲线 |
| `tests/test_b0_acceptance_split.py` | 新划分角色继承、组隔离、类别覆盖与单任务分组测试 |
| `tests/test_author_baselines.py` | 作者条件顺序、EOS 池化、131 维输入及概率转换测试 |

`b0_third_train.py` 新增可选 `--development-split`，所有标准化、损失权重和训练阳性率均基于新 Train 重新计算。原五折数据和历史实验产物不被覆盖。

## 三套代码的独立管理

本仓库只维护我们的自研实现和适配脚本。两个作者项目通过独立 submodule 固定到已审计提交，不把作者源码复制为自研代码：

| 代码 | 独立来源 | 固定提交 |
|---|---|---|
| 自研 LLPS_Pred | 本仓库 | 以本仓库提交历史为准 |
| LLPSense 作者代码 | `https://github.com/NearNiah/LLPSense` | `deddce28b2895c23cf564fbe7f8de53a2a679b58` |
| RNAPSEC 作者代码 | `https://github.com/ycu-iil/RNAPSEC` | `2c4c7889649a929020c9615a1d50f09aaed60813` |

需要本地查看作者源码时运行：

```bash
git submodule update --init third_party/LLPSense third_party/RNAPSEC
cd third_party/LLPSense && git checkout deddce28b2895c23cf564fbe7f8de53a2a679b58
cd ../RNAPSEC && git checkout 2c4c7889649a929020c9615a1d50f09aaed60813
```

A100 上的自研训练、作者特征提取和两个作者基线统一使用共享 `ai` 环境。为满足 RNAPSEC 作者 AdaBoost 的 `SAMME.R` 实现，当前环境使用 scikit-learn 1.2.2；完整版本见 `requirements.txt`。作者数据、模型文件和实验产物不纳入 GitHub。

## B1 首轮候选架构：单通道分子间关系

B1 在已验收的 B0 直接融合路径上新增一个**单通道、条件无关**的逐残基分子间关系分支。核心研究问题：在 B0 已具备完整全局序列特征及实验条件特征的情况下，显式构建逐残基分子间潜在关系能否进一步提高 LLPS 预测能力。B1 不是最终创新模型，而是 L（自适应多尺度局部学习）、M（多通道分子关系）、C（条件驱动关系）的共同基础。

### 计算流程

```text
蛋白质序列 s（长度 L）
    ├── 冻结 ProtT5 → H [L,1024] ─────┬── masked mean → h̄ [1024]      （B0 路径原样保留）
    │                                 │
    ├── AAC [21]                      │
    │                                 ↓
    └── 逐位置 One-hot X [L,21] → Concat [H,X] [L,1045]
                                      ↓
                          Linear(1045,32) + LayerNorm(32)
                                      ↓
                                 U [L,32]
                                      ↓
                         R = U diag(w) Uᵀ / √32   （同种分子两个独立拷贝，保留对角线，无行 Softmax）
                                      ↓
                       ReLU(R) 与 ReLU(-R) 各对有效残基对取平均
                                      ↓
                               g_R [2]
                                      ↓
实验条件 C [13] → Concat [h̄, AAC, C, g_R] [1060]
                                      ↓
               Linear(1060,128) → ReLU → Dropout(0.1) → Linear(128,1)
```

- 关系算子为对角参数化的可学习双线性：`r_ij = u_iᵀ diag(w) u_j / √32`，`w` 允许正负、非全零初始化（全零会使 ReLU 双路在零点无梯度，分支永久死亡）。
- 固定非线性读出 `g_R = [mean(ReLU(R)), mean(ReLU(-R))]` 无可训练参数；纯双线性加全局均值会退化为全局融合（`mean(R) = ūᵀ D ū / √d`），非线性必须在逐对关系之后、聚合之前。
- 关系值仅依赖序列：固定模型参数下改变条件只改变最终预测，不改变关系读出。
- 训练沿用 B0 已验收协议：AdamW lr=3e-4、Dropout 0.1、weight decay 1e-4、batch 64、原始观测等权 BCE、每 100 step 评价、step 0 仅诊断、真实单点梯形积分 AUPRC 选 checkpoint、首轮 2,000 step 预算、seed 42、seed-2026 验收划分、外层 Test 封存。

### B1-Global 对照

B1-Global 与 B1 使用相同投影、关系权重、读出与预测头，参数量完全一致（169,505），区别仅在计算与聚合顺序：先对投影表征取有效位置均值，再计算单一全局双线性标量，不构造 L×L 关系矩阵。B1 vs B0 回答新增关系分支是否有预测收益；B1 vs B1-Global 回答在相同参数量下，先构建逐残基对关系再聚合是否有额外价值。

| 模型 | 可训练参数 | 相对 B0 |
|---|---|---|
| B0 | 135,681 | — |
| B1-Global | 169,505 | +24.93% |
| B1 | 169,505 | +24.93% |

### 新增文件

| 文件 | 职责 |
|---|---|
| `scripts/b1_relation.py` | 关系分支模型（B1 与 B1-Global 共用）、残基 One-hot、逐残基缓存加载与核验、全矩阵/分块两条读出路径 |
| `scripts/b1_train.py` | B1 首轮训练入口：按 construct_id 去重计算关系读出并映射回记录、B0 协议训练、g_+/g_- 与关系权重诊断 |
| `tests/test_b1.py` | 参数量、形状、对称性、padding 不变性、手算读出示例、双线性退化等式、分块一致性、去重梯度一致、条件无关、B0 路径保持、缓存核验测试 |

### 工程约束

- 复用 `b0_full_embed.py` 的逐残基缓存（`residue/*.npy`）与 pooled 缓存，不重新提取 ProtT5；加载时核验缓存形状、有限值与审计序列长度。
- 同一构建体对应多条展开记录时，同一优化步内按唯一 construct_id 去重计算关系读出，再映射回各记录，保证全部记录的梯度正确累积；投影与关系权重每步更新，不做长期缓存。
- 长序列默认按 1,024 行分块累积正负幅度和（`--chunk-rows 0` 禁用），结果与全矩阵聚合一致（测试覆盖输出与梯度）。
- 逐残基缓存常驻原 dtype（float16），仅批次内转 float32，限制内存占用。

### 测试

```bash
PYTHONPATH=scripts python -m unittest discover -s tests -p "test_b1*.py" -v
```

### B1 训练示例

以下为 A100 首轮使用的入口（数据、特征与划分路径按实际实验目录替换）：

```bash
PYTHONPATH=scripts python scripts/b1_train.py \
  --data /data/m252202014/LLPS-Pred/b0_20261202_full_author_v4/data \
  --features /data/m252202014/LLPS-Pred/b0_20261202_full_author_v4/llpsense_features \
  --development-split /data/m252202014/LLPS-Pred/development_split_seed2026.json \
  --out /data/m252202014/LLPS-Pred/b1_first_round/b1_pairwise \
  --readout-mode pairwise \
  --device cuda
```

B1-Global 对照将 `--readout-mode` 改为 `global`，其余参数保持一致。

按验证 BCE 选模时，B0、B1-Global 和 B1 的入口均使用
`--selection bce --patience-checks 6`。`--development-cohort` 可传入与验收划分
绑定的已审计队列文件。队列文件记录数据及划分的 SHA-256、训练原始观测 ID 和验证
实测点原始观测 ID，筛选保留原有分组角色和行顺序。三组比较应共用同一份队列文件。

L 对照使用 `--readout-mode pairwise`，分别传 `--local-mode none`、`fixed` 和
`learned`。L 根据序列距离与内容分数聚合双向上下文，两个注意力头各 16 维，尺度从 4
和 16 个残基开始。两组 L 共用相同初始化和注意力结构，可学习组在对数空间更新尺度。

LLPSense 作者五折使用已审核的 `cv_plan.json` 和同目录的 `features/`。将
`DATA_DIR` 指向冻结的观测、模型输入和数据审计目录，为每一折分别运行下列入口。

```bash
PYTHONPATH=scripts python scripts/train_llpsense_author_cv.py \
  --run-dir "$RUN_DIR" --data "$DATA_DIR" --fold 1 --model b1 --out "$OUT_DIR"
```

`--fold` 取 1 到 5，`--model` 取 `b0`、`b1`、`b1_global` 或 `l`，其中 `l` 使用可学习尺度。

### 首轮边界

- 本轮仅实现并验证 LLPSense 单蛋白同型关系；RNAPSEC 需先完成 RNA 编码器选型再扩展异型关系（P–P、P–R、R–R）。
- 不扩大数据、不打开外层测试、不更换作者模型、不引入 L/M/C 模块、不重新启动常规 B0 调参。
- 32 维投影、对角关系权重与正负幅度读出属于首版设计选择，不是已有实验结论；有效性由 B1/B1-Global/B0 同输入、同预算、同划分的匹配对照判定。

## 统一 GPU 训练与首轮验收口径

三个模型（B0 / B1-Global / B1）的正式比较统一在 A100 CUDA 上以 FP32 训练，保留 B0 的 CPU 运行方式。

### 设备与确定性

- `b0_third_train.py` 新增 `--device {cpu,cuda}`（默认 `cpu`，历史行为不变）；`b1_train.py` 保持 `--device`（默认 `cuda`）。
- 共享 `scripts/training_runtime.py`：确定性运行时（单线程、`use_deterministic_algorithms(True)`、CUDA 时自动设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`）、设备指纹（torch/CUDA/cuDNN/GPU 型号）、峰值显存统计。
- 全部模型与输入张量统一 FP32，不引入 AMP/FP16/BF16；权重保存时统一转 CPU numpy。

### seed-2026 验收划分强制校验

`development_split_seed2026.json` 是唯一允许的 Train/Validation 划分，指纹与统计在 `training_runtime.py` 中固化为常量：

- 划分文件 SHA-256：`74d7d5a57b7c27a0c71428da41d326397ede57a3c941a4e36aa66f209bae8431`（与 B0 最终验收 `b0_final_acceptance/dev2026_seed42/summary.json` 记录一致）。
- 预期统计：训练原始观测 1,981、训练展开输入 31,268、验证原始观测 484、验证真实单点 180、验证展开输入 8,362、验证保护组 33。任一不符立即报错停止。
- `b1_train.py` 的 `--development-split` 为必填参数，无任何静默回退；`b0_third_train.py` 保留旧划分用法（历史五折协议），新增 `--require-acceptance-split` 开关供首轮统一比较强制校验。

### 诊断口径

- 关系读出常数检测改用标准差阈值（`std < 1e-8`，阈值仅为诊断、非验收标准），分别报告记录层面与唯一构建体层面的 `g_plus_constant`、`g_minus_constant`、`constant_readout`、均值/标准差/最值、零值退化比例与相关系数，避免展开输入主导诊断。
- 梯度与权重诊断区分四个时刻：最后一步 w 梯度范数、全程平均 w 梯度范数、最佳 checkpoint 步的 w 梯度范数、最佳 checkpoint 权重统计；另在最后一步检查投影层、LayerNorm 与关系权重均仍有非零梯度（`gradient_diagnostics.last_step_gradient_health`）。
- `EarlyStopper` 新增 `improved_last_check` 标志，用于把最佳步的梯度统计与最佳步对齐。

### 显存与效率

- 关系计算保留同一优化步内按 `construct_id` 去重的机制；长序列默认按 1,024 行分块（`--chunk-rows`），分块与全矩阵的输出和梯度一致性由测试覆盖。
- 显存不足或明显瓶颈时才考虑 activation checkpointing 等优化，且任何优化需先验证输出与梯度一致性；禁止截断序列、删除长样本或静默降低 batch size。

### 新增文件

| 文件 | 职责 |
|---|---|
| `scripts/training_runtime.py` | 确定性运行时、设备指纹、峰值显存、验收划分指纹与统计强制校验、两层读出诊断 |
| `tests/test_training_runtime.py` | 划分校验（指纹/统计）、常数检测（非零常数）、EarlyStopper 标志、梯度健康、CPU/GPU 一致性（无 CUDA 自动跳过）、同种子初始参数一致 |
