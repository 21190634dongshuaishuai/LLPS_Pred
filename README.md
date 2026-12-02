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
