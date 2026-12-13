# ChartFocus

Qwen3-VL-2B-Instruct 在 ChartQA / ChartQAPro 上的图表问答诊断与后训练实验。

项目关注：面对同一张图中的多个年份、系列和数值，2B 模型能否先选准实体与数值，再用简短表达式完成计算；视觉证据监督与算式监督是否优于只训练答案，以及收益能否迁移到自然题和外部数据集。

## 当前状态

- 已完成数据审计、dev/val/外部留出划分、E0 基线与 E4-large LoRA
- 已完成 I0–I2、I3–I4、G1 D1/D2 诊断
- 已生成 2,000 条合成过程数据并通过 G0 审计（100 条自动 + 10 条人工抽查）
- 已冻结 H-full/H-clean、N_original、N_balanced
- **G1 决策点：证据监督成立，算式监督不稳健；E5/E6/E7 训练尚未启动**

关键数字见 [`docs/chart_focus_experiments.md`](docs/chart_focus_experiments.md)。

## 仓库结构

```text
docs/                      方案 v1-v4 与实验整理
scripts/                   数据审计、推理、训练、诊断脚本
v3/manifests/              v3 冻结清单与哈希
v3/diagnostics/            D1/D2 诊断输入与分析
v3/data/synthesis_2000/    2,000 条合成数据与 G0 审计
v3/runs/                   v3 诊断运行结果
```

以下目录不入库：

- `data/`：ChartQA、ChartQAPro 原数据与处理后数据
- `qwen/`：Qwen3-VL-2B-Instruct 权重
- `output/`：LoRA 权重与训练输出

## 环境

```text
Python 3.12
torch 2.8.0+cu128
transformers 4.57.6
qwen-vl-utils 0.0.14
ms-swift 4.6.2
peft 0.22.0
gradio 6.17.3
rapidocr_onnxruntime 1.4.4
anls 0.0.2
```

建议使用项目已有环境：

```bash
export PATH="/mnt/hdd/lhy/env/chart_focus/bin:$PATH"
```

## 数据与模型

本项目不重新分发数据集和模型权重。

- ChartQA：https://github.com/vis-nlp/ChartQA
- ChartQAPro：https://github.com/vis-nlp/ChartQAPro
- Qwen3-VL-2B-Instruct：https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct

脚本默认使用以下本地路径，可在各脚本顶部修改：

```text
/mnt/hdd/lhy/mianshi/data
/mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct
/mnt/hdd/lhy/mianshi/output/e4_large_lora/checkpoint-600
```

## 主要结果

| 实验 | 结果 |
|---|---|
| E0 dev_300 | 77.67%（Human 68.0 / Augmented 87.3） |
| E4-large 12k | Clean Test 80.17%；Official 80.08%（+1.44pp，p=0.0061） |
| ChartQAPro 已看 300 题 | E0 23.49% vs E4L600 23.21% |
| I3 精确证据（37 题） | E0 54.1→83.8；E4L600 59.5→78.4 |
| I4 证据+算式（37 题） | E0 89.2；E4L600 73.0 |
| G1 自生成证据 | E0 75.7；E4L600 70.3 |
| 2,000 合成池 | 2,000/2,000；1,000 父图 × 2 题 |

## 关键结论

1. 整图局部裁剪（oracle crop）为负结果：有裁剪 214 题从 83.2% 降至 79.9%。
2. E4-large 有约 +1.4~1.5pp 域内收益，但 ChartQAPro 外部未见迁移。
3. 模型依赖图像；主要错误在证据选择、运算和答案格式。
4. 精确证据能大幅挽回错误；算式监督对 E4L600 无稳定增益。
5. 2,000 条合成数据已通过 G0；训练前仍需完成 v4 要求的 100 条盲审与 P0/P1/P2 提示基线。

## 文档

- [v4 执行手册](docs/chart_focus_project_plan_v4.md)
- [v3 方案](docs/chart_focus_project_plan_v3.md)
- [v2 诊断方案](docs/chart_focus_project_plan_v2.md)
- [初版方案](docs/chart_focus_project_plan.md)
- [实验与结果整理](docs/chart_focus_experiments.md)

## 复现入口

常用脚本：

```bash
# 数据审计
python scripts/audit_data.py

# dev_300 冻结
python scripts/make_dev_manifest.py

# 统一推理
python scripts/run_inference.py --manifest ... --out-dir ...

# 合成数据与审计
python scripts/build_v3_synthesis_2000.py
python scripts/audit_v3_synthesis_100.py

# D1/D2
python scripts/build_v3_d1_d2_manifests.py
```

各脚本的默认路径和参数以源码为准；原始数据与权重不入库，需先按上文下载。
