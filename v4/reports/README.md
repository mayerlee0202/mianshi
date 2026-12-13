# ChartFocus v4 准备阶段结果

本目录只保存轻量结果；原始数据、模型权重、训练检查点和逐题预测不进入仓库。

## 状态

- E5/E6/E7 三组 SFT 数据、提示词、smoke 训练和 adapter 加载已完成。
- **正式 2,000 条训练尚未启动。**
- 100 条人工盲审材料已生成，但尚未审核；当前 gate 为 `FAIL`。
- v3 历史结果未修改；未使用 Clean / Official / ChartQAPro holdout 选模。

## 证据顺序修复

- 2,000/2,000 条证据 ID 已按表格行列顺序重排。
- difference 600 条统一为 `abs(a-b)`；ratio 267 条按新顺序调整。
- E5/E6/E7 各 2,000 条；smoke 各 100 条；表达式执行校验 2,000/2,000 通过。
- 详细报告：`data_quality/order_fix_report.json`、`data_quality/export_report.json`。

## D2 严格解析重评分

旧 relaxed 评分会把 evidence/expression 中的数字误当答案，旧分数不可用于 v4 对照。

| Run | 旧正确 | 严格正确 | 旧准确率 | 严格准确率 |
|---|---:|---:|---:|---:|
| D2_evidence_E0 | 28/37 | 17/37 | 75.7% | 45.9% |
| D2_evidence_E4 | 26/37 | 4/37 | 70.3% | 10.8% |
| D2_expression_E0 | 29/37 | 12/37 | 78.4% | 32.4% |
| D2_expression_E4 | 25/37 | 10/37 | 67.6% | 27.0% |

详细结果：`d2_rescore/`。

## P0/P1/P2 提示基线

P0 使用 raw accuracy；E0/E4L600 经常不输出 `<answer>` 标签，P0 的 strict 分数会被格式失败压到接近 0。P1/P2 使用严格标签解析。

| Split | Model | P0 raw | P1 strict | P2 strict |
|---|---|---:|---:|---:|
| dev_300 | E0 | 62.0% | 58.0% | 43.3% |
| dev_300 | E4L600 | 77.0% | 59.3% | 33.3% |
| val_selection | E0 | 61.3% | 59.0% | 37.0% |
| val_selection | E4L600 | 77.0% | 57.0% | 28.7% |

结论：P1 优于 P2；P2 的算式要求带来更高 Token/延迟，且准确率下降。

详细结果：`prompt_baseline/`。

## H-full / H-clean

- 原始 150 张 H 父图中 20 张不可用：15 张 OCR 无法验证数值、5 张标注不一致。
- 使用同图型、同运算、同 clean 状态的未使用父图替换。
- H-full：300 题 / 150 父图；柱/线/饼父图 130/10/10。
- H-clean：286 题 / 143 父图；柱/线/饼父图 130/10/3。
- 每对共享同图、同操作数、同答案，仅问法不同；配对校验通过。
- 详细报告：`h_eval/h_eval_report.json`、`h_eval/h_replacement_report.json`。

## Smoke 训练

顺序修复后的最终 smoke：100 条、1 epoch、7 步。

| Arm | Train loss | Token acc | 显存 | 可训练参数 |
|---|---:|---:|---:|---:|
| E5 | 2.3566 | 77.54% | 6.40GB | 17.4326M / 0.8127% |
| E6 | 1.7931 | 72.21% | 6.48GB | 17.4326M / 0.8127% |
| E7 | 1.8382 | 71.72% | 6.50GB | 17.4326M / 0.8127% |

- Loss Mask：E5 只监督 answer；E6 监督 evidence+answer；E7 监督 evidence+expression+answer。
- 最长 876/906/912 token，均 <4096；100/100 标签正确。
- 三组 checkpoint-7 均可加载并完成单样本推理。

详细检查：`smoke/smoke_check.json`。

## 盲审 gate

- 100 条盲审材料：bar 87 / line 11 / pie 2；100 个唯一父图。
- 当前 `v4/audit/blind_review.csv` 尚未人工填写，gate 为 `FAIL`。
- 放行要求：100 条完整、每条有独立 `my_answer`、五项全对率 ≥95%。

## 正式训练命令（待盲审通过后）

```bash
cd /mnt/hdd/lhy/mianshi
CUDA_VISIBLE_DEVICES=2 bash v4/train_one.sh E5 42 full
CUDA_VISIBLE_DEVICES=2 bash v4/train_one.sh E6 42 full
CUDA_VISIBLE_DEVICES=2 bash v4/train_one.sh E7 42 full
```
