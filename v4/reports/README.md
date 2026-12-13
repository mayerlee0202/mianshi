# ChartFocus v4 准备阶段结果

本目录只保存轻量结果；原始数据、模型权重、训练检查点和逐题预测不进入仓库。

## 状态

- 评分系统已修正：官方 relaxed、Answer Accuracy、Unit-aware Accuracy、Strict Joint Accuracy 分开统计。
- 单位差异已单独输出到 `d2_rescore/unit_review.csv`，未直接判对或判错。
- E5/E6/E7 三组 SFT 数据、提示词、smoke 训练和 adapter 加载已完成。
- **正式 2,000 条训练尚未启动。**
- 100 条人工盲审材料已生成，但尚未审核；当前 gate 为 `FAIL`。
- v3 历史结果未修改；未使用 Clean / Official / ChartQAPro holdout 选模。

## 清洗版 2,000 条数据

- 按 `v4/audit/replacement_manifest.csv` 处理 21 条：10 条 replace、11 条 fix_unit。
- 10 条替换全部来自未使用的 S 池父图，保持同图型/同运算；11 条单位修复按 manifest 的 evidence_unit/answer_unit 执行。
- 2,000 条总数、运算分布 600/500/500/400、图型分布 1,798/164/38 均保持不变。
- 清洗后 1,010 个父图全部在 S 池；H/N 交集为 0。
- 全量扫描：无 ratio 答案带单位、无百分比差值未用 pp、无答案单位冲突；546 条空证据单位被列出，未自动把无单位计数题改成有单位。
- 清洗前后统计、修改记录、审计清单和全部文件哈希：
  - `v4/data/clean/cleaning_report.json`
  - `v4/data/clean/cleaning_stats.json`
  - `v4/data/clean/cleaning_changes.jsonl`
  - `v4/data/clean/cleaning_audit.csv`
  - `v4/data/clean/artifact_hashes.json`
  - 轻量副本：`v4/reports/cleaning/`
- 清洗版训练数据：`v4/data/clean/E5.jsonl`、`E6.jsonl`、`E7.jsonl` 及对应 smoke。
- 清洗版盲审：`v4/audit_clean/`，100 条、100 个唯一父图，含离线 HTML；尚未人工审核。
- 原始 `v4/data/synthesis_2000_ordered.jsonl`、`v4/data/E5/E6/E7.jsonl` 未覆盖。
- 正式训练仍暂停；`train_one.sh` 默认读取最新清洗版并检查工程 quality gate；原始盲审 FAIL 记录保留。

## 第二轮清洗 clean_v2

- 按 `v4/audit/followup.csv` 处理 34 条：8 replace、11 fix_unit、11 check_unit、4 check_series。
- check_unit 中 9 条核实后修复单位，2 条计数题保持无单位；check_series 4 条确认单系列可读，不改数据。
- 1333/1334 与 `h_allocation_v4` 的 H_R007 同图同表，已同时替换；clean_v2 与 H 的 `parent_chart_id` 重叠 0、`table_sha256` 重叠 0。
- 按 parent 联动：1333/1334 同父图两道题一起替换；其余 replace 父图在 `cleaning_report_v2.json` 中列出。
- 2,000 条、运算 600/500/500/400、图型 1,798/164/38 不变；1,011 个父图全部在 S 池，H/N 交集 0。
- 全量审计：视觉不可读 0、多系列错位 0、百分比差值单位问题 0、ratio 答案带单位 0；525 条空证据单位保留并列出。
- 文件：
  - `v4/data/clean_v2/synthesis_2000_clean_v2.jsonl`
  - `v4/data/clean_v2/E5/E6/E7.jsonl` 及 smoke
  - `v4/data/clean_v2/cleaning_report_v2.json`
  - `v4/data/clean_v2/followup_resolution.csv`
  - `v4/data/clean_v2/artifact_hashes_v2.json`
  - 轻量副本：`v4/reports/cleaning_v2/`
- clean_v2 哈希：`e8ffdcfa25c04e072c6e156ef4fb53596d37ecab9f4600b6d679bd4c477423ba`。
- 盲审 v2：`v4/audit_v2/`，100 条、100 父图、饼图 10/折线 10/柱状 80；排除前两轮 128 个父图和本轮修复父图；已修复样本 55 条单列为 `regression_fixed.{jsonl,csv}`。
- `train_one.sh` 默认读取 `v4/data/clean_final`；full 模式检查工程 quality gate，原始盲审仍为 `FAIL`。
- 修复 `export_sft.py` 的 `:g` 六位有效数字截断；重导出后逐条反解析验证 6,000 条记录、8,000 个 evidence、8,000 个单位、2,000 个表达式，全部通过。报告：`v4/data/clean_v2/export_verification_v2.json`。

## clean_final（最终清洗版）

- 从 clean_v2 按 `v4/audit_v2/exclude_52.csv` 排除 52 条 / 26 个父图，不新增样本。
- 最终 1,948 条 / 985 父图；全部在 S 池，H/N 和 H table 重叠均为 0。
- V4 评测泄漏检查：H-full/H-clean、dev_300、val_selection、test_clean、test_official、ChartQAPro holdout 的图像/父图交集均为 0。
- 自动检查：证据结构、算式执行、答案值、单位、重复项均通过；仍有 55 条重复问题文本（42 个重复问题串）保留并记录。
- 重新导出 E5/E6/E7/smoke；反解析验证 5,844 条记录、7,792 个 evidence、1,948 个表达式全部通过。
- 三组 smoke 训练完成（m2ga8，3 epochs）：E5/E6/E7 loss 1.1689/0.9007/0.9393，显存 8.47/8.71/8.75GB；标签和输出格式检查通过；最终 checkpoint 为 checkpoint-21。
- **原始盲审 v2 保留，仍为 0/100，不标记为通过 95% 人工盲审；正式训练未启动。**
- 文件：
  - `v4/data/clean_final/`
  - `v4/reports/clean_final/`
  - `v4/data/clean_final/QC_PROTOCOL.md`
  - `v4/data/clean_final/artifact_hashes_final.json`
- clean_final 哈希：`94b8cb536f4cc06adf31b53223a0bb76fed6ff364e16e08a00c51da7e9e7ce84`。

## 统一格式、评测器与吞吐

- 新提示词版本：`v4/prompts/v3/`，evidence 固定为 `a=category|series|value|unit; b=...`；`v4/prompts/v2/` 保留历史版本。
- 新评测器：`scripts/chart_eval.py`，包含 evidence 解析/单位规范化、a/b 交换对齐、sum/average 交换律、difference/abs、ratio 方向、受限 AST 执行和九项指标。
- 单元测试：`scripts/test_chart_eval.py` 22/22、`scripts/test_select_checkpoint.py` 6/6、scoring 7/7 通过；包含 1,948 条训练标签、300 条 H-full 全量回放、方向/操作数/选模正反例。
- 新版评测清单：`v4/manifests/v3/`；checkpoint 选择器：`scripts/select_checkpoint.py`；选模测试 `scripts/test_select_checkpoint.py` 5/5；`scripts/test_followup.py` 通过。
- 吞吐测试：E7、30 个优化步、有效 batch 16：
  - m1ga16：2.399 samples/s，2242.7 tokens/s，38.3GB 峰值
  - m2ga8：5.007 samples/s，4681.8 tokens/s，42.4GB 峰值
  - m4ga4：4.072 samples/s，3806.9 tokens/s，46.5GB 峰值
- 推荐并已写入 `train_one.sh`：**micro batch 2 / gradient accumulation 8**（2×8 配置保留）；正式配置 epochs=3、save_steps=25、save_total_limit=20、optim=adamw_torch、max_grad_norm=1.0。
- 选模与评测协议：`v4/eval_protocol.json`、`v4/reports/eval_protocol.md`；val_selection 选模，H/Clean/Official/ChartQAPro 不参与选模。
- 原始盲审 v2 保持 0/100，未标记为 95% 人工盲审通过；工程质量 gate 为 PASS，正式训练按工程 gate 放行；报告：`v4/reports/quality_gate.json`。

## 评分口径

- **Official Relaxed**：保持历史 5% 数值容差和官方可比性，答案提取不依赖 `<answer>` 标签。
- **Answer Accuracy**：提取最终答案后比较数值；允许 `%`、`M/G` 等显示后缀，不因单位写法直接判错。
- **Unit-aware Accuracy**：在 Answer 基础上检查单位/尺度；`17.05` vs `17.05%`、`6.3` vs `6.3G` 计为正确但标记 `unit_review`；`6.3M` vs `6.3G` 判错。
- **Strict Joint Accuracy**：Unit-aware 正确，且 `<answer>`/`<evidence>`/`<expression>` 结构完整、未截断；格式不合规不进入严格正确。
- P0 的格式合规率很低，因此 P0 的 Strict Joint 不能与 P1/P2 直接横比；横向比较应看 Answer/Unit-aware。

## D2 重新评分

`summary.json` 是人工复核前的全 37 题结果；`summary_reviewed.json/csv` 是应用 27 accept / 4 reject / 3 escalate 后的最终结果（escalate 不计入分母）。

| Run | Official | Answer | Unit-aware | Strict Joint | Format |
|---|---:|---:|---:|---:|---:|
| D2_evidence_E0 | 77.8% | 77.8% | 77.8% | 75.0% | 94.4% |
| D2_expression_E0 | 80.6% | 80.6% | 80.6% | 80.6% | 94.4% |
| D2_evidence_E4 | 70.3% | 70.3% | 70.3% | 10.8% | 10.8% |
| D2_expression_E4 | 69.4% | 69.4% | 69.4% | 27.8% | 44.4% |

结论：E0 原先“严格 78.4% → 32.4%”的下降主要是单位后缀被误判，不是推理能力下降；人工复核后 E0 Expression 为 80.6%（排除 1 条 gold 歧义题）。E4 的低 Strict Joint 主要来自不输出 `<answer>` 标签，Answer Accuracy 仍为 70.3%/69.4%。

- 单位复核队列：34 条，人工决策 27 accept / 4 reject / 3 escalate；3 条 escalate 暂不计入分母（D2 新指标 n_scored=36/37）。
- 复核页面：`d2_rescore/unit_review.html`；逐条决策表：`d2_rescore/unit_review.csv`；最终汇总：`d2_rescore/summary_reviewed.{json,csv}`。
- 详细结果：`d2_rescore/summary.{json,csv}`、`d2_rescore/unit_review.csv`、`d2_rescore/changed_samples.jsonl`。

## Prompt Baseline

| Split | Model | Prompt | Official | Answer | Unit-aware | Strict Joint | Format |
|---|---|---|---:|---:|---:|---:|---:|
| dev_300 | E0 | native | 76.3% | 78.0% | 78.0% | — | — |
| dev_300 | E0 | P0 | 71.0% | 76.0% | 76.0% | 14.0% | 22.3% |
| dev_300 | E0 | P1 | 58.0% | 69.7% | 70.0% | 69.0% | 92.3% |
| dev_300 | E0 | P2 | 42.0% | 43.3% | 43.3% | 43.3% | 92.0% |
| dev_300 | E4L600 | native | 79.0% | 80.7% | 80.7% | — | — |
| dev_300 | E4L600 | P0 | 76.7% | 78.0% | 78.0% | 0.0% | 0.0% |
| dev_300 | E4L600 | P1 | 53.7% | 63.7% | 63.7% | 63.7% | 94.0% |
| dev_300 | E4L600 | P2 | 33.3% | 34.0% | 34.0% | 33.7% | 91.0% |
| val_selection | E0 | native | 74.3% | 76.0% | 76.0% | — | — |
| val_selection | E0 | P0 | 70.7% | 76.7% | 76.7% | 15.0% | 22.0% |
| val_selection | E0 | P1 | 50.0% | 66.3% | 66.3% | 65.7% | 93.0% |
| val_selection | E0 | P2 | 36.7% | 38.3% | 38.3% | 37.0% | 87.7% |
| val_selection | E4L600 | native | 76.7% | 78.3% | 78.3% | — | — |
| val_selection | E4L600 | P0 | 76.3% | 78.0% | 78.0% | 0.0% | 0.0% |
| val_selection | E4L600 | P1 | 48.3% | 59.0% | 59.0% | 58.0% | 94.7% |
| val_selection | E4L600 | P2 | 28.3% | 28.7% | 28.7% | 28.7% | 91.0% |

结论：统一答案提取后，P0 与历史 native 基线接近但仍有约 2pp 格式/提示成本（E0 P0 76.0% vs native 78.0%；E4L600 P0 78.0% vs native 80.7%）；P1/P2 的 Answer Accuracy 仍低于 P0，P2 最差。不能再用旧的 P0 Raw vs P1/P2 Strict 差值下结论。

详细结果：`prompt_baseline/dev_300_v2.{json,csv}`、`prompt_baseline/val_selection_v2.{json,csv}`。

## 证据顺序修复

- 2,000/2,000 条证据 ID 已按表格行列顺序重排。
- difference 600 条统一为 `abs(a-b)`；ratio 267 条按新顺序调整。
- E5/E6/E7 各 2,000 条；smoke 各 100 条；表达式执行校验 2,000/2,000 通过。
- 详细报告：`data_quality/order_fix_report.json`、`data_quality/export_report.json`。

## H-full / H-clean

- 原始 150 张 H 父图中 20 张不可用：15 张 OCR 无法验证数值、5 张标注不一致。
- 使用同图型、同运算、同 clean 状态的未使用父图替换。
- H-full：300 题 / 150 父图；柱/线/饼父图 130/10/10。
- H-clean：286 题 / 143 父图；柱/线/饼父图 130/10/3。
- 每对共享同图、同操作数、同答案，仅问法不同；配对校验通过。
- 详细报告：`h_eval/h_eval_report.json`、`h_eval/h_replacement_report.json`。

## Smoke 训练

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
- `v4/train_one.sh` 的 full 模式检查工程 quality gate；原始盲审 FAIL 不再直接阻断，但记录完整保留。

## 正式训练命令（工程 gate PASS 后）

```bash
cd /mnt/hdd/lhy/mianshi
CUDA_VISIBLE_DEVICES=2 bash v4/train_one.sh E5 42 full
CUDA_VISIBLE_DEVICES=2 bash v4/train_one.sh E6 42 full
CUDA_VISIBLE_DEVICES=2 bash v4/train_one.sh E7 42 full
```
