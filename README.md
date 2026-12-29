# 基于 Qwen3-VL 的图表数值推理与可验证过程监督研究

Qwen3-VL-2B-Instruct 在图表数值推理（ChartQA / ChartQAPro）上的领域 LoRA、可验证过程监督、输出模式解耦与输出协议可靠性研究。项目关注模型是否能真正绑定视觉证据、选择 lookup/calculate 任务、输出可解析的 Evidence / Expression / Answer，并在指令改写下保持输出协议。

> 本仓库不重新分发 ChartQA/ChartQAPro 数据与 Qwen 权重；所有评测集均为已查看的开发/诊断集（seen diagnostic），无全新盲测，无模型权重上传。

## 核心工作

- **视觉依赖诊断**：错误图像 / 无图 / Oracle Evidence 干预，验证图像与证据的作用。
- **可验证过程监督**：合成过程数据 + Evidence/Expression/Answer 目标，任务平衡，parent-chart 隔离。
- **字段级损失**：`E10ALoss` 分段权重 `evidence 0.30 / expression 0.20 / answer 0.50`，Evidence 字段级 unit/separator 权重；无 Plan loss。
- **语义与执行评价**：表达式语义等价、变量对齐、实例执行、严格/可恢复答案与执行器辅助指标明确分离。
- **语言捷径与最小干预**：2×2 关键词/风格实验 + 只删一个 `series` 的最小干预；将结果解释为输出行为，不声称内部推理。
- **输出模式解耦（E12）**：同一题配对 Direct/Structured 指令 vs 修正等预算 CONTROL；3,448 行 / 432 optimizer steps；Assistant Target 多重集与 72,512 supervised token 完全一致。
- **未见指令与协议可靠性**：4 条未见 Direct/Structured 指令；S0 原始未见指令 → S1 外层标签 Schema → S2 完整字段 Schema；报告未解决的指令模板与字段绑定泛化问题。
- **去重与冻结归档**：跨集合重复审计（1050→900 唯一同题；指令/Schema 2,400 输出是重复测量），按 parent chart 聚类统计。

## 主要结果

| 实验 | 关键结果 |
|---|---|
| E0 → E9 领域 LoRA（ChartQA Clean Direct） | 59.98% → **80.49%**（+20.52pp）；ChartQAPro 已看 holdout 21.46%→19.90%（无外部迁移证据） |
| E9 → E10-A 过程监督（H-lookup P2） | 18.67% → **92.67%**；dev300 P2 16.00%→49.33% |
| E11 语义自然化 | Stage3 Paraphrase process 34.00%→36.67%，未解决改写崩溃 |
| 最小关键词删除（E11） | 删除单个 `series` 使 process coverage 96%→4%（p=3.39e-21）；输出模式捷径 |
| E12_PAIRED Direct/Structured 模式切换 | Direct 合规 100%；Structured process 97.87% vs 97.20%（配对差 ns）；关键词 gap 0pp vs E11 ~88–92pp |
| E12 Direct→Structured 收益（750题） | PAIRED 84.27%→94.13%（+9.87pp）；CONTROL 83.07%→94.40%（+11.33pp）；配对无显著优势 |
| E12 目标达标 | 每组 7/8；自然化 Direct 答案 85.33%/83.33% 未达 92% 目标 |
| 未见 Structured 指令 S0/S1/S2 | process coverage 35.5%/10.7%/50.3%（PAIRED）；S2 五项探索目标均未达 |
| 评分补充 | S1 严格证据链执行 19.33%/23.33% vs 表达式实例数值 58.00%/65.33%；执行器结果不计为模型答案 |

完整数据与受控结论见：
- [最终结果归档](v8/reports/final_archive/final_results_archive.md)
- [去重审计](v8/reports/final_archive/eval_dedup_audit.md)
- [技术报告](docs/TECHNICAL_REPORT.md)
- [E12 主评测](v8/reports/e12_eval/evaluation_report.md)
- [未见指令评测](v8/reports/e12_eval/heldout/heldout_report.md)
- [协议审计](v8/reports/e12_eval/protocol_audit/output_protocol_audit_report.md)
- [S1 Schema 干预](v8/reports/e12_eval/schema_intervention/schema_intervention_report.md)
- [S2 完整 Schema 干预](v8/reports/e12_eval/schema2_intervention/schema2_report.md)
- [评分补充](v8/reports/e12_eval/scoring_supplement.md)
- [面试讲解稿与题库](docs/INTERVIEW_SCRIPT_QA.md)、[简历描述](docs/RESUME_PROJECT.md)

## 关键局限（诚实结论）

1. **未见 Structured 指令泛化失败**：S0/S1/S2 均未恢复到 canonical 标准指令（过程覆盖 35.5/10.7/50.3% vs 98.7%），且 S2 仍有 lookup 非空表达式 40.8/31.4%、重复 Evidence 标签 15.7/23.0%、未声明变量引用等问题。
2. **配对监督未显示显著优势**：E12 模式切换与关键词鲁棒性提升来自指令条件化输出监督；配对本身相对等预算修正 CONTROL 无显著增益。
3. **自然化 Direct 答案准确率未达 92% 目标**（85.33/83.33%），Structured 同题更高（94.0/94.67%）。
4. **样本与隔离限制**：E12 为等预算交叉只使用 244 个唯一合成父题（E10-A 为 974）；评测全为 seen diagnostic，无全新盲测/人类金标声明。
5. **输出行为≠内部推理**：所有结论仅针对可观察输出模式与过程正确性，不推断模型内部推理机制。

## 多随机种子稳定性配置

已冻结 `v8/configs/e12_{paired,control}_s{123,2025}.json`（仅 seed/data_seed/output_dir 与 s42 不同；相同数据、loss、超参、432 步、fresh base）。执行状态与结果记录在 `v8/reports/e12_stability/`；在共享 GPU 显存不足时不会以未完成结果冒充稳定性验证。

## 仓库结构

```text
scripts/                统一推理与基础评测脚本
docs/                   技术报告、简历描述、面试讲解稿
v3/                     早期诊断与合成数据方案
v4-v6/                  LoRA、过程数据、字段损失、Stage3 等历史冻结结果
v7/                     E11 语义自然化、关键词干预、metric v2
v8/configs/             E12 s42 与 seed123/2025 冻结训练配置
v8/data/e12/            E12 冻结数据（paired 与修正 control）、manifest/checksum
v8/reports/e12_eval/    主评测、收益分析、未见指令、协议审计、S1/S2 Schema 干预
v8/reports/e12_training/ 正式训练完整性报告
v8/reports/final_archive/ 最终归档与去重审计
v8/scripts/             E12 数据/训练/评测/审计/归档脚本
v8/tests/               E12 单元测试
```

不入库/上传：`data/`、`qwen/`、`output/`、`v*/runs/`（权重与运行输出）；原始 ChartQA/ChartQAPro 与 Qwen 权重需按各自许可获取。环境默认使用 `/mnt/hdd/lhy/env/chart_focus/bin/python`（Python 3.12、torch 2.8.0+cu128、transformers 4.57.6、peft、ms-swift）。

## 复现入口

```bash
# 冻结数据完整性检查
python v8/scripts/audit_e12_data.py
python v8/scripts/verify_e12_data_prep.py

# E12 正式训练（需充足 GPU 显存；fresh base，无 smoke 权重）
python v8/scripts/train_e12.py --arm paired  --phase full --allow-full-training --seed 42 --output-dir v8/runs/full_e12_paired_s42
python v8/scripts/train_e12.py --arm control --phase full --allow-full-training --seed 42 --output-dir v8/runs/full_e12_control_s42

# 核心评测 / 收益分析 / 协议审计 / Schema 干预
python v8/scripts/evaluate_e12.py
python v8/scripts/analyze_e12_structured_gains.py
python v8/scripts/audit_e12_output_protocol.py
python v8/scripts/evaluate_e12_heldout.py
python v8/scripts/evaluate_e12_schema.py
python v8/scripts/evaluate_e12_schema2.py

# 最终归档验证
python v8/scripts/verify_e12_eval.py
python -m unittest discover -s v8/tests -v
```

原始来源：ChartQA (https://github.com/vis-nlp/ChartQA)、ChartQAPro (https://github.com/vis-nlp/ChartQAPro)、Qwen3-VL-2B-Instruct (https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)。历史方案与细节见 `docs/` 与各版本 `reports/`。
