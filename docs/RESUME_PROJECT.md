# 简历项目描述

## 中文主版本

**基于 Qwen3-VL 的图表数值推理与可验证过程监督研究**  
*多模态后训练 / 可验证推理 / 受控消融*

- 构建 Qwen3-VL-2B 图表数值推理评测与过程监督链路：冻结跨集合隔离协议，统一 Evidence/Expression/Answer 字段评分与表达式语义/实例验证，支持 lookup/calculate 任务分层和 parent-chart 聚类统计。
- 设计并实现字段级加权损失（Evidence 0.30 / Expression 0.20 / Answer 0.50，并细化 unit/value/separator 权重）与任务平衡过程数据；在等预算下使 H-lookup P2 结构化答案准确率从 18.7% 提升至 92.7%，dev300 从 16.0% 提升至 49.3%。
- 通过 2×2 关键词/风格实验与最小单词删除干预，定位 `series` 等表面 token 诱发的输出模式捷径：E11 仅删除 `series` 使 process coverage 从 96% 降至 4%（p=3.4e-21），并明确将其解释为输出行为而非内部推理结论。
- 设计 E12 配对指令监督与修正的等预算对照（每组 3,448 行/432 步，每题 4 Direct/4 Structured，target 多重集与 72,512 supervised tokens 完全一致）；实现 Direct 100% answer-only 合规、Structured 97.9%/97.2% 过程覆盖、关键词 gap 降至 0pp，并在 750 题上使答案准确率从 84.3%/83.1% 提升至 94.1%/94.4%。
- 发现并系统审计未见指令泛化瓶颈：4 条未见 Structured 指令下 S0/S1/S2 过程覆盖仅 35.5%/10.7%/50.3%，且 S2 出现 lookup 非空表达式（40.8%）、重复 Evidence 标签（15.7%）与未声明变量引用；形成清晰研究局限与后续监督方向。

## 一句话版

基于 Qwen3-VL 构建可验证图表数值推理流程，完成字段级过程监督、语言捷径因果审计、输出模式解耦与等预算对照，并用未见指令/Schema 干预定位结构化输出泛化边界。

## 英文版

**Verifiable Process Supervision for Chart Numerical Reasoning with Qwen3-VL**  
*Multimodal post-training · verifiable reasoning · controlled ablations*

- Built a frozen chart reasoning evaluation pipeline with field-level Evidence/Expression/Answer supervision, semantic/instance expression checking, task-stratified metrics, and parent-chart cluster-aware statistics.
- Designed field-weighted process loss and balanced synthetic supervision, improving structured answer accuracy on H-lookup from 18.7% to 92.7% and dev300 from 16.0% to 49.3% under matched budgets.
- Identified a surface-token shortcut via 2×2 keyword/style controls and minimal single-word deletion: deleting only “series” reduced process coverage from 96% to 4% (p=3.4e-21), framed as output-mode behavior rather than an internal-reasoning claim.
- Designed paired instruction-mode supervision with a corrected equal-budget unpaired control (3,448 rows / 432 optimizer steps, identical target multisets and 72,512 supervised target tokens); achieved 100% answer-only compliance, ~97% structured process coverage, zero keyword coverage gap, and +9.9/+11.3pp structured answer gains.
- Quantified unseen-instruction brittleness (S0/S1/S2 structured process coverage 35.5%/10.7%/50.3%) and exposed concrete protocol defects (non-empty lookup expressions, duplicate evidence tags, undeclared variables), yielding an honest research-limitation conclusion.
