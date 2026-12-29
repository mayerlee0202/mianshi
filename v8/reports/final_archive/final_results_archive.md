# 最终结果归档（Stage 2）

**项目：基于 Qwen3-VL 的图表数值推理与可验证过程监督研究**  
**归档范围：** 统一评分口径、跨集合去重审计、分阶段收益拆分、已知泛化局限；不启动新训练方案（多随机种子稳定性按独立阶段记录）。  
**边界：** 所有评测集均为已查看/开发诊断集；未访问 Clean/Final 盲测或 ChartQAPro 全新 holdout。未提交/上传模型权重。

## 1. 去重与独立样本口径

见 `eval_dedup_audit.json` / `eval_dedup_audit.md`（脚本 `v8/scripts/build_final_eval_dedup_audit.py`）。

| 集合 | 原始记录 | 唯一 `(image, question)` | 唯一 parent chart | 关键重复关系 |
|---|---:|---:|---:|---|
| E11/E12 主评测 `gold_eval_1050` | 1,050 | **900** | 450 | H-full 与 Stage3 Original 重叠 75 条同题；H-lookup 与 Stage3 Original 重叠 75 条同题；共 150 条重复记录 |
| 主过程评测 process-750 | 750 | **600** | — | 同上 150 条重复 |
| 关键词对照 450（2x2 300 + minimal 150） | 450 | **450** | 75 | 问题文本唯一；75 个父图与 H-lookup 父图重合，不能视作独立父图样本 |
| 未见指令/S1/S2 sentinel | 每指令 300 | **300** | 150 | 4 条指令 × 2 模型 = 2,400 条输出是重复测量，不是 2,400 个独立样本 |

**冻结规则：** 原始逐数据集指标保留；聚合去重指标单独计算；所有显著性/置信区间按 `parent_chart_id` 聚类；重复指令/Schema 输出按重复测量处理；所有评测集明确标记为 **seen/development diagnostic**，ChartQA Clean/Official 与 ChartQAPro Holdout 也已在早期阶段查看，不宣称全新盲测。

## 2. 原始基座 → 领域 LoRA 微调收益（ChartQA 外部指标，早期阶段）

来源：`v5/reports/d6/d64/final_report.md`（E0 基座 vs E9-432 领域 LoRA/混合训练）。

| 指标 | E0 原基座 | E9-432 | 变化 |
|---|---:|---:|---:|
| ChartQA Clean Direct | 59.98% | **80.49%** | **+20.52pp** |
| ChartQA Official Direct | 59.92% | 80.44% | +20.52pp |
| ChartQAPro Holdout Direct（已看，非新盲测） | 21.46% | 19.90% | -1.56pp（95% CI [-4.52,+1.43]） |
| ChartQA Clean Structured Execution | 53.95% | 19.22% | -34.72pp（结构化协议未经专门监督时严重下降） |

**解读：** 领域 LoRA 能显著提升 Direct 域内 ChartQA，但不自动迁移到外部图表问答，也不会自动获得可验证 Structured 输出能力。

## 3. 过程监督本身收益（E10/E11 阶段）

来源：`v6/reports/e10_stage1_eval/evaluation_report.md`、`v6/reports/metric_v2/metric_audit_report.md`、`v7/reports/e11_eval/evaluation_report.md`。

### 3.1 E9 → E10-A 的结构化过程收益

| 数据集 | 指标 | E9 | E10-A | 变化 |
|---|---|---:|---:|---:|
| dev300 | Direct Answer Acc | 76.00% | 77.67% | +1.67pp |
| dev300 | P2 Structured Answer Acc | 16.00% | **49.33%** | **+33.33pp** |
| H-lookup | P2 Structured Answer Acc | 18.67% | **92.67%** | **+74.00pp** |
| H-full | P2 Structured Answer Acc | 92.00% | 91.33% | -0.67pp |
| Stage3 Original | parseable process / Evidence F1 | — | **92.67% / 0.8400** | E10-A 正常过程监督 |
| Stage3 Paraphrase | parseable process / Evidence F1 | — | **34.00% / 0.2467** | 自然化改写后崩溃 |

- E10-B（加入显式 Plan 目标的兼容变体）在 dev300 P2 仅 37.67%（低于 E10-A 49.33%），说明增加 Plan 目标并未解决问题，当前主线保留 E10-A 的无 Plan Evidence/Expression/Answer 监督。
- E11 仅对部分合成题做语义自然化：Stage3 Original parseable 92.67%→97.33%，但 Paraphrase 34.00%→36.67%、Evidence F1 24.67→25.67（不显著），未解决改写泛化。

### 3.2 语言捷径与最小干预（v7）

- 2×2 keyword/style 实验（E10-A/E11，75 lookup parents × 4 variants × 2 models）显示 `the ... series` 语言标记控制 Structured 标签输出；E11 在 A vs B 差距 94.67pp、D vs C 84pp。
- minimal keyword deletion 实验：仅删除单词 `series`（保留 `the` 与其余词序）：E10-A A→A_minus 97.33%→14.67%（-82.67pp，p=4.34e-19），E11 A→A_minus 96.00%→4.00%（-92pp，p=3.39e-21）；自然化 D→D_minus 也大幅下降。该现象是输出模式/语言捷径行为，不声称“模型内部不推理”。

## 4. 输出模式解耦收益（E12，seed42）

来源：`v8/reports/e12_eval/evaluation_report.md`、`gain_analysis/gain_analysis_report.md`、`v8/reports/e12_training/training_report.md`。

### 4.1 方法

- E12_PAIRED：244 个合成父题 × 4 种措辞风格 × 2 种指令（Direct 只答 / Structured Evidence+Expression+Answer）= 1,952 条合成监督 + 1,496 条自然辅助答案 = **3,448 行**；432 optimizer steps（与 E10-A/E11 完全同预算）。
- 修正 CONTROL_UNPAIRED：每道基础题严格 4 Direct / 4 Structured、4 keyword-present / 4 keyword-absent；六种两两风格组合均衡随机（40/41 bases）；与 E12 的 Assistant Target 多重集合和 supervised target tokens **72,512** 完全一致。
- 两者 fresh Qwen3-VL-2B + fresh LoRA，seed42，432步。

### 4.2 主要结果

| 指标 | E12_PAIRED | E12_CONTROL | 说明 |
|---|---:|---:|---|
| Direct answer-only compliance（1050） | **100.00%** | **100.00%** | 指令模式高度可控 |
| Structured process coverage（750） | **97.87%** | 97.20% | 配对差异 +0.67pp，p=0.359 |
| Structured process coverage（Stage3 Paraphrase） | **97.33%** | 94.00% | +3.33pp，CI [-0.67,+7.33]p=0.180 |
| Stage3 Paraphrase Evidence F1 | 0.7400 | 0.7533 | 配对无显著优势 |
| Stage3 Paraphrase Structured Answer | 94.00% | 94.67% | 接近；比 Direct 高 |
| Stage3 Paraphrase Direct Answer | 85.33% | 83.33% | **均未达到用户目标 ≥92%** |
| dev300 Direct Answer | 77.67% | 76.33% | 均≥76%，配对+1.33pp ns |
| Keyword structured coverage gap（minimal） | **0.00pp** | **0.00pp** | 历史 E11 Direct gap 约 88–92pp，明显缓解 |
| 每组探索目标达标 | 7/8 | 7/8 | 自然化 Direct 答案准确率未达标 |

Direct→Structured 逐题收益（同一 750 过程题）：PAIRED 84.27%→94.13%（**+9.87pp**；86题转对/12题转错）；CONTROL 83.07%→94.40%（**+11.33pp**；101题转对/16题转错）。按运算：average +22.32/+23.21pp，difference +15.79/+23.68pp，sum +13.16/+17.54pp，ratio +12.73/+9.09pp，lookup +0.67pp。Structured 平均输出 52.0 tokens vs Direct 11.0（4.74x），延迟约 2.1s vs 0.5s（共享 GPU 并发，延迟仅近似）。Structured 下证据正确→答案准确率 97.2%，证据错误→79.7%；表达式执行正确但模型答案错误 16/450（PAIRED）vs 15/450（CONTROL）。

**因果结论：** 配对监督本身相对修正的等预算 CONTROL **无显著优势**；模式切换与关键词鲁棒性提升来自指令条件化输出监督；不能据此声称内部推理能力提升。

## 5. 未见指令泛化与 Schema 干预（S0/S1/S2）

来源：`v8/reports/e12_eval/heldout/heldout_report.md`、`protocol_audit/output_protocol_audit_report.md`、`schema_intervention/schema_intervention_report.md`、`schema2_intervention/schema2_report.md`、`schema2_intervention/s2_structural_defects_report.md`、`v8/reports/e12_eval/scoring_supplement.md`。

| 阶段 | Structured 过程覆盖（PAIRED/CONTROL） | Evidence F1 | 语义过程正确率 | 答案准确率 | 外层标签合规 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| S0 未见指令 | 35.50% / 33.08% | 0.810 / 0.801 | 28.0% / 26.9% | 35.1% / 33.4% | 36.0% / 33.7% | 严重模板依赖 |
| S1 外层标签 Schema | 10.67% / 9.58% | 0.089 / 0.085 | 7.75% / 7.67% | 93.75% / 96.25% | **100% / 100%** | 标签/答案恢复，但证据格式绑定崩塌 |
| S2 完整字段 Schema | 50.33% / 48.17% | 0.469 / 0.418 | 32.0% / 29.6% | 85.33% / 86.33% | 96.0% / 93.8% | 较 S0/S1 部分恢复，但全部探索目标未达标 |
| Canonical Structured | 98.67% / 97.00% | 0.810 / 0.813 | 75.0% / 76.0% | 96.67% / 97.0% | 100% / 100% | 训练时标准指令参考 |

- **Direct 未见指令泛化通过**：4 条未见 Direct 指令均保持 100% 答案-only 合规，准确率波动 ≤1.33pp；**Structured 未见指令泛化失败**：S0 最差指令过程覆盖 0.33%/0.00%，S2 仍未达到 90% 过程覆盖/70% Evidence F1/60% 语义正确率/90% 答案准确率五项目标。
- **S2 结构缺陷**（原输出审计）：查表非空表达式 PAIRED 367/900=40.78%、CONTROL 283/900=31.44%；算术重复 `<evidence>` 标签 47/300=15.67%、69/300=23.00%；表达式引用未声明变量（严格 AST）90/300、78/300（原始文本回退 120/300、91/300，与用户审计 112/91 的差异主要来自 malformed expression 解析方式）；部分与字段格式错误重叠。
- **评分补充：** S1 严格证据约束执行 19.33%/23.33% vs 表达式实例数值正确 58.00%/65.33%；证据解析失败但纯数值算式正确 116/126（用户原审计 115/125，1 条容差/口径差异）；最终答案 85.67%/89.33%。执行器结果从未计为模型自己生成的正确答案；Gold 不用于选择兼容标签字段。
- **定位：** 视觉证据/实体匹配错误仍存在（部分改善）；任务规划/查表过度计算在标准指令下改善；**未见指令下的输出字段绑定与协议泛化是尚未解决的主要瓶颈**。仅增加推理期格式声明不足，项目将其作为主要研究局限保留。

## 6. 评分器修正带来的指标变化

- Metric v2 语义过程校正（`v7/reports/metric_v2/metric_audit_report.md`）：原 `process_fidelity` → `semantic_process_fidelity`：E10-A original 63.33→71.33（+8.00pp），paraphrase 18.67→24.67（+6.00pp）；E10-B original 66.00→75.33（+9.33pp），paraphrase 15.33→18.00（+2.67pp）。共 39 个语义恢复案例（ratio 变量交换对齐），属于**评分规则修正而非模型能力提升**；原始输出未改变。
- E10 评测修正（`v6/reports/e10_eval_v2_fix_report.md`）：dev_300 主 Plan 分母修正为 lookup+arithmetic 132（非 150）；`valid_empty/valid_arithmetic/valid_single_variable/missing/invalid` 状态严格区分；缺失表达式不自动判为 lookup；Plan 选项卡与 expression-derived 决策分开报告（仅诊断，不混加）。
- E12 补充评分明确区分：Strict Accuracy（显式标准标签且答案对）、Recoverable Answer Accuracy（固定兼容标签，Gold 不参与选字段）、Strict-chain Executable Accuracy（模型证据+表达式完整可执行）与 Expression Instance Numeric Accuracy（纯数值表达式可执行，不要求证据解析）；执行器结果单独报告。

## 7. 未解决的泛化问题与结论边界

1. Structured 模式在未见指令模板下严重退化（S0/S1/S2 均未达 S2 探索目标）；提示词约束不能替代多指令训练。
2. 自然化 Direct 答案准确率仍低于 92% 目标（85.33%/83.33%）；Structured 答案较高但依赖标准指令。
3. 配对监督在等预算修正 CONTROL 上无显著增益；关键词差距消失是模式监督/提示的结果。
4. 244 个唯一合成父题（vs E10-A 974）是等预算十字交叉的代价，泛化范围有限。
5. 所有评测集均为 seen diagnostic；无全新盲测，无人类金标标注，无模型权重上传。
6. 多随机种子稳定性实验：见 `v8/reports/e12_stability/`（seed123/2025 配置已冻结；训练因共享 GPU 显存资源排队/状态在此记录，不伪造未完成结果）。

**归档结论：** 项目形成了从视觉依赖诊断→结构化过程监督→字段级损失→任务平衡→语言捷径因果干预→输出模式解耦→未见指令与协议可靠性的完整研究闭环；核心方法收益与未解决局限均可复现，适合作为硕士/实习项目的最终归档与面试材料。
