# 基于 Qwen3-VL 的图表数值推理与可验证过程监督研究

> 技术报告 / 实验消融与复现说明  
> 主模型：Qwen3-VL-2B-Instruct；方法：领域 LoRA + 可验证过程监督 + 字段级损失 + 输出模式解耦 + 协议干预  
> 所有数值来自仓库冻结报告；未提交模型权重，未访问全新盲测集。

## 1. 研究问题与主线

图表数值推理要求模型同时解决四类耦合问题：

1. **视觉实体/数值绑定**：从图中正确找到 category/series/value/unit，而不是只靠题面语言先验；
2. **任务规划**：判断是查表（lookup）还是计算（calculate），避免 lookup 题进行多余计算；
3. **可验证过程监督**：输出 Evidence / Expression / Answer，使中间过程可解析、可执行、可审计；
4. **输出协议泛化**：指令、措辞与标签模板变化时，仍保持同一输出模式与字段格式。

研究主线：

```text
视觉依赖诊断 → 合成过程监督数据 → 字段级损失 → 任务平衡
→ 语言捷径发现与因果干预 → 输出模式解耦 → 未见指令泛化 → 协议可靠性
```

项目最终形成 **E0 基座 → E4/E7 领域 LoRA → E9 过程数据基线 → E10-A 字段损失 → E11 语义自然化 → E12 配对指令/输出模式解耦 → S1/S2 Schema 干预** 的受控实验链。

## 2. 数据工程

### 2.1 数据分层与隔离

- **视觉依赖/错图/无图/Oracle Evidence 诊断**：验证模型是否真正使用图像与证据（早期阶段）。
- **合成过程监督数据**：由图表底层表格构造 lookup/calculate 题目及 `<evidence>`、`<expression>`、`<answer>` 过程监督；按 parent chart 隔离 train/eval，避免同图泄漏。
- **自然题**：保留 ChartQA 自然问题答案监督；E12 中保留 1,496 条自然辅助答案（与原 E10-A 的 1,500 条相比，去掉 4 条用于精确满足 3,448 行/432 步预算）。
- **评测隔离**：E12 选中 244 个唯一合成 parent charts，与关键词对照 75 个 parent charts 及 E11 评测 gold parent 集合重叠均为 0；但评测集本身为 seen development diagnostics，非全新盲测。
- **跨集合重复审计**：`gold_eval_1050` 去重后为 900 个唯一 `(image, question)`（H-full/H-lookup 与 Stage3 Original 有 150 条不同数据集标签的同题记录）；关键词 450 条问题文本唯一但复用 75 个 H-lookup parent charts；指令/Schema 的 2,400 条输出是重复测量，不是独立样本。详见 `v8/reports/final_archive/eval_dedup_audit.md`。

### 2.2 E12 等预算数据设计

| 项目 | E12_PAIRED | CONTROL_UNPAIRED（修正版） |
|---|---:|---:|
| 合成基础题 | 244（122 lookup + 122 calculate，244 个唯一父图） | 相同 244 |
| 措辞风格 | synth±series_keyword、natural±series_keyword（2×2） | 相同 4 风格 |
| 监督模式 | 每个基础题×风格均出现 Direct + Structured | 每基础题：2 风格 Direct-only + 补集 2 风格 Structured-only |
| 每基础题样本 | 4 Direct + 4 Structured（+4 keyword-present / 4 keyword-absent） | **4 Direct + 4 Structured**（均衡） |
| 合成行数 | 1,952 | 1,952 |
| 自然辅助行 | 1,496 | 1,496 |
| 总行数/预算 | 3,448 行，2 epochs，batch2×accum8，**432 optimizer steps** | 相同 |
| 赋值约束 | 同题同时看两种指令与目标 | 六种两两风格组合均衡随机（40/41 bases）；同题不上双模式 |
| 目标/token | Assistant Target 多重集完全一致；supervised target tokens **72,512** | 相同 |

修正后的 CONTROL 保证每道基础题两种监督都充分，排除了“对照组某题缺少 Structured/Direct 监督”的混淆。

## 3. 模型与训练

- 基座：Qwen3-VL-2B-Instruct，BF16、SDPA，冻结 ViT 与 aligner，LoRA r=16、alpha=32、dropout=0.05、target all-linear（fresh base、fresh LoRA；seed42；s42 正式训练与 smoke 不共享权重）。
- 优化：AdamW，lr=1e-4，cosine，warmup 5%，epoch=2，batch=2，grad accumulation=8（effective16），max_length=4096，**432 optimizer steps**，weights 不提交/不上传。
- 损失：`E10ALoss` 分段 weighted CE：`evidence 0.30 / expression 0.20 / answer 0.50`；evidence 字段权重 `unit=4.0, value_separator=3.0` 等；无 Plan loss。监督 token 为 assistant target；自然答案行保留 legacy prompt/answer-only。
- 数据顺序固定（`dataset_shuffle=false`、`train_dataloader_shuffle=false`），E12 两个实验组共享同一 position schedule。
- 训练完整性：两组 s42 各 8 个 checkpoint（54…432）；3,448 条 loss-stat 记录、无 NaN、无 Plan token；final train_loss 分别为 0.16974/0.16986，final step loss 0.1328/0.1355。seed123/2025 稳定性配置见 `v8/reports/e12_stability/`（共享 GPU 显存资源受限时记录排队状态，不伪造结果）。

## 4. 核心实验与消融总表

### 4.1 从基座到过程监督

| 实验/对比 | 关键指标 | 结果 | 结论 |
|---|---|---:|---|
| E0 → E9 领域 LoRA（ChartQA Clean Direct） | answer acc | 59.98% → 80.49%（+20.52pp） | 领域适配显著提升域内 Direct |
| E0 → E9（ChartQAPro Holdout Direct，已看） | answer acc | 21.46% → 19.90%（CI [-4.52,+1.43]） | 无外部迁移证据 |
| E0 → E9（ChartQA Clean Structured Exec） | exec acc | 53.95% → 19.22% | 通用微调不自动带来可验证过程能力 |
| E9 → E10-A（dev300 P2 Structured Answer） | answer acc | 16.00% → 49.33%（+33.33pp） | 过程监督显著改善结构化输出 |
| E9 → E10-A（H-lookup P2 Structured Answer） | answer acc | 18.67% → 92.67%（+74pp） | 查表结构化监督收益最大 |
| E10-A（Stage3 Original / Paraphrase）过程覆盖 | parseable process | 92.67% → 34.00% | 语义改写导致过程监督崩溃 |
| E11 语义自然化（Stage3 Paraphrase） | parseable process | 34.00% → 36.67% | 仅数据自然化不足以解决改写泛化 |
| E11 自然化（Stage3 Original） | parseable process | 92.67% → 97.33% | 原始模板下略有提升 |

### 4.2 语言捷径与最小因果干预（v7）

| 实验 | 条件 | 结果 |
|---|---|---:|
| 2×2 keyword/style（E11） | A synthetic+kw / B synthetic−kw / C natural−kw / D natural+kw | 96.00% / 1.33% / 12.00% / 96.00% |
| minimal deletion（仅删 `series`，E10-A） | A→A_minus | 97.33% → 14.67%（-82.67pp，p=4.34e-19） |
| minimal deletion（E11） | A→A_minus | 96.00% → 4.00%（-92.00pp，p=3.39e-21） |
| minimal deletion（E11） | D→D_minus | 96.00% → 8.00%（-88.00pp，p=2.71e-20） |

解释边界：这是**输出模式/标签触发的语言捷径**，只说明行为对表面 token 敏感，**不说明模型内部没有推理**。

### 4.3 E12 输出模式解耦（seed42，等预算配对 vs 修正 CONTROL）

| 指标 | E12_PAIRED | E12_CONTROL | 结论 |
|---|---:|---:|---|
| Direct 答案-only 合规（1050） | 100.00% | 100.00% | 指令可控 |
| Structured 过程覆盖（750） | 97.87% | 97.20% | 配对差异 +0.67pp ns |
| Stage3 Paraphrase Structured 过程覆盖 | 97.33% | 94.00% | +3.33pp CI[-0.67,+7.33] |
| Stage3 Paraphrase Structured Evidence F1 | 0.7400 | 0.7533 | 配对无显著优势 |
| Stage3 Paraphrase Structured Answer | 94.00% | 94.67% | 均≥92% |
| Stage3 Paraphrase Direct Answer | 85.33% | 83.33% | **均未达≥92%目标** |
| Keyword process gap（minimal） | 0.00pp | 0.00pp | 较 E11 Direct ~88–92pp 明显缓解 |
| Direct→Structured Answer 增益（750题） | 84.27%→94.13%（+9.87pp） | 83.07%→94.40%（+11.33pp） | 结构化输出显著提升算术准确率 |
| 输出 token 代价（Structured/Direct） | 52.0 vs 11.0（4.74×） | 51.9 vs 11.0（4.73×） | 过程输出有明确成本 |

按运算类型 Direct→Structured 增益（PAIRED/CONTROL）：average +22.32/+23.21pp，difference +15.79/+23.68pp，sum +13.16/+17.54pp，ratio +12.73/+9.09pp，lookup +0.67/+0.67pp。证据正确时答案准确率约 97.2%，证据错误时约 79.7%；表达式执行正确但模型最终答案错误 16/450 vs 15/450。

### 4.4 未见指令与 Schema 干预（S0/S1/S2）

4 条未见 Structured 指令，300 个固定哨兵题 ×2 模型（重复测量，按 parent chart 聚类）：

| 阶段 | 过程覆盖 PAIRED/CONTROL | Evidence F1 | 语义 PF | 答案准确率 | 严格外层标签 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| S0 未见自然语言指令 | 35.5% / 33.1% | 0.810 / 0.801 | 28.0% / 26.9% | 35.1% / 33.4% | 36.0% / 33.7% | 严重指令模板依赖 |
| S1 外层标签 Schema | 10.7% / 9.6% | 0.089 / 0.085 | 7.8% / 7.7% | 93.8% / 96.3% | **100% / 100%** | 标签/答案恢复，证据字段绑定崩塌 |
| S2 完整字段 Schema | 50.3% / 48.2% | 0.469 / 0.418 | 32.0% / 29.6% | 85.3% / 86.3% | 96.0% / 93.8% | 部分恢复但全部探索目标未达标 |
| Canonical Structured | 98.7% / 97.0% | 0.810 / 0.813 | 75.0% / 76.0% | 96.7% / 97.0% | 100% / 100% | 训练标准指令参考 |

S2 结构缺陷审计：lookup 非空表达式 PAIRED 367/900（40.78%）、CONTROL 283/900（31.44%）；calculate 重复 `<evidence>` 47/300（15.67%）、69/300（23.00%）；未声明变量引用（严格 AST）90/300、78/300（原始文本回退 120/300、91/300）。这些缺陷说明仅增加推理期格式文本无法替代对多指令模板的监督。

### 4.5 评分器修正（不是模型收益）

- Metric v2 语义过程恢复 39 例 ratio 变量交换对齐：E10-A Original 63.33→71.33%、Paraphrase 18.67→24.67%；E10-B Original 66.00→75.33%、Paraphrase 15.33→18.00%。这是**评分规则修正**，不是模型能力变化。
- 评分补充区分：严格证据链执行 vs 表达式实例数值能力：S1 为 19.33/23.33% vs 58.00/65.33%；S2 为 33.00/36.67% vs 36.00/37.33%；执行器结果从未计入模型答案准确率。

## 5. 局限与结论

1. **未见 Structured 指令泛化是主要未解决问题**：S0/S1/S2 过程覆盖均远低于 canonical；S2 5 项探索目标全部未达（外层标签 96.0/93.8% 略低于 98%，过程 50.3/48.2%，Evidence F1 0.469/0.418，语义 PF 32.0/29.6%，答案 85.3/86.3%）。
2. **配对监督不带来显著增益**：E12_PAIRED vs 修正 CONTROL 在模式切换、关键词 gap、Evidence F1 与答案准确率上均无显著优势；提升主要来自指令条件化监督与输出模式覆盖。
3. **自然化 Direct 答案准确率未达标**：85.33/83.33% < 92%；Structured 模式在同一题上更高（94.0/94.67%）。
4. **评测均为 seen diagnostic**，无全新盲测；无 human-gold 审查自动化声明；无模型权重上传。
5. **E12 等预算代价**：唯一合成父题从 E10-A 的 974 降到 244，泛化范围受限。
6. **不声称内部推理**：所有结论均为可观察输出行为与过程正确性，不能由生成标签推断内部认知。

## 6. 复现入口

- E12 数据冻结：`v8/data/e12/`（manifest_freeze.json，schema v2；E12_PAIRED 与 v1 字节一致）。
- 训练：`v8/scripts/train_e12.py --arm {paired|control} --phase full --allow-full-training --seed 42 --output-dir v8/runs/full_e12_{arm}_s42`。
- 评测：`v8/scripts/evaluate_e12.py`、`evaluate_e12_heldout.py`、`evaluate_e12_schema.py`、`evaluate_e12_schema2.py`、`audit_e12_output_protocol.py`、`audit_e12_s2_structural_defects.py`。
- 归档：`v8/reports/final_archive/final_results_archive.md`、`eval_dedup_audit.md`、`v8/reports/e12_eval/scoring_supplement.md`。
- 多随机种子：`v8/configs/e12_{paired,control}_s{123,2025}.json`；`v8/reports/e12_stability/` 记录执行状态；不伪报未完成结果。
