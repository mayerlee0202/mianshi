# ChartFocus v4｜视觉证据监督能否超过提示词基线

2026-12-13 · Qwen3-VL-2B-Instruct · 单卡 RTX 5880 Ada 48GB · [v3 历史设计与数据审计](./chart_focus_project_plan_v3.md)

**当前起点**　G1 已完成首轮，2,000 条合成题已生成，平衡自然题池已就绪。现在先做 100 条盲审、三组训练试跑和提示词基线。审核通过再正式训练。无需重建父图池或重复整轮诊断。

**本轮要交付的结论**　面对同一批图片和问题，在相同输出要求下，E6 比 E5 能否更准确地绑定实体与数值？加入算式的 E7 是否值得额外的 Token？最佳训练方案与不训练、只改提示词相比，在自然题上能多答对多少题、每题多花多少时间？

本文是执行手册。已有数字来自本轮服务器实验汇总。命令假设在 Linux 项目根目录执行。当前工作区没有服务器脚本、逐题文件和权重，尚未运行下述训练。已知路径直接列出；其余路径是建议新增的输出或待映射的输入。每个阶段都给出完成条件。

## 1. 先锁定假设和比较方式

### 1.1 为什么加入提示词基线

以下均为 37 道已核验算术题，G1 只有一个种子。每题约占 2.70 个百分点。

| 模型 | 直接回答 | 自生成证据 | 自生成证据和算式 | 提供正确证据 | 再提供正确算式 |
|---|---:|---:|---:|---:|---:|
| E0 | 20/37 | 28/37 | 29/37 | 31/37 | 33/37 |
| E4L600 | 22/37 | 26/37 | 25/37 | 29/37 | 27/37 |

E0 仅改变输出要求就净增 9 题。后续如果只与 E0 直接回答比较，容易把提示收益算成训练收益。自生成算式相对自生成证据，两个模型分别净增、净减 1 题。保留 E7 检验算式监督，不预设它有效或无效。提供正确证据与算式的条件含额外信息，只用于诊断。

干扰曲线不单调，暂停扩充干扰实验。错误证据条件的分数下降不足以说明模型跟随了错误数值。若现有记录含错误算式结果，可统计原图答对、错误提示答案与标准答案可区分的题中，有多少改答为该错误答案，附分母。无需为此推迟训练。

### 1.2 开跑前写入 v4/protocol.md 的判断规则

| 问题 | 固定比较 | 主读数 |
|---|---|---|
| 证据训练能否迁移到自然短回答 | E6−E5，均用 P0，固定第 250 步 | Clean Human 准确率差，主要比较 |
| 模型是否更会选操作数 | E6−E5，均用 P1 | H-full 未见模板证据 F1、整题绑定正确率 |
| 算式监督有何增量 | E7−E6，分别在 P0 和 P2 下比较 | 正确率、表达式语义正确率、输出成本 |
| 训练是否值得 | 验证集选出的训练方案与验证集选出的 E0 提示分别冻结 | 相同自然题上的准确率、平均输出 Token、延迟 P50/P95 |
| 能否保持实际问答能力 | 最佳过程 Mix 与 E5-Mix 同提示比较，另对照 E4L600 | Clean Human、Overall、Augmented、外部留出分数 |

沿用 v3 的 2 pp 实际意义门槛，适用于 E6−E5 的主要比较。1,234 题上净增 25 题才达到。区间跨零即写明方向不确定。训练成本与统计功效分开报告。新增一个可选效率判断，事前约定容许下降 1 pp，若配对差值 95% 区间下界高于 −1 pp 且实测延迟更低，才称“在约定容差内更快”。否则只陈述观测差值。该容差是本版建议，运行前锁定。

## 2. 第一天｜建运行目录、核对数据并盲审

### 2.1 在服务器确认输入

从包含 v3 和 output 的目录运行。下面只检查文件与结构，不调用 GPU。若环境为 Conda 前缀，也可直接使用这里的环境可执行文件。

```bash
export PATH="/mnt/hdd/lhy/env/chart_focus/bin:$PATH"
mkdir -p v4/{manifests,audit,data,prompts,runs,predictions,reports,logs}
python -m pip freeze > v4/manifests/packages.txt
nvidia-smi > v4/manifests/gpu.txt
find v3 output/e4_large_lora -type f \( -name 'gate_G0.json' -o -name 'audit_100.csv' -o -name 'args.json' -o -iname '*g1*' -o -iname '*h_full*' -o -iname '*selection*' \) > v4/manifests/discovery.txt
python - <<'PY'
import json, hashlib
from pathlib import Path
files = [('v3/data/synthesis_2000/synthesis_2000.jsonl',2000),
         ('v3/manifests/n_balanced_questions.jsonl',1500)]
out = {}
for name, expected in files:
    p = Path(name)
    rows = [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if len(rows) != expected:
        raise ValueError((name, len(rows), expected))
    out[name] = dict(n=len(rows), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                     keys=sorted(rows[0]))
ckpt = Path('output/e4_large_lora/checkpoint-600')
if not ckpt.is_dir():
    raise FileNotFoundError(ckpt)
report = json.dumps(out, indent=2, ensure_ascii=False)
print(report)
Path('v4/manifests/inputs.json').write_text(report, encoding='utf-8')
PY
```

从原 G1 脚本、E4 启动命令和实际清单找出基座目录、图片根目录、图像处理参数、评分器、G1 三套提示及解码配置。将真实路径、哈希、源码版本、模板和运行参数写入 `v4/manifests/run_config.json`。上面的检查仅验证行数、首行键名与目录存在，仍须做下一步的逐行检查。

### 2.2 逐行检查与冻结

按实际字段编写一次映射，将每题规范为下表字段，保留原始行号。缺字段时查原清单，禁止根据行序猜测图片或证据。后续训练导出、评测和报表都按 ID 关联。

| 字段 | 处理方式 |
|---|---|
| sample_id、parent_chart_id、image_path | 题号唯一，父图可重复；检查图片可解码，记录图片和原表哈希 |
| question、answer、answer_unit | 显示精度与原图一致；比值无量纲，百分比与百分点单列 |
| evidence、expression、operation | 每项证据含变量、系列、类别、显示值、单位、原单元 ID；表达式只引用已绑定变量 |
| source、chart_type、template_family | 保留自然/合成来源；记录模板族，不用问题字符串全局去重 |
| pair_id、template_split、h_clean_eligible | H 专用，核验两版共用同图、同操作数及顺序、同答案，只改问法 |

| 集合 | 预期值 | 运行前必须检查 |
|---|---|---|
| S 实际训练 | 候选池 1,300 张，实际 1,000 张 × 2 题 | 2,000 个唯一题号；差/比/和/均为 600/400/500/500，柱/线/饼题数 1,798/164/38 |
| N_balanced | 955 张、1,500 题，Human 与 Augmented 各 750 | 用于 Mix，保持原 N_original 不变。S、N、H 三池按父图、图像和原表检查交集，均应为空 |
| H-full | 150 张、300 题，柱/线/饼 130/10/10 | 150 对，每对已见和未见模板各一题。E0、E5～E7 及合格 Mix 参加。E4L600 禁入 |
| H-clean | 143 张、286 题，柱/线/饼 130/10/3 | 用 h_clean_eligible 筛出完整题对，排除与 E4 重叠的 7 张饼图。E4 只推理这 286 题，其他模型从 H-full 筛同题重算 |
| dev_300、val_selection | 各 300 张唯一图，Human 各 150 | 前者诊断，后者唯一选模。核验彼此及与训练池的隔离 |
| Clean、Official、ChartQAPro Holdout | 2,471、2,500、300 题 | 方法锁定后使用。保留 Official 与 Clean 的题号映射，外部集保留原始多轮结构 |

导出 `v4/manifests/split_audit.json`，逐项保存期望值、实际值、缺失项、冲突 ID 和通过状态。若 H 只有父图清单，先按冻结的两族模板生成配对题，核对未见族及近义改写未进入 S。任何训练评测冲突、丢题或模板泄漏先修清单，不能静默跳过。H-clean 为补充子集，不算独立重复验证。

### 2.3 补足 G0 盲审

现有 100/100 是自动审计，人工仅 10/10。首先对 2,000 行重跑现有验证器，检查单元回查、显示精度、除零、单位、重复及答案一致性。保留标签前导标点、零差值、无量纲比值和子串误判的回归用例。

1. 固定随机种子 42，按题号排序后分运算无放回抽取差值 30、比值 20、求和 25、平均 25，尽量每张父图只抽 1 题。此前 10 条若已见标准答案，不计入盲审。记录抽样冲突及替换顺序。
2. 将图片、题号和问题导出为盲审页，隐藏原表、模型预测和参考答案。审核人独立填写所需实体、数值、单位、运算及答案。抽中折线或饼图不足 10 张时各补至 10 张，补查结果单列。
3. 对照标签标记 `readable, entity_ok, unit_ok, operation_ok, answer_ok, reason`。五项全对记一次通过。题目歧义、只能靠隐藏小数解答、同名系列无法定位都算失败。
4. 100 条主样本至少 95 条全通过，且无未修复的系统性错误，才启动正式训练。发现问题按同一生成规则扫描全池，从 S 内补齐、重验并更新数据哈希；规则变更后重新抽查受影响类型。保存 `v4/audit/blind_review.csv` 和修复前后计数。95% 是放行条件，不声称全库准确率已达 95%。

## 3. 第一天至第二天｜冻结提示与推理代码

### 3.1 三种输出要求

首先复用 G1 的原始提示，在 37 题上确认输出。以下为 v4 统一格式候选。若与 G1 不同，命名为新版本并重跑基线，不能直接沿用旧分数。问题全文原样替换 `{question}`，图像放在用户消息最前；模型不接收表格、正确证据、运算类别或答案。

```text
P0
{question}
Return only <answer>the final answer</answer>.

P1
{question}
List only the chart values needed to answer the question.
Use <evidence>a=series,category,value,unit; b=...</evidence><answer>the final answer</answer>.
Use as many entries as necessary. Use an empty evidence tag if none applies.

P2
{question}
List only the chart values needed. Use their variable names in the calculation.
Use <evidence>a=series,category,value,unit; b=...</evidence><expression>calculation</expression><answer>the final answer</answer>.
Use as many entries as necessary. Leave the expression empty if no calculation is needed.
```

字段内出现逗号或分号时按统一转义规则处理。若 G1 已有稳定解析器，优先沿用其格式并同步变更训练目标。三套文本各存一个文件，写入 SHA256。预先构造 12 个解析用例，覆盖三种格式、负数、小数、百分数、缺单位、无量纲比值、含逗号标签、空算式、重复答案标签与截断。

### 3.2 固定解码和计时

- 复用 E0 的模型版本、processor、图像像素上限和聊天模板。单卡、batch 1、BF16、eval 模式，关闭梯度和采样，统一 max_new_tokens=512，使用同一停止标记。若历史不同，以本轮重跑为准。
- 每轮先在固定开发样本上预热 10 次，排除加载和预热。使用同一题序，禁用跨题答案缓存。端到端计时从读取图片开始至答案解析完成；生成前后 GPU 同步，另记纯生成时间。只统计新生成 Token，报告均值、P50、P95、截断率。
- 每题即写一行，主键为集合、题号、模型、种子、步骤、提示版本。保存原始输出、解析字段、评分、Token 数、两种耗时、错误类别、配置哈希。恢复时仅跳过同配置已完成题，运行异常重试并记录，模型格式失败不得反复生成挑选结果。

### 3.3 先跑什么

先以 12 道开发题检查三种提示能完整走通，再对 E0 和 E4L600 分别跑 dev_300 × P0/P1/P2，共 1,800 次。另在 val_selection 上跑同样六组，用于后续固定提示。已核验 37 题若与开发题完全重合且配置相同，直接按 ID 提取。历史 165～184 Token 只适用于 E0 的 I3/I4 证据提示，不能当作 P0 的成本。

**不要提前按 H-full 结果调整数据。** 可先缓存冻结提示后的 E0 H-full、E4L600 H-clean 预测，全部训练设计冻结后再统一评分。若需要调试，用 S 中单独标记的样例，绝不把调试分数写进结果表。

## 4. 第二天｜制作三份严格配对的 SFT 输入

### 4.1 唯一变化是 assistant 目标

基于实际字段编写 `v4/export_sft.py`。按 sample_id 排序，逐行读取同一份 S。训练时三个模型的 user 消息完全一致，使用中性指令 `<image>\n{question}\nAnswer the question using the chart.`。不在 E6/E7 输入中透露答案、正确运算或期望的证据条数。P0/P1/P2 是推理干预，不能混入这组三臂训练差异。

以下示例中单位为 million USD，差值为 30。图片路径用服务器绝对路径替换。每条记录写为一行 UTF-8 JSON。

```json
{"images":["/absolute/path/chart.png"],"messages":[{"role":"user","content":"<image>\nHow much higher was the US value in 2020 than the China value in 2021?\nAnswer the question using the chart."},{"role":"assistant","content":"<evidence>a=US,2020,180,million USD; b=China,2021,150,million USD</evidence><expression>a-b</expression><answer>30 million USD</answer>"}]}
```

| 文件 | 从同一结构化记录拼接的 assistant 内容 |
|---|---|
| v4/data/E5.jsonl | 只写 answer 标签 |
| v4/data/E6.jsonl | evidence 后接 answer |
| v4/data/E7.jsonl | evidence 后接 expression，再接 answer |

实现时先按图表原有行列顺序排列证据，再生成变量映射和表达式。不能为有向减法总把被减数排第一。保留真实单位、显示精度和原始答案。比值的结果可无单位，输入操作数仍保留各自单位。输出旁表 `v4/data/order.jsonl`，保存行号、题号、父图、题型、来源、原始标签可用性和证据单元 ID。

**导出后检查**　逐行比较三组图片、user 内容和 answer 文本必须相同；E6 与 E7 的 evidence 必须相同。解析 E7 的变量，用白名单四则运算、括号、绝对值与平均函数独立执行，拒绝未知函数、未定义变量和任意代码。核验结果与答案、方向、单位、四舍五入要求一致。三组均为 2,000 行。另从同一批审核通过样本中按 30/20/25/25 选择 100 条，写成 E5_smoke、E6_smoke、E7_smoke 三份 JSONL。

### 4.2 试跑与正式训练命令

沿用 E4L600 的本地基座与图像处理配置，三组均从原始 Qwen3-VL-2B-Instruct 初始化，禁止加载 E4 的 LoRA。下方是 Bash 启动模板，依赖上一步导出的文件。先确认环境里的 ms-swift 4.6.2 参数名，尤其是 tuner_type、冻结项及图像限制。若与 E4 实际命令不同，沿用本机成功的同义参数并把最终命令归档。参考 [ms-swift 4.x 参数文档](https://swift.readthedocs.io/en/v4.0/Instruction/Command-line-parameters.html)。

```bash
export PATH="/mnt/hdd/lhy/env/chart_focus/bin:$PATH"
swift sft --help > v4/manifests/swift_sft_help.txt
export MODEL_DIR='/替换为E4使用的本地基座目录'
```

将下段保存为 `v4/train_one.sh`。每次调用只跑一组。若原任务有 MAX_PIXELS 等环境变量，先按 E4 实际取值导出并记录；不要凭显存大小修改单组的图像预算。

```bash
#!/usr/bin/env bash
set -euo pipefail
arm=${1:?E5/E6/E7}
seed=${2:?seed}
phase=${3:?smoke/full/mix}
case "$arm" in E5|E6|E7) ;; *) exit 2 ;; esac
case "$phase" in
  smoke) file="v4/data/${arm}_smoke.jsonl"; n=100; epochs=1; save=5 ;;
  full)  file="v4/data/${arm}.jsonl"; n=2000; epochs=2; save=25 ;;
  mix)   file="v4/data/${arm}_mix.jsonl"; n=3500; epochs=1; save=25 ;;
  *) exit 2 ;;
esac
test -f "${MODEL_DIR:?set MODEL_DIR}/config.json"
test "$(awk 'NF{n++} END{print n+0}' "$file")" -eq "$n"
run="v4/runs/${phase}_${arm}_s${seed}"
mkdir "$run"
sha256sum "$file" > "$run/input.sha256"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift sft \
  --model "$MODEL_DIR" --dataset "$file" --split_dataset_ratio 0 \
  --tuner_type lora --target_modules all-linear \
  --freeze_vit true --freeze_aligner true --freeze_llm false \
  --lora_rank 16 --lora_alpha 32 --torch_dtype bfloat16 \
  --learning_rate 1e-4 --num_train_epochs "$epochs" \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
  --gradient_checkpointing true --max_length 4096 \
  --seed "$seed" --data_seed "$seed" --logging_steps 5 \
  --save_strategy steps --save_steps "$save" --output_dir "$run" \
  2>&1 | tee "$run/train.log"
```

先检查保存策略不会删除第 125 步等历史权重。若本机默认保留数不足，在命令中显式加上本机支持的 `--save_total_limit 12`。每组单独目录，已有目录会阻止覆盖。中断恢复时从同组完整检查点恢复优化器、调度器和随机状态，另记恢复点，不要把仅加载适配器称为续训。

```bash
# 第一步：三组各试跑约 7 步
for arm in E5 E6 E7; do
  bash v4/train_one.sh "$arm" 42 smoke || break
done
```

试跑逐项查看下表。正式启动前留存一个完整解码样本和一份 labels 掩码检查结果，不能只看 loss 是否下降。

| 检查 | 通过条件 | 失败时怎么处理 |
|---|---|---|
| 模型和 LoRA | 只有语言模型目标层可训练，三组参数量相同 | 导出 requires_grad 参数名，修正冻结项后全部重跑 |
| 标签 | 图像和用户输入被屏蔽，回答及终止符参与监督 | 查看实际预处理后 token 与 labels，修复模板或 loss mask |
| 长度 | 无静默丢题，结尾 answer 未截断 | 全池预处理统计长度；统一调整预算或共同替换超长样本 |
| 数值和显存 | loss、梯度有限，无 OOM，适配器能重新加载 | 先排查图像尺寸与异常样本，禁止仅对 E7 降分辨率 |
| 输出 | 12 道开发题可以生成、解析、留存原始文本 | 先区分解析器错误与模型未遵循格式；后者计失败 |

### 4.3 正式训练与检查点

G0 及三组试跑通过后，在原环境中启动。单卡顺序运行。每组结束即核对日志，确认实际读取 2,000 条、无自动划分验证集、有效 batch 16、每轮 125 步、共 250 步。

```bash
bash v4/train_one.sh E5 42 full
bash v4/train_one.sh E6 42 full
bash v4/train_one.sh E7 42 full
find v4/runs -type d -name 'checkpoint-*' | sort
```

保存每 25 步的权重是为了覆盖 125。对第 50、100、125、150、200、250 步分别在 val_selection 上运行 P0，三组共 5,400 次推理。画两张图，横轴都用优化步数，纵轴分别为训练损失与 Human/Overall 准确率。不同监督长度下的 loss 不直接横比。单列 125→250 的变化，若验证下降而训练损失持续下降，记录模板过拟合风险。

固定第 250 步作为主对照。另按 val_selection P0 的 Human、Overall、较早步骤依次选择各组最佳检查点，作为实际部署候选单列。不得以测试分数替换主对照。记录有效监督 Token、总处理 Token、训练时间、峰值显存和实际更新次数。

## 5. 第四至第五天｜跑完整的交叉评测

### 5.1 构造任务列表

沿用服务器 G1 推理入口，新增模型、适配器、提示文件、评测清单、输出路径五个可配置项。若现有脚本参数名不同，按实际接口映射。下表是调度清单，不假设服务器已有名为 v4_eval 的脚本。

| 集合 | 模型与提示 | 首轮推理条数 | 使用方式 |
|---|---|---:|---|
| dev_300 | E0、E4L600、E5、E6、E7 × P0/P1/P2 | 4,500 | 含前面已缓存的 1,800 条，做错误分析 |
| val_selection | 同上，三组新模型先用第 250 步 | 4,500 | 可复用 900 条第 250 步 P0，选择提示和 Mix 候选 |
| H-full | E0、E5、E6、E7 × P0/P1/P2 | 3,600 | 只在方案锁定后读分数，按模板和父图配对 |
| H-clean | E4L600 × P0/P1/P2 | 858 | 其余四个模型筛选已有预测，不能拿 300 题与 286 题横比 |
| arithmetic_verified | 上述五模型 × 三提示 | 最多 555 | 有相同预测则复用，单列自然算术题，不与 H 合并 |

生成任务的伪代码如下。先按模型载入，避免逐题反复加载权重。

```python
for model in models:
    load_fresh_base_and_one_adapter(model)
    for split in ["dev_300", "val_selection", "H-full", "H-clean"]:
        if split == "H-full" and model == "E4L600":
            continue
        if split == "H-clean" and model != "E4L600":
            continue  # 从 H-full 筛选
        for prompt in ["P0", "P1", "P2"]:
            for row in manifest[split]:
                key = (config_hash, model, split, prompt, row.sample_id)
                if not completed(key):
                    predict_parse_and_append(key, row.image, row.question)
```

切换模型时重新加载干净基座，或验证上一组适配器已卸载。数据加载只向生成器传图和问题，金标准在评分阶段按题号连接。每组结束检查题号集合完全相等、无重复或缺失。对比每组实际输出格式，特别记录 P0 下仍主动输出证据的比例。若 E6 在 P0 下仍频繁写出过程，只能声称“直接回答提示下提高”，不能称无显式过程也提高。

### 5.2 计算哪些指标

1. **最终答案。** 取唯一完整的 answer 字段，单位按同一预注册规则处理，传入原 ChartQA 评分器。无法解析计错并报告比例。另报宽松解析敏感性分析，例如仅输出一个裸答案的情况，禁止用黄金答案选择候选。历史基线若提示或解析器不同，和重跑数据分栏。
2. **证据。** 对 P1/P2，把系列、类别、显示值和规范化单位作为元组。用集合交集计算每题 F1 = 2×匹配数/(预测数+参考数)，再对题取均值。应有证据但缺失时记 0。另报整题完全匹配、目标实体绑定率、输出覆盖率。P0 未要求证据的字段标为不适用。
3. **算式。** P2 分别记录语法合法、操作数与方向正确、执行值通过评分、最终答案与执行结果一致。按实体映射变量，接受等价算式。仅数值碰巧相同不能算结构正确。另报“模型证据+程序执行”的辅助结果，不覆盖模型原始回答。
4. **错误归因。** 在有证据标注的集合上输出答案对/错 × 证据全对/未通过四格表。每格抽取至多 5 个不同父图，固定种子 42。查看实体错、数值错、单位错、算式错、格式错，允许次级标签。答案正确但证据错误不直接等同于幻觉。
5. **视觉分布。** H-full 和 H-clean 分别报告柱/线/饼的父图数、准确率、证据 F1，另列三图型等权宏平均。H-clean 仅 3 张饼图，不据此做饼图泛化结论。37 题中只有 3 道折线、5 道饼图和 4 道比值，同样限制外推。

每模型产生一张三提示表，每列都带正确题数、分母、Token、延迟和格式失败率。对 E6−E5 同时算 P0、P1 下的差，再算两差之差。若 P1 增益远大于 P0，说明收益更依赖输出要求。不要由输出行为推断模型内部一定形成了某种推理机制。

## 6. 第六天起｜按开发结果选择下一轮

### 6.1 先用验证集做决定

所有下一轮训练决策只看 dev_300、37 题诊断和 val_selection。若需要更大过程诊断集，从不参与训练的剩余非 H 父图另建开发集，先做隔离。不得根据 H、Clean 或外部留出集的分数反推调参。

| 开发现象 | 下一步操作 | 停止条件 |
|---|---|---|
| E6 在 P0 下优于 E5 | 两组按种子 43、44 各从基座复跑，题序在种子内一致 | 报三种子差值，方向反复时写不稳定 |
| E6 仅 P1 好，P0 大量输出过程 | 统计遵循率；追加明确的短答提示测试全部模型 | 不把重新措辞当成模型提升 |
| E7 证据对而答案错 | 对失败样本执行预测表达式，对比模型答案和复算答案 | 程序也错则先查绑定和算式，暂不引入工具 |
| 三组自然题均弱于 E0 最佳提示 | 优先跑 E5-Mix 与最佳过程组 Mix | 两者都不改善则保留负结果，排查模板分布 |
| E6/E7 输出长、答案经常缺失 | 先排除截断与解析，再做一次分段损失对照 | 修复解析后收益消失则无需改 Loss |

资源允许时，即使首轮没有正向结果，也复跑预设主要比较 E5/E6，避免只复现胜出的模型。若只跑种子 42，主表明确写单种子。E7 若成为最终候选，同步复跑，禁止挑最好种子。

### 6.2 Mix 的实际操作

1. 从 E6/E7 的固定第 250 步，按 val_selection P0 Human、Overall、平均输出长度较短的顺序选择过程组 M。E5-Mix 必跑作为答案对照。不得拿 M-Mix 只与纯 E5 比。
2. 取 `v3/manifests/n_balanced_questions.jsonl`，核验 750 Human、750 Augmented、955 张父图。两组自然题都只监督 answer。合成部分逐条沿用各自主实验原目标。合并后按同一 ID 排列并生成 E5_mix.jsonl 与 E6_mix.jsonl 或 E7_mix.jsonl。
3. 两组重新从原始基座初始化，1 epoch、batch 16，约 219 步，核对末批和实际保存步数。执行 `bash v4/train_one.sh E5 42 mix` 及对应的 `bash v4/train_one.sh E6 42 mix` 或 E7 版本。确认最终权重已保存。用同提示重跑开发评测，观察自然题表现与证据输出缺失率。
4. Mix 和纯合成的题量、训练轮次不同，不能将差异完全归因于加入自然题。若要验证配比作用，再保持 3,500 题及更新数不变，仅将 N_balanced 换为已复核的 N_original。

### 6.3 第二阶段最多先选一项

- **分段损失。** 保持 E7 数据与步数。分别计算证据、算式、答案的平均有效 Token 交叉熵，按 0.3、0.2、0.5 合并，缺段时只对存在的段归一。先核验 10 条样本的分段边界和梯度，再比较普通 E7。若收益来自长训练预算，补同 GPU 时长对照。
- **反事实验证。** 若需要验证视觉依赖，从独立父图构造 50 组重绘图，每组原图、改单个相关值、改无关值各一张。固定坐标轴和图例，答案容差区间不能重叠。报告相关图双答对率和无关扰动保持率，三张按同源图聚类。
- **GRPO 暂缓。** 仅当 SFT 后仍有可验证错误且程序判分可靠时，按 v3 先取 100 道训练题、每题采样 4 次。统计组内奖励有差异的比例、截断与真实计算成本。若奖励主要来自格式或常量算式，先修验证器，暂停扩训。

## 7. 最终评测与面试交付

### 7.1 冻结后再统一开测

保存 `v4/manifests/final_lock.json`，记录权重哈希、评测题号哈希、提示哈希、解码参数、主对照、种子、评分器版本和待跑单元格。按验证集 Human 优先、Overall 次之、平均 Token 更少优先的顺序，分别为 E0 与训练候选从 P0～P2 选择部署提示。相同提示的消融和各自最佳提示的实用比较分表。

| 最终集合 | 必跑组合 | 解释边界 |
|---|---|---|
| H-full / H-clean | 第 5 节的矩阵及已选 Mix | 同题配对比较，H-clean 不作为第二份验证 |
| ChartQA Official | E0、E4L600、E5、E6、E7 的 P0，另加 E0 最佳提示、部署候选与实际完成的 Mix 对照 | 同配置去重；从同次预测按题号取 Clean 2,471 和 Clean Human 1,234。核对两版题面、图片和答案是否相同 |
| ChartQAPro Holdout | E0、E4L600、冻结的最终候选 | 复用原官方评分协议与多轮历史、paragraph、选项和拒答规则。保持任务输入一致，不把多轮拆成独立样本 |

主表给出准确率、净修正、修正/退化数、95% 区间、Token 和延迟。对每个比较按父图有放回抽样 10,000 次，同一轮两模型抽取相同父图并保留其全部题，重新计算分差。H 的两种模板一并抽取。多种子逐个给出分差并列均值与离散度，不把重复种子当独立测试题。外部集保留连续得分，不能直接转成正确题数。

### 7.2 最后一天应能交出的文件

| 产物 | 最低内容 |
|---|---|
| v4/reports/main.csv | 每行保留集合、模型、步骤、种子、提示、样本数、答案分、证据分、运算分、格式率、成本 |
| v4/reports/paired.csv | 两个模型及提示、配对数、修正和退化、分差、区间、抽样单位 |
| v4/reports/curves.csv | 每个验证点的 Human、Augmented、Overall、损失与耗时 |
| v4/reports/cases.md | 至少一例提示已解决、一例训练额外解决、一例退化。若某类不存在，明确写零例 |
| v4/reports/conclusion.md | 逐项回答过程能力、自然迁移、推理成本和外部泛化。未运行项标未运行 |

**完成标准**　能用一张同提示对照表说明训练多带来了什么，用一张准确率与耗时表说明是否值得部署，用一张逐题对照图说明仍有哪些失败。若只改善合成评测，明确写“合成题过程能力提高，未验证自然迁移”。即使未超越提示基线，也保留所有实验和负结果。

### 7.3 一周安排与取舍

| 时间 | 当天必须完成 | 资源不足时 |
|---|---|---|
| 第 1 天 | 清单核对、抽样盲审、解析器用例、E0 开发基线 | 保留质量审核，暂停额外诊断 |
| 第 2 天 | 完成 G0、E4 基线、三组导出与试跑 | 先修数据或掩码问题 |
| 第 3 天 | 顺序训练 E5、E6、E7，保存检查点 | 先完成 E5/E6，E7 紧随其后 |
| 第 4～5 天 | 验证曲线、交叉提示、成本与错误表 | 优先相同提示下的主要比较 |
| 第 6 天 | 关键配对复跑或平衡 Mix | 只做一组完整配对，避免孤立跑候选 |
| 第 7 天 | 确定是否继续扩展；若结束则锁定、统一评测、写报告 | 若继续，保留最终集至方法冻结 |

用首批 30 题的实测平均时间乘以剩余任务数估算推理时长。历史 E4 训练约 61 分钟不能直接外推到新任务。优先保留审核、E5/E6/E7、提示对照和可复算预测，延后非必要扩展。
