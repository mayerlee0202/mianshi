# ChartFocus v5｜分段加权过程监督能否改善图表算术推理的自然迁移？

2026-12-15 · 基于 [mianshi@1c97aa0](https://github.com/mayerlee0202/mianshi/tree/1c97aa0) · 接续 v4 · 后续实验执行稿

> **本轮只研究一个问题。** 在相同的图表、问题、监督文本和训练预算下，提高最终答案在训练损失中的相对权重，能否改善自然图表问答，同时保留可执行的图表算术推理能力？
>
> **今天先做 D0**。固定已有权重，统一提示词和生成预算，核查自然题差距。先不要训练，也不要打开最终测试集。文中 v5 路径是拟新增的文件，本文没有启动训练。

## 1. 现有证据和待验证假设

| 已有模型 | 自然验证 P0 内容准确率 | 其中 Human | H-full P2 答案 | H-full P2 证据 F1 | H-full P2 执行准确率 |
|---|---:|---:|---:|---:|---:|
| E5-25，答案 | 77.33% | 68.67% | 69.67% | 4.67% | 38.67% |
| E6-250，证据＋答案 | 73.33% | 61.33% | 90.33% | 86.50% | 37.00% |
| E7-150，证据＋算式＋答案 | 58.67% | 48.67% | 91.33% | 88.33% | 87.67% |

来源为 [重评总表](https://github.com/mayerlee0202/mianshi/blob/1c97aa0/v4/reports/rescore_v2/summary.csv)、[分来源统计](https://github.com/mayerlee0202/mianshi/blob/1c97aa0/v4/reports/rescore_v2/by_source.csv) 和 [完整性报告](https://github.com/mayerlee0202/mianshi/blob/1c97aa0/v4/reports/rescore_v2/integrity_check.json)。表中自然题与合成题的提示词不同，只在列内比较。H-full 已多次查看，属于开发诊断集。当前数字来自单种子和不同选模范围，不能证明因果或跨域泛化。

E7 的 P0 有 34/300 道达到 128 token。即便这 34 道全由错变对，其他题不变，最高也只有 210/300。生成长度值得控制，但不足以解释和 E5 的全部差距。E7 的 P2 执行准确率比 E6 高 50.67 个百分点，答案只高 1 个百分点。**保留执行能力**应当单独衡量。

工作假设是长证据序列可能让答案部分在普通 SFT 中占比较低。先测 token 与损失占比，再做对照。长度占比、损失占比、梯度贡献是三个不同量。没有直接测梯度就不声称梯度冲突。此次不同时引入路由、额外提示条件、RL、视觉编码器解冻或新模型。

## 2. D0｜用现有模型确认问题

### 2.1 先锁定输入

在服务器的项目根目录执行。下列命令只核对输入、创建新目录、检查参数，不会调用训练。

```bash
set -euo pipefail
cd /mnt/hdd/lhy/mianshi
PY=/mnt/hdd/lhy/env/chart_focus/bin/python
mkdir -p v5/{configs,manifests,tests,reports,predictions,runs}
git rev-parse HEAD
"$PY" scripts/run_inference.py --help
sha256sum v4/data/clean_final/{E7,order}.jsonl \
  v3/manifests/n_balanced_questions.jsonl \
  v4/manifests/v3/{val_selection_P0,h_full_P2}.jsonl
for c in E5:25 E6:250 E7:150; do
  a=${c%:*}; s=${c#*:}
  test -s "v4/runs/full_${a}_s42/checkpoint-${s}/adapter_config.json"
  ls -lh "v4/runs/full_${a}_s42/checkpoint-${s}"/adapter_model.*
done
```

记录 commit、环境版本、模型及权重哈希、生成参数、数据哈希和 GPU 到 `v5/reports/run_manifest.json`。历史权重缺失时先定位服务器存档，禁止无声替换 checkpoint。E0 直接加载 Qwen3-VL-2B-Instruct，不挂 adapter。

### 2.2 一套主提示，一套过程探针

1. **主提示 Native**。图片只传一次，文本为 `{question}\nAnswer the question using the chart.`。训练 JSON 里有 `<image>`，推理脚本已经插入图像时文本不再加这个占位符。先打印一条渲染后的 user 消息，确认图像、换行和训练一致。
2. **过程探针 P2**。原样使用 `v4/manifests/v3/h_full_P2.jsonl` 的 prompt。37 题只替换 question，沿用相同 P2 指令。绝不把 gold、表格、证据、运算类别或是否有过程标签传进模型。
3. 固定同一个 processor、原图、同一聊天模板、greedy 解码、batch 1、max_new_tokens=512。确认生成实参里 do_sample=False，保存 input prompt、raw_output、output_tokens、ended_with_eos、实际 cap、异常和 ID。到上限且未遇 EOS 才标记截断。旧的 `at_limit_rate` 只说明达到阈值。
4. 不复用仅凭文件存在判断完成的旧缓存。每组用独立目录。检查哈希、ID 和生成参数一致后才允许跳过。

| 集合 | 模型与提示 | 用途 |
|---|---|---|
| val_selection 300，Human/Augmented 各 150 | E0、E5、E6、E7 × Native | 主要自然题诊断。所有 300 题均重跑 |
| 37 道人工核验自然算术题 | 同四模型 × Native、P2 | Native 比答案，P2 查操作数、表达式和执行。只使用 verified 记录 |
| H-full 300，150 对 | 同四模型 × P2 | 固定执行能力参照，统一 512。已有 128 结果单独存档 |

总计 2,696 次生成。先跑 Native 的 1,200 次。若 37 题标签文件缺失，先找回 v4 的 verified 清单及 ID，不能改抽 37 道替代。记录各集合交集，不合并分母。37 题含 bar 29、line 3、pie 5，ratio 仅 4 道，按正确题数和逐题变化报告。

可直接生成 Native 清单并试跑 E7。完整运行前先在单独目录用 5 条样本核对模板和解码参数。

```bash
"$PY" - <<'PY'
import json, pathlib
src = pathlib.Path("v4/manifests/v3/val_selection_P0.jsonl")
rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
assert len(rows) == len({r["id"] for r in rows}) == 300
for r in rows:
    r["prompt"] = r["question"] + "\nAnswer the question using the chart."
for name, sub in [("val_native", rows), ("val_native_smoke", rows[:5])]:
    with open(f"v5/manifests/{name}.jsonl", "x", encoding="utf-8") as fp:
        for r in sub:
            print(json.dumps(r, ensure_ascii=False), file=fp)
PY
"$PY" scripts/run_inference.py --experiment v5_native_smoke_E7 \
  --manifest v5/manifests/val_native_smoke.jsonl --record-prompt \
  --adapter v4/runs/full_E7_s42/checkpoint-150 --max-new-tokens 512 \
  --out-dir v5/predictions/native_smoke_E7
```

正式跑时同步替换 experiment、manifest 和 out-dir。保留 smoke 目录。Native 不要求 XML，单独记录输出形态，不能套用 P0 格式判错。若 E0 多为自然语言长回答，盲看所有无法抽取答案的样本，按第 6 节核查解析偏差。

### 2.3 D0 决策

- 对每个模型报告 Native Human、Augmented、Overall、37 题答对数、无可解析答案数、截断数和生成长度。列 E7 相对 E5 的修正和退化 ID。E0 用于判断相对底座的变化。
- 若 Native 的差距消失，优先报告提示敏感性。若 E7 的 Human 落后 E5 不足 3/150，且 37 题也未呈现一致退化，则停止以“恢复自然能力”为理由的训练。此时可以直接整理已有过程监督与提示对照。
- 若差距仍在，先盲核解析失败和主要退化题。对题目预先标记直接读数、算术、其他三类，再看模型输出。若评分问题足以改变判断，修正后对所有模型统一复算。若差距主要来自真实答错，进入 D1。
- 3/150 是节省算力的工程阈值。小样本的波动较大，不以它宣称统计显著。D0 产物为 `d0_summary.csv`、`d0_paired_errors.csv`、`d0_decision.md`。

## 3. D1｜一次构造训练数据，两组共用

### 3.1 数据清单

| 用途 | 文件 | 核验 |
|---|---|---|
| S 合成 | `v4/data/clean_final/E7.jsonl` 与同目录 `order.jsonl` | 1,948 题。按行取 sample_id，再与 synthesis_2000_clean_final.jsonl 校验问题、图片、答案和证据 |
| N 自然 | `v3/manifests/n_balanced_questions.jsonl` | 1,500 题，955 张父图，Human 和 Augmented 各 750。不要误用 natural_questions.jsonl |
| H 诊断 | `v4/manifests/v3/h_full_P2.jsonl` | 150 张父图，每图 seen/unseen 同操作数各一题。E4L600 只能在 H-clean 286 题上补充比较 |

本地清单已核对 N 的数量、来源和 S∩N 父图交集为零。服务器上仍应核验实际图片和表格。用 parent_chart_id、图片 SHA256 和规范化原表哈希检查 S/N/H 两两隔离，并与 val、test、37 题和外部留出集比对。仅使用测试元数据做隔离，不能查看预测。缺少表哈希时从原表映射补全，无法核实的列出为未知。发生交集先处理再冻结，禁止用重复图片补数。

### 3.2 构造规则

新增 `v5/build_mix.py`。S 原样保留证据、单位和表达式。N 将 image 解析到仓库 data 目录，验证图片可读。N 的 assistant 只有 `<answer>{原始答案}</answer>`，不生成空 evidence 或伪算式。缺过程标签仅表示缺标注，不能把 N 全部归为简单题。

两个来源使用相同 Native 用户消息。模型输入不可见 source 和标签状态。按 ID 排序后用固定种子 42 打乱一次，输出单份 `v5/manifests/mix.jsonl` 和逐行映射 `mix_index.jsonl`。映射包含行号、ID、父图、来源、图类型、运算、has_process_label、样本哈希。训练采样器在两组使用相同 data_seed，记录首轮真实 batch ID 供复查。

预期 3,448 条。检查完整保留图像 token、答案闭标签和 EOS，没有超过 4096 后被静默截掉的样本。导出各来源的有效 token、证据/算式/答案长度均值及 P95、截断数和丢弃数。核验 v4 原有质量门禁并单独记录 Mix 检查结果。历史自动复核不得写成已通过人工盲审。

## 4. D2｜唯一算法变量是样本内的分段权重

| 实验 | 数据与输出 | 损失 |
|---|---|---|
| Mix | S 的完整过程＋N 的答案 | 每个样本内部对有效输出 token 等权平均，再对样本平均 |
| E8 | 读取同一个文件 | 每个样本分段平均后加权，再对样本平均 |

两组均从同一个原始底座初始化全新 LoRA。不要从 E7 权重续训。这里的 Mix 明确使用样本平均，不能直接拿框架默认的整批 token 平均代替。E7 与 Mix 之间同时改变了样本构成和训练预算，只作参考。**只有 E8 对 Mix 是本轮主要对照。**

### 4.1 如何生成分段掩码

新增 `v5/segment_loss.py`、`v5/train_mix.py` 和 `v5/tests/test_segment_loss.py`。在服务器已安装的 ms-swift SFT 训练流程里共用一个自定义 Trainer 或损失入口，启动时打印实际调用类、版本和首批损失。先定位本机版本的接口，禁止假定存在某个 CLI 参数。若需要自定义 Trainer，复用同一多模态模板与 collator，两组仅切换 loss_mode。

1. 在实际模板、图片展开和 padding 完成后，从最终 input_ids 与 labels 确认监督位置。只处理 assistant 的有效标签，其他位置用 -100 掩蔽。不得在展开前按文本长度直接切片。
2. 使用目标文本的字符区间与 tokenizer offset 对齐到实际 assistant token，验证 token ID 与批中目标一致。无法取得 offset 时用解码回放核对边界。禁止假设一个 XML 标签只占一个 token。跨段 token 统一归入其最后字符所在段，并记录数量。
3. 证据、算式、答案分别标为 0、1、2，各自包含开闭标签。若末尾模板终止符原本受监督，归入答案段。其余位置为 -1。检查三段互斥且并集覆盖全部有效标签。S 必须三段非空，N 只能有答案段。异常立即报出 sample_id。
4. 分段信息不能传给模型 forward。使用模型原始 logits，仅做一次因果位移。注意模型如已计算默认 loss，不能再把它加到自定义 loss 上。

### 4.2 核心实现参考

以下函数接收未位移的张量，返回每条样本的损失。正式训练可仅提取有效位置分块计算 CE，避免将完整多模态 logits 转为 FP32。

```python
import torch
import torch.nn.functional as F

def loss_per_sample(logits, labels, segment, mode):
    y, seg = labels[:, 1:], segment[:, 1:]
    keep = y.ne(-100)
    assert torch.equal(keep, seg.ge(0))
    assert (seg[keep] < 3).all() and keep.any(1).all()
    b = torch.where(keep)[0]
    group = b * 3 + seg[keep].long()
    ce = F.cross_entropy(logits[:, :-1][keep].float(), y[keep],
                         reduction="none")
    size = y.size(0) * 3
    sums = ce.new_zeros(size).scatter_add(0, group, ce).view(-1, 3)
    counts = torch.bincount(group, minlength=size).view(-1, 3)
    assert (counts[:, 2] > 0).all()
    if mode == "mix":
        return sums.sum(1) / counts.sum(1)
    if mode != "e8":
        raise ValueError(mode)
    weights = ce.new_tensor([0.30, 0.20, 0.50]) * counts.gt(0)
    weights = weights / weights.sum(1, keepdim=True)
    return (weights * sums / counts.clamp_min(1)).sum(1)
```

S 的分段权重预设为 0.30、0.20、0.50，N 的有效权重归一化为 0、0、1。每个样本总权重为 1。Mix 的答案相对权重等于该样本答案段 token 占比，先实测是否低于 0.50。若没有提高，不得将干预解释为提高答案权重。E8 同时改变三段相对权重，不能把增益单独归因于某一段。

两组均按实际有效 batch 的样本数归一化。单卡同等大小微批可取 `loss_per_sample(...).mean()` 并由训练器处理梯度累积。核对最后不足 8 个微批的窗口，避免重复除以累积步数或按 token 数再缩放。对同一组固定 logits 比较完整 batch 和模拟累积梯度。

### 4.3 训练前必须通过的测试

- 手算例子。三个分段分别有 4、2、1 个 token，平均 CE 为 1、2、3，Mix 应为 11/7，E8 应为 2.2。答案单段时两者完全相等。
- 用一条 S 加一条 N，验证 batch 损失等于两个单样本结果的平均。覆盖左右 padding、多 token 标签、单位缺省、小数、百分号及多模态占位符。
- FP32 下比较参考循环与向量化实现的 loss 和梯度，绝对误差目标小于 1e-5。检查被忽略的目标位置不直接贡献 CE。让缺闭标签、边界偏一位、超长截断的测试明确失败。
- 每组用相同 64 条 S＋64 条 N 做 1 epoch 冒烟测试，单卡预计 8 步。核对首批数据顺序、初始模型、可训练参数、梯度非零、显存、无 NaN/Inf、adapter 保存与重载。分别保存 S/N 各 5 条带分段颜色或 token ID 的对齐样例。
- 在同一组冻结 logits 上打印 Mix 与 E8 的分段 CE、有效权重和加权贡献，尤其是标签与答案正文的 token 数。若短答案主要在学习 XML 标签，先记录，暂不增加第三个实验组。

## 5. D3｜正式训练与选模

沿用 [v4/train_one.sh](https://github.com/mayerlee0202/mianshi/blob/1c97aa0/v4/train_one.sh) 的主要配置。旧脚本只接受 E5/E6/E7，另建 `v5/run_train.sh`，沿用质量检查、目录防覆盖与 adapter 检查。以下 YAML 是实验记录规范，需由新入口映射到实际训练参数。

```yaml
model: /mnt/hdd/lhy/mianshi/qwen/Qwen3-VL-2B-Instruct
dataset: v5/manifests/mix.jsonl
arms: [mix, e8]
seed: 42
data_seed: 42
num_train_epochs: 2
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
world_size: 1
learning_rate: 0.0001
optim: adamw_torch
lr_scheduler_type: cosine
warmup_ratio: 0.05
weight_decay: 0.01
max_grad_norm: 1.0
tuner_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: all-linear
freeze_vit: true
freeze_aligner: true
torch_dtype: bfloat16
attn_impl: sdpa
gradient_checkpointing: true
vit_gradient_checkpointing: false
max_length: 4096
packing: false
split_dataset_ratio: 0
logging_steps: 5
save_steps: 54
save_total_limit: 10
```

选择 2 轮是为了控制计算量。单卡有效 batch 16，每轮 215 个完整更新加 8 条尾批，若每轮尾批独立更新，预计 216 步/轮、共 432 步。先打印 trainer 的实际总步数、每轮见过的 ID 和尾批大小。两组必须一致。显存不足时两组一起改成 1×16，重新做冒烟测试。每 5 步记录分来源未加权 CE、三段 token 数、加权贡献、梯度范数、学习率和显存。不同目标的总 loss 不直接比较。

**主比较固定在第 2 轮末尾**，同时保存第 1 轮末尾作为学习曲线对照。两组都保留中间权重，默认不遍历选优。固定评测第 1、2 轮末的 val Native 与 H-full P2。发现过拟合只记录，不事后把最优点替换为主结果。若主结果有信号，优先给两组各增加 seed 123，预算允许再加 2026。每个种子均重新训练配对的两组，报告各自差值。

## 6. D4｜统一评测、判断与停止条件

### 6.1 评分协议

- **Native 内容准确率**。先取唯一完整非空 answer 标签，再按 v2 规则接受独立裸答案。多组冲突答案、长解释无标签、解析失败均标记并计入分母。不能从任意中间步骤抓最后一个数字。盲查无法解析样本，单列潜在解析损失。若变化会改变结论，先冻结通用解析规则并重评所有模型。另报严格标签正确率、单位正确率、解析覆盖率和长度。Native 不要求强制 XML。
- **P2 过程指标**。保留 v2 分数用于历史对照。新增严格结构检查，要求 evidence、expression、answer 各出现一次且依次完整，证据与表达式可解析，引用变量合法。自然题也要检查，不能沿用旧版遇到自然题直接放行的逻辑。对没有过程金标的自然题，证据 F1 和执行对金标准确率记为 N/A。
- **证据 F1** 先逐题对齐类别、系列、值与单位，再对逐题 F1 求算术平均。有金标但缺预测记零。**执行准确率** 用预测证据执行预测表达式对比 gold，**一致性** 对比模型自身答案。二者都报告全量分母，另列可执行率。只使用已有受限表达式解析器，禁止直接 eval。保留严格字符串匹配和方向正确率。对称绝对差与有方向减法分开审计。
- 每组检查 duplicate/missing/extra ID、空输出、异常、实际截断和文件哈希。推理异常先按同配置补跑并保留日志。不能删除难例。逐题表至少含 run_id、seed、split、prompt、id、parent_chart_id、source、operation、template_split、raw_output、解析答案、gold、各项得分、生成长度、EOS 和错误信息。
- 自然题以相同 ID 配对，报告修正/退化数和差值。H-full 以 150 张父图为单位，重采样时保留同图两种问法。用种子 42 做 10,000 次配对 bootstrap，给出差值的 95% 百分位区间。Clean Test 同图多题按图聚类。小样本区间跨零时写“方向性信号，证据不足”。样本重采样无法代替多种子。

### 6.2 事先写下判据

设 Δ 为 E8 减 Mix，所有差值以百分点计。以下为工程决策阈值，并非最小可检测效应或显著性证明。

| 指标 | 预设判断 |
|---|---|
| 主指标 val_selection Human Native | Δ ≥ +2 pp，即至少净增 3/150 |
| 过程保留 H-full P2 执行准确率 | Δ ≥ −2 pp，且相对 D0 同设置 E7 降幅不超过 5 pp |
| 自然算术 37 题 | 检查答对数、证据修正和新增错误。只作解释，不用于挑权重 |
| 辅助指标 | Overall、Augmented、证据 F1、答案与执行一致性、截断率、延迟，完整列出 |

1. 主指标和过程保留同时达到，复跑配对种子。方向一致后冻结候选。若 Human 提升只来自直接查表，结论限定为自然问答保持，不能宣称自然算术推理提升。
2. Mix 已恢复而 E8 没有额外收益，保留 Mix，报告分段加权未显示增益。不要围绕同一验证集连续试权重。
3. E8 答案提高却损失执行能力，报告权衡，复查错误集中在哪个分段。若两组都损失执行能力，先查混合数据和输出格式，暂停进一步调参。
4. 两组自然题都不恢复，保留负结果，按解析、操作数、运算方向、执行和最终输出分解退化。停止本轮，不自动开启新技术路线。

### 6.3 最终一次评测

先写 `v5/reports/freeze.json`，锁定模型哈希、提示、种子、评分版本和测试清单。主表固定 seed 42，其他种子作稳健性补充。冻结后对 E0、E7、Mix、E8 同协议评测 Clean Test 2,471 题，主看 Human 1,234 题，另报 Overall。历史已查看过该测试集，明确披露。E4L600 旧分数只有协议相同才可直接横比。

ChartQAPro 使用此前冻结、未查看的 300 图 holdout，核对其 ID 与已看过的 300 题无图像交集。沿用官方分任务指标、提示和评分，所有模型同协议。与 ChartQA 分表报告。若无法确认隔离，标为探索性结果。最终结果无论正负都不再据此重新选模。

## 7. 可选收尾｜只验证模型是否跟随图中数值变化

仅在 D4 主对照完成且有余力时执行。用没有进入训练和选模的表格选 40 张可重绘父图，四类运算各 10 张。原版和改值版由同一渲染器生成，固定尺寸、字体、图例、坐标轴范围和标签精度。只变一个操作数，重算金标，确保答案容差区间不重叠、分母非零、单位一致、问题仍唯一可解。无法只改一个数而保持其他量一致的饼图不纳入。人工仅看图核验可读性，保留排除原因。

固定问题和 P2，评测 Mix 与 E8。按 40 对报告两图答案均正确率、目标操作数两图都正确且跟随变化的比例、非目标操作数保持正确率。附两组成功与两组失败例。重绘集只能说明对受控视觉数值变化的敏感性，无法证明模型内部一定使用了生成的表达式。

## 8. 交付清单与时间安排

| 顺序 | 交付与退出条件 |
|---|---|
| 第 1 天 | D0 统一推理、盲核解析、写继续或停止决定 |
| 第 2 天 | D1 冻结数据和哈希，D2 完成掩码、损失、梯度测试 |
| 第 3 天 | 两组冒烟、复核对齐样例后正式训练，保存完整日志 |
| 第 4 天 | 同步数配对评测、分来源分析、决定是否复跑 |
| 第 5–7 天 | 按算力处理多种子、冻结与最终评测、整理失败案例。优先删减可选反事实实验 |

建议保存到 `v5/reports/`，不要覆盖 v4。

- [ ] `run_manifest.json`、`d0_summary.csv`、`d0_paired_errors.csv`、`d0_decision.md`
- [ ] `mix_integrity.json`、`segment_alignment.jsonl`、`loss_tests.txt`、`smoke_report.json`
- [ ] `learning_curve.csv`、`paired_metrics.csv`、`error_cases.csv`、`freeze.json`
- [ ] `final_chartqa.csv`、`final_chartqapro.csv`、`conclusion.md`。未执行的阶段写明原因，不能填零

最终汇报只回答三个问题。证据监督能否帮助模型找到操作数？表达式监督能否让计算过程可执行？控制训练数据与预算后，分段加权能否同时保留过程能力并改善自然题表现？前两问已有合成集证据，第三问必须由 Mix 与 E8 的配对结果回答。
