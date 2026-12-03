# 六域 API 用户模拟测评交接

本文件供下一位 agent 直接接手。当前交接只整理代码和数据说明：训练已暂停，没有正在运行的 API 测评作业，本次没有调用任何付费 API。下列正式推理命令是后续执行指引，不表示作业已经启动。

**2026-12-03缺件修复：** 原交接只给代码和manifest、真实题集仍在原服务器，确实不足以在新机测评。用户确认具相应权限后，已新增本人私有HF备份；按[完整修复指南](HANDOFF_REPAIR_20261203.md)下载`evaluation/EVALUATION_ASSET_MANIFEST.json`所列三个包。API需核心题集包和canonical审计补充包，取得后不必重新抽样或访问原服务器。

代码入口为仓库根目录的 `benchmark.py`，Python ≥3.10，运行与评分只使用标准库，不需要 GPU、PyTorch、vLLM 或第三方 API SDK。完整说明见 [README](../README.md)、[公平比较协议](../COMPARABILITY.md)、[数据来源与发布边界](../DATA_SOURCES.md) 和 [预测字段规范](../PREDICTION_SCHEMA.md)。

## 1. 任务、固定题目与文件位置

这里测量的是：**给定用户过去的交互和一个已知目标物品，预测该用户对该物品的反馈**。不是下一物品召回，也不是连续五步预测。共 **27,695 个固定单步问题、六域、九个任务**，与原始 Decider v8、SFT4375、联合 RL4 的参考结果逐题对齐。

| 数据域 | 任务 | 题数 | 每个选项的支持数 |
|---|---|---:|---|
| Amazon Books | 1–5 星 rating | 2,985 | 每星 597 |
| Amazon Movies | 1–5 星 rating | 3,510 | 每星 702 |
| Google Local New York | 1–5 星 rating | 10,000 | 每星 2,000 |
| KuaiRec | 观看比例六档 | 4,800 | 每档 800 |
| MIND | click：No / Yes | 4,000 | 每类 2,000 |
| Tenrec | click / follow / like / share，四个独立二分类任务 | 2,400 | 每动作 600，每类 300 |

九个任务的计算是：三个 rating 任务＋一个 KuaiRec 任务＋一个 MIND 任务＋四个 Tenrec 任务。KuaiRec 选项为 `ratio=0`、`0<ratio<0.25`、`0.25≤ratio<0.5`、`0.5≤ratio<0.9`、`0.9≤ratio<1`、`ratio≥1`；其数值映射是档位序号 **0–5**，不能解释为真实连续观看比例。所有选项顺序以每条输入的 `options` 和 `option_values` 为准。

本机路径：

| 用途 | 路径 |
|---|---|
| 本次代码交接仓库 | `/data3/lyq/usersim_handoff_20261203/repo` |
| 已完成的完整六域本地包 | `/data3/lyq/usersim_api_benchmark_20261123` |
| 工作区兼容入口，指向上一行 | `/data2/lyq/laya_usersim/api_benchmark_20261123` |
| 完整输入，只提供模型可见信息 | 完整包下 `data/inputs.jsonl` |
| 独立 GT，仅供本地评分 | 完整包下 `data/labels.jsonl` |
| 固定文件 hash、题数和选项 | 完整包下 `data/MANIFEST.json`、`data/EXPECTED_HASHES.json`、`data/task_specs.json` |
| 分片 | 完整包下 `data/chunks/inputs/` 和 `data/chunks/labels/`，各 28 个 gzip 分片 |
| 原七域源文件 | `/data3/lyq/usersim_baselines_20261022/runs/data/test/` |

六域包来自原七域 31,695 题中确定性移除全部 4,000 题 KuaiRand，未根据模型结果重新抽样。**KuaiRand 不在本交接版本的便携六域测评和参考表中**；如要加入，应另行构建和审计，不能直接声称现有六域比较表覆盖七域。

2026-12-03 已只读重新计算完整六域文件 SHA-256，与 manifest 一致：

```text
data/inputs.jsonl  589030962 bytes
e35a9b51ecd63cd5502073fdd14d967ccdc8abdb22264a2d80c837c213d9aed4

data/labels.jsonl  2418064 bytes
051780dedcc98b33165b8c540b3b4316e62e8071df9ea1e32663fc5209eb4907
```

## 2. 来源、获取与发布范围

这些是项目冻结的、按选项均衡的诊断队列，**不是各上游数据集的官方标准测试划分**。

| 域 | 固定来源及必要边界 |
|---|---|
| Books / Movies | Amazon Reviews 2023，官方对应类别的 5-core ratings-only 和静态元数据；不提供目标评论、目标评分或全站平均评分。 |
| Google Local | Google Local 2021 的 New York ratings-only 全量和静态商户字段；不是 10-core 文件。 |
| KuaiRec | 官方 big/small matrix 与内容字段；目标来自 small matrix，历史为 big＋small 去重后的更早事件。 |
| MIND | MIND-large dev 的固定研究镜像 `Teemu5/news`，revision 见 `DATA_SOURCES.md`；未证明与官方 ZIP 字节相同，历史点击没有逐条独立时间戳。 |
| Tenrec | `TianhaoShi2001/DRFO` 固定镜像子集，1,048,575 行，不是官方完整 QB-video；按源内用户顺序构造历史，没有事件时间戳，内容为匿名 ID/类别编码。 |

精确上游链接、版本、原文件 hash、引用与已有许可核对见 [DATA_SOURCES.md](../DATA_SOURCES.md) 和 [sources_manifest.json](../audit/sources_manifest.json)。不能把源内顺序假设写成经过独立时间戳验证，也不能用新下载或新抽样队列冒充原固定题。

**真实题集、标签、bridge、请求和响应不提交Git。** 原交接按`LICENSED_LOCAL_ONLY`排除了数据；此次用户明确确认其相应权限，并仅授权备份至本人私有HF`happystander/usersim-evaluation-handoff`，不额外公开或向第三方再分发。上游许可边界仍有效，不能将本次备份解释为新的数据再分发许可。代码仓库只包含代码、协议、合成样例、manifest/hash、聚合参考和审计；详见[数据来源](../DATA_SOURCES.md)。

合法取得原冻结 `inputs.jsonl` / `labels.jsonl` 的环境可用 `tools/build_data.py` 重建六域导出。工具核对固定源 hash，不会从任意官方原始文件自动恢复相同抽样 UID：

```bash
python tools/build_data.py --help
python tools/build_data.py \
  --source-inputs /your/authorized/frozen/inputs.jsonl \
  --source-labels /your/authorized/frozen/labels.jsonl \
  --output-root /your/new/rebuilt_directory
```

HF 实际用户名为 **`happystander`**，显示名为 `luyuqi`。训练集位于`happystander/usersim-training-handoff`；本六域题集及GT**不混入训练dataset**，由独立`happystander/usersim-evaluation-handoff`保存。三个测评压缩包固定revision为`1e9c8539b1330e20753966cec99723810ce66971`，下载器按测评manifest校验压缩包及逐文件SHA，不使用浮动main。

```bash
python tools/fetch_training_assets.py \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --output-dir /data3/lyq/usersim_handoff_assets
python tools/fetch_training_assets.py \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --output-dir /data3/lyq/usersim_handoff_assets --verify-only
```

默认取得完整三个测评包：七域native缓存31,695题，以及六域API的27,695题和原canonical审计所需56分片、bridge和seal。下载本身不会调用API。新机可直接使用`/data3/lyq/usersim_handoff_assets/legacy-layout/data3/lyq/usersim_api_benchmark_20261123/data`；原路径恢复、canonical全题检查和只读预检命令见修复指南。

## 3. 执行前固定条件

1. 使用同一组 UID、历史文本、目标字段、问题、选项和顺序。保留整份冻结可见历史；不要根据新 API tokenizer 再裁剪，也不要额外补历史。原生模型曾按评分域 8,192、行为域 10,000 token 预算封装，跨 tokenizer 保持的是可见信息一致，不宣称 token 数或计算量相等。
2. 推理只读取 `inputs`，不读取 `labels`。UID、GT、类别统计和 provenance 不进入模型消息。每题独立请求，无共享对话、检索或工具。
3. 在测评前固定实际模型 ID、接口、提示词、思考参数、输出预算和采样参数。**不能假定存在或可访问名为 GPT6 的模型**；配置模板的 `REPLACE_WITH_AVAILABLE_MODEL_ID` 必须换成服务商实际可用的精确 ID。
4. `base_url` 和 `generation` 需符合实际供应商接口。模型不支持 temperature 等参数时，预先删去并记录；不要测完后按 GT 调提示、阈值或选择参数。不同思考预算作为不同条件报告。
5. 密钥只放 `api_key_env` 指定的环境变量，例如 `OPENAI_API_KEY` 或 `API_KEY`。**不把密钥写入配置、仓库、文档、命令记录或提交内容**。配置文件也建议保存在仓库外的本地目录；不要上传原始 API 请求/响应。

## 4. dry-run → 独立 smoke → full/resume → score

下面命令从代码仓库根目录执行。原服务器可沿用现有完整本地数据；新机将`USERSIM_BENCH_DATA`设为上一节解压出的`.../data`目录。路径变量只标记数据和输出位置，不会复制测试数据到 Git。

```bash
cd /data3/lyq/usersim_handoff_20261203/repo
export USERSIM_BENCH_DATA=/data3/lyq/usersim_api_benchmark_20261123/data
export USERSIM_API_CONFIG=/your/local/model.json
export USERSIM_API_OUTPUT=/your/local/outputs/exact_model_and_condition_full
```

先在仓库外复制并修改一种配置模板：`configs/responses.example.json` 或 `configs/chat_completions.example.json`。两者择一，密钥仅设置到相应环境变量。

**第一步：本地校验，不调用 API，也不需要密钥。** 模型占位符和其他必填配置仍须先改好。

```bash
python benchmark.py run --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" \
  --config "$USERSIM_API_CONFIG" --out "$USERSIM_API_OUTPUT" --dry-run
```

**第二步：小样本接口 smoke，使用全新的独立输出目录。** 此命令会发送真实请求；只检查接口、参数、思考结束和最终格式是否正常，不按这几题的 GT 调整方法。该结果不能当全量比较结果。

```bash
python benchmark.py run --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" \
  --config "$USERSIM_API_CONFIG" \
  --out /your/local/outputs/exact_model_and_condition_smoke --limit 10
```

**第三步：正式全量调用。** full 目录不能复用 smoke 目录。正式命令会产生 API 请求；当前交接阶段不执行它。

```bash
python benchmark.py run --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" \
  --config "$USERSIM_API_CONFIG" --out "$USERSIM_API_OUTPUT"
```

网络中断后使用**完全相同的命令、输入、配置和输出目录**续跑。runner 固定 `run.json` 中的输入 hash、提示/解析器实现及参数，检查已提交响应和预测，不能在同一题的多个已完成答案中择优。并发和限速由 `concurrency`、`requests_per_second` 控制。

**第四步：pending 清零、完整覆盖后本地评分。** 只有评分器读取 GT；此步骤不调用 API。

```bash
python benchmark.py score \
  --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" \
  --labels "$USERSIM_BENCH_DATA/labels.jsonl" \
  --predictions "$USERSIM_API_OUTPUT/predictions.jsonl" \
  --expected-hashes "$USERSIM_BENCH_DATA/EXPECTED_HASHES.json" \
  --references references/decider_references.json \
  --out "$USERSIM_API_OUTPUT/metrics.json"
```

输出包含 JSON、域级/任务级/逐类 CSV、混淆矩阵、Markdown 和参考差值表。要求每个 UID 恰好出现一次；漏题、重复题、混模型、错误索引或换队列会拒绝评分。小样本不要传入全量 references。完整参考模型是 `decider_v8_zero`、`sft4375`、`joint_rl4`；不能混入其他 RL 方法或 checkpoint 的数据。

## 5. 思考模型与最终答案解析

当前实现见 [run_api.py](../src/usersim_eval/run_api.py)、[parsing.py](../src/usersim_eval/parsing.py)、[prompting.py](../src/usersim_eval/prompting.py)。

- Chat Completions：发送 `messages`、`n=1`、`stream=false`，支持配置中的 `reasoning_effort`。只接受 `finish_reason=stop` 的最终 `message.content`；忽略独立的 `reasoning_content`，不会从思考内容猜答案。
- Responses：支持 `reasoning: {"effort":"medium"}` 一类实际服务支持的设置；发送 `store=false`、`truncation=disabled`，只读取 `status=completed` 下 assistant message 的 `output_text`，忽略 reasoning 项。
- 统一最终格式为 `{"option":"A"}`，字母对应当前输入的选项顺序。允许完整的 `<think>...</think>` 后接此 JSON，或使用一个 JSON 代码块。未闭合思考、额外解释、裸数字评分、多个/重复键、越界或小写选项均不猜测修复。
- 思考 token 可能占用输出预算；`max_output_tokens` / `max_completion_tokens` 等应在运行前明确设置。不能因截断而悄悄换预算重采样、只保留成功答案。更改条件须独立输出目录并按新条件报告。

接口不是以上两种标准信封时，可先 `export-requests`，用独立调用器返回完整队列，再 `import-responses`；必须保留 `row_uid`、`input_sha256`、`prompt_sha256` 及真实请求/响应证据。具体命令见 README。导出请求包含真实历史，也属于本地受限测试资料。

## 6. invalid、pending 和指标口径

| 状态 | 如何处理 |
|---|---|
| 网络失败、限流、服务器错误、损坏的 HTTP 信封 | 保留为 pending，同一请求可重试；不是模型答案，不补伪预测。pending 非零时 runner 退出码为 2，不能据此报告“全量完成”。 |
| 模型已完成但空答、格式错误、拒答、输出截断 | 保留为 invalid，不重采样；预测索引为 null，保留在完整 Acc/F1 分母中。 |

主表报告 Acc、每任务 Macro-F1、逐类 Precision/Recall/F1、Micro-F1、coverage 和无效原因。域内 Macro-F1 是各任务等权平均；Tenrec 的四种动作分别计算，不能先混成一个二分类任务。这里 Micro-F1 的实现为 `2*correct/(N+valid_n)`，存在 invalid 时不等于 Accuracy。

**H-Pearson / H-Spearman** 使用最终离散选项对应的 `option_values`；API 只有最终选择时可以计算，并与参考的 **H** 列比较。**E-Pearson / E-Spearman** 使用真实完整选项分布的 `sum(p[k]*option_values[k])`，只能与参考的 **E** 列比较，不能 H/E 混列。二元 H-Pearson 是 phi 关联；Tenrec 每动作单独报相关性，不混合动作或跨域合并相关系数。

标准 runner 默认 `probabilities=null`。**目前没有为任意商业 API 自动获取完整真实选项分布的适配器**。如果 API 只返回硬答案，E 相关性、NLL、Brier 等概率指标为 NA，这是缺失测量而不是零分。不得把模型自报“80%”、不完整 top-logprobs、答案 one-hot 或均匀补值当成原生概率。若另行实现所有选项的条件似然适配器，必须保留完整向量、选项顺序、真实来源声明和原始证据，遵守 `PREDICTION_SCHEMA.md`。

任何题 invalid 时，全队列硬相关性为 NA，另给带 `valid_n/total_n` 的有效子集诊断；缺失概率时全队列 E 指标同理。常量预测的相关性也为 NA，不能改成 0 或删题后声称全量。均衡采样结果不等于自然流量 CTR 或自然人口校准表现。

## 7. 接手清单与仍缺的能力

- 固定本次代码/数据版本，确认 manifest 与完整包 hash；数据不进入 Git/HF 训练仓库。
- 填写可用的精确模型 ID 和服务配置，预先记录思考、预算、采样与推理条件；现有包没有验证任何所谓 GPT6 账号可用性。
- 标准 Chat/Responses 最终答案已有解析与本地测试；若服务商信封不同，先用独立 smoke 验证适配，不从推理文本里搜索评分。
- 若需要 E 相关性或概率指标，需补真实完整选项概率适配器；仅硬答案时正常报告 Acc/F1/H 相关性。
- 旧包保留了 42 项本地测试通过的记录，以及全队列参考指标复算审计；测试使用合成样例和本机模拟 HTTP，没有消费真实 API 额度。当前交接没有重新执行 API 任务。
- 测试集已经被既有实验查看过，不能描述为预注册、完全未观察的最终测试集；跨模型比较也不宣称相同容量、预训练暴露或计算预算。

当前停在**交接完成、API 未运行**状态。后续执行、数据发布或账户授权由接手主任务统一安排，不因本文件包含命令而自动恢复训练或启动 API 作业。
