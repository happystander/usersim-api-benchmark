# UserSim API Benchmark

用于生成式 API 模型的六域用户反馈预测测评包，与本项目 Decider v8、SFT epoch1、联合 RL epoch4 的**固定单步测试题**逐题对齐。给定用户历史和已知候选物品，预测这个物品的反馈；不是物品召回任务，也不是另一套连续五步测试集。

| 数据域 | 问题数 | 预测内容 | 每个选项的样本数 |
|---|---:|---|---:|
| Books | 2,985 | 1–5 星 | 597 |
| Movies | 3,510 | 1–5 星 | 702 |
| Google Local NY | 10,000 | 1–5 星 | 2,000 |
| KuaiRec | 4,800 | 播放比例的六个档位 | 800 |
| MIND | 4,000 | click：No / Yes | 2,000 |
| Tenrec | 2,400 | click / follow / like / share，分别二分类 | 每动作每类 300 |
| **合计** | **27,695** | **9 个任务** | 选项按任务均衡 |

输出 Acc、任务 Macro-F1、逐类 F1、硬预测 Pearson/Spearman、混淆矩阵；如果另有完整真实选项概率，还能计算期望评分 Pearson/Spearman、NLL、Brier 等。Tenrec 的相关性按动作分别报告。KuaiRec 使用档位序号 0–5，不能解释成连续播放比例。

## 文件与数据获取

```text
benchmark.py                         统一命令入口
configs/                             Responses / Chat Completions 配置模板
src/usersim_eval/                    无第三方依赖的调用、解析、评分实现
data/inputs.jsonl                    完整固定题目；只在完整本地包中
data/labels.jsonl                    独立 GT；推理脚本不读取
data/chunks/                        完整本地包中的 gzip 分片
data/MANIFEST.json                   题数、选项、文件 SHA-256
data/EXPECTED_HASHES.json            评分时固定 inputs/labels 文件
references/                         我们三个 Decider 模型的全精度参考表
audit/                              数据对齐、隔离、时间及评分器审计
tools/build_data.py                  从有权限的原固定输入本地重建
examples/                           可公开的纯合成样例，不是真实测试题
tests/                              不访问收费 API 的测试
```

**GitHub的代码版本不含真实测试原文。** 旧交接未附真实题集，新机因此无法直接取得可比较指标。本次用户确认相应权限后，完整27,695题及canonical审计依赖已通过独立本人私有HF备份交付，不额外公开或向第三方再分发。MIND、Tenrec等上游使用边界保持不变；不要把真实`data/`、逐题bridge或原始API响应提交GitHub。见[DATA_SOURCES.md](DATA_SOURCES.md)。

按[evaluation/EVALUATION_ASSET_MANIFEST.json](evaluation/EVALUATION_ASSET_MANIFEST.json)下载三个测评包到与训练资产相同的输出根；固定HF archive revision为`1e9c8539b1330e20753966cec99723810ce66971`：

```bash
python tools/fetch_training_assets.py --manifest evaluation/EVALUATION_ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets
python tools/fetch_training_assets.py --manifest evaluation/EVALUATION_ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets --verify-only
```

解压出的六域完整根为`/data3/lyq/usersim_handoff_assets/legacy-layout/data3/lyq/usersim_api_benchmark_20261123`。核心包包含inputs/labels与三份元数据；canonical补充包包含56个gzip分片及seal、bridge、data audit。两者均需下载，才能运行原独立全题审计。完整恢复、审计和路径处理步骤见[HANDOFF_REPAIR_20261203](docs/HANDOFF_REPAIR_20261203.md)。

若需从已有原冻结31,695题的inputs/labels重建六域，可使用`tools/build_data.py --help`。须提供有权限的相同原输入；只下载新的官方原始数据不能恢复本项目固定抽样UID，另一套抽样不能冒充相同基准。已有上述固定六域导出时无需重建。

```bash
python tools/build_data.py --source-inputs /your/authorized/inputs.jsonl --source-labels /your/authorized/labels.jsonl --output-root rebuilt
```

原生 token 对齐复核需额外提供 `--native-tokenizer /your/decider_tokenizer/tokenizer.json` 并安装 `tokenizers`；测评已经导出的完整数据不需要 tokenizer、模型权重或 GPU。重建默认输出新目录，避免覆盖已有数据。实际命令参数以 `--help` 为准。

## 三步完成 API 测评

运行环境：Python ≥3.10，Linux 或 macOS。推理与评分使用标准库，无需安装 PyTorch/vLLM。以下命令在本文件所在目录执行，使用已经核验的解压数据：

```bash
export USERSIM_API_ROOT=/data3/lyq/usersim_handoff_assets/legacy-layout/data3/lyq/usersim_api_benchmark_20261123
export USERSIM_BENCH_DATA="$USERSIM_API_ROOT/data"
```

原服务器也可将`USERSIM_API_ROOT`设为现有`/data3/lyq/usersim_api_benchmark_20261123`。

1. 复制一个配置模板，填入供应商实际可用的模型 ID、`base_url` 和生成参数。Responses 与兼容 Chat Completions 接口均可用；模型名不预设为任何尚未核实的 GPT 版本。

```bash
cp configs/responses.example.json configs/my_model.json
# 编辑 configs/my_model.json；密钥只设置到该配置 api_key_env 指定的环境变量
export OPENAI_API_KEY='你的密钥'
python benchmark.py run --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" --config configs/my_model.json --out outputs/my_model --dry-run
```

`--dry-run` 校验输入和参数，显示题数，**不会调用 API**。模板的模型名是占位符，须先修改。`max_output_tokens` / `max_completion_tokens` 是显式输出预算，思考也可能消耗该预算；按目标模型支持情况配置。不要在测完后按 GT 调提示词或挑参数。模型不支持 temperature 时应删去并准确记录，不能悄悄重试成另一个推理条件。配置保存在 `run.json`，请勿在配置文件中写密钥。

2. 正式调用；同一命令可断点续跑。只有执行这一条才会产生 API 费用。

```bash
python benchmark.py run --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" --config configs/my_model.json --out outputs/my_model
```

每题独立调用，不共享会话。保留全部冻结历史，不按 API tokenizer 截断；不调用检索/工具，不把 UID、GT、类别统计或非可见元信息发给模型。`concurrency` 和 `requests_per_second` 控制并发和限速。可先用 `--limit 10` 在**另一个输出目录**做接口冒烟检查，这个小样本不能作为全量参考对比结果。

网络失败、限流、服务端错误或损坏的 HTTP 信封保留为 pending；同一请求可重试。模型完成后的空答、格式错误、拒答、输出截断保留为 invalid，不重采样。无效答案保留在 Acc/F1 分母。若 pending 不为 0，命令退出码为 2；排除接口问题后原命令续跑。不要复制成功题到新文件后声称完成了全量测评。

3. 推理完全结束后，在本地评分并与我们三个模型同表比较：

```bash
python benchmark.py score --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" --labels "$USERSIM_BENCH_DATA/labels.jsonl" --predictions outputs/my_model/predictions.jsonl --expected-hashes "$USERSIM_BENCH_DATA/EXPECTED_HASHES.json" --references references/decider_references.json --out outputs/my_model/metrics.json
```

产生 `metrics.json`、域级/任务级/逐类 CSV、简洁 Markdown 和 reference 差值 CSV。评分器要求所有 UID 恰好出现一次，拒绝漏题、重复题、混模型和错误选项索引；源文件 hash 和语义 digest 用于防止换题。小样本对接时不要传全量 references，完整六域报告必须通过完整覆盖检查。

## 生成答案、概率与相关系数

统一提示词要求只返回 `{"option":"A"}` 这样的 JSON。选项字母与输入中的顺序对应，评分索引从 0 开始。解析器只接受唯一大写字母，不把数值 `1` 猜成“选项 1”或“1 星”，也不从推理过程里搜索答案。允许完整的 `<think>...</think>` 之后输出该 JSON，或用 JSON 代码块包裹；未完成思考不算有效答案。

**H-Pearson/H-Spearman** 使用最终选项对应的数值。商业 API 只输出硬答案，也能算这两项；`references/` 提供我们三个模型的 **H** 值供直接比较。**E-Pearson/E-Spearman** 使用真实选项分布的概率加权期望，须与参考 **E** 值比较，不能混列。

标准 runner 不把模型自报概率当成原生概率，默认 `probabilities=null`。如果 API 能提供完整所有选项的条件似然，可由独立适配器写入评分 schema（见 [PREDICTION_SCHEMA.md](PREDICTION_SCHEMA.md)）。一个不完整 top-logprobs 列表、答案 one-hot 或“我有80%信心”都不足以计算可比的 E 指标。

若存在 invalid，主表的全量硬相关性为 NA，同时输出带有效题数的子集诊断；常量预测时相关性也未定义。NA 不能换成 0，更不能删题后伪装成完整集。评分表各字段与公平比较边界详见 [COMPARABILITY.md](COMPARABILITY.md)。

## 接入其他 API 或自有调用程序

```bash
python benchmark.py export-requests --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" --config configs/my_model.json --out outputs/requests.jsonl
```

每行含 `row_uid`、`input_sha256`、`prompt_sha256` 与不含 GT 的 `request`。用自己的程序发送 `request`，返回时携带三项标识，例如：

```json
{"row_uid":"原UID","input_sha256":"原hash","prompt_sha256":"原hash","response_text":"{\"option\":\"A\"}"}
```

完整结果导入：

```bash
python benchmark.py import-responses --inputs "$USERSIM_BENCH_DATA/inputs.jsonl" --responses outputs/external.jsonl --format text --model your-model-id --out outputs/imported_predictions.jsonl
```

`--format chat_completions` / `responses` 时把原始 API JSON 对象放在 `response` 字段。导入必须覆盖完整队列且携带匹配 hash；调用方仍应保存真实请求和响应证据，hash 声明本身不能证明没有读取 GT。导出文件含真实历史，也属于受限制本地数据。若服务端失败，应先完成失败题，再导入最终回答，不能用错误信封代替模型回答。

## 验证

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python benchmark.py preview --inputs examples/synthetic_inputs.jsonl
python benchmark.py validate --inputs "$USERSIM_BENCH_DATA/inputs.jsonl"
python audit/verify_data.py --root "$USERSIM_API_ROOT"
```

所有自动测试使用合成数据和本机模拟 HTTP，不访问真实收费 API；数据审计另对全部输入、标签、gzip 分片和原生 token 对齐桥做校验。没有在本包测试阶段消费用户的 API 额度。

API 协议依据：[OpenAI Responses 官方文档](https://developers.openai.com/api/reference/resources/responses/methods/create)、[Chat Completions 官方文档](https://developers.openai.com/api/reference/resources/chat/completions/methods/create)，检查日期 2026-11-23。不同供应商的可用模型、参数和费用以该供应商当前文档为准。
