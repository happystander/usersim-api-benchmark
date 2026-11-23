# 固定六域单步用户响应测评的公平性口径

此包沿用既有实验的 27,695 个问题，不重新抽样、不增补历史、不改变标签平衡、不重排选项。KuaiRand 不在此包中。

| 域 | 问题数 | 预测目标 | 原始选项 |
|---|---:|---|---|
| Amazon Books | 2,985 | 给定目标图书的 rating | 1、2、3、4、5 |
| Amazon Movies | 3,510 | 给定目标影视的 rating | 1、2、3、4、5 |
| Google Local New York | 10,000 | 给定目标地点的 rating | 1、2、3、4、5 |
| KuaiRec | 4,800 | 给定视频的观看比档位 | 六档；见 task_specs.json，不是 1–5 星 |
| MIND | 4,000 | 给定曝光新闻是否点击 | No / Yes |
| Tenrec | 2,400 | 给定视频的 click / follow / like / share | 四个任务各 600，分别 No / Yes |

## 输入信息

原 Decider、SFT、RL4 的输入曾按原模型 tokenizer 裁剪并打包。本包保留的是这些模型**实际看到的完整可见历史**，而不是原始数据中更长、但原模型没有看到的历史。历史内已观测的 rating / 互动反馈是合法输入；当前待预测目标的反馈只在独立 labels.jsonl 中。

精确上下文重建为：

```python
context = row["context_prefix"] + "\n" + "\n".join(row["history_lines"])
```

必须保留原始 Unicode、换行、字段内容与先后顺序。不能用新 tokenizer 再静默裁剪。若 API 上下文不够，应报错、换支持更长上下文的模型，或者另建所有模型共同裁剪的独立实验；不能将这种子集分数标成此固定完整测试集的分数。

原 native 提示按 context 与后缀分别编码后拼接：

```text
Context:
<context>

Question: <question>
Options:
(A) <first original option>
(B) <second original option>
...
Answer: (
```

`per_row_bridge.jsonl` 绑定原始行、导出行、上下文、历史行、native token、原 native 提示文本的 SHA256；`data_audit.json` 汇总完整覆盖、历史长度、标签分布和时间证据。构建时提供原 tokenizer 会对每条重建后的 token IDs 与原固定哈希重新核验。原 tokenizer 和模型权重不会分发。

`PRIOR_API_BRIDGE.json` 另外核验已有 Jev 六域同题导出：所有 UID 的 context、question、选项及顺序一致。rating 的旧 API state 带 `Context:` 包装，比较上下文内容时仅移除此固定包装。

## 对比边界

- 同题同信息不意味着不同 API 的 tokenizer、提示包装、思考 token、参数规模、预训练曝光和推理成本相同。报告这些设置，不能宣称计算预算相等。
- 原 native 模型通过所有原选项的 logits 得到概率；生成式 API 输出的单个答案可计算 Acc / F1 和硬评分相关系数。不得把一个硬答案伪造成 one-hot 概率，与原模型的概率加权期望评分相关系数直接比较。
- API 自报概率应独立标注。它与 API 提供的原生选项概率或由受限选项 logprob 归一化的概率不是同一测量方式。
- 相关系数应按域、按有序任务分别计算。KuaiRec 0–5 是有序档位编码，不是连续实际 watch ratio。MIND 和 Tenrec 是二元动作分类任务，不是星级评分任务；不要混合不同任务计算一个总 Pearson / Spearman。
- 无效、拒答、超长报错和解析失败保留在完整测试集分母中，并报告 coverage。可以另报有效回答子集的诊断，但不能替代完整口径。
- 此数据集是已冻结的长历史、类别均衡测评集。它不代表真实平台自然曝光的类别先验，不能据此宣称自然流量上的校准能力。
- 本测评给定目标 item，预测下一次反馈。它不是下一物品召回，也不是另一个 1–5 步连续预测数据集。

## 隐私与发布

非模型可见的独立 user_id 字段不进入便携 inputs，改为稳定的域内 user_hash。原测试问题 UID 保留用于和既有预测直接关联；其中 Google Local 原 UID 本身包含公开数据中的数字 profile ID，KuaiRec 原 UID 也包含匿名用户编号，所以这不是对原 UID 的彻底匿名化。UID 不应加入 API 提示，真实 inputs / labels / per-row bridge 不应发布到公开 GitHub。模型可见的 item / video / location 匿名或公开标识保持不变，以免改变任务。作者、新闻人物、影视演员等公开内容元数据不等于用户个人资料。

data/ 为完整本地数据；是否可再分发必须逐个遵守原数据协议。代码、合成样例和聚合审计可以独立发布。MIND 原协议禁止再分发数据，Tenrec 作者也不许可提供处理后数据下载链接；完整数据不应上传 GitHub（包括私库）。
