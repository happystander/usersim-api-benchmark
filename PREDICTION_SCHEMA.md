# 预测与指标字段

主评分输入是一行一个题目的 JSONL。必须恰好覆盖 `inputs` 中的全部 `row_uid`，与 `labels` 单独 join，不依赖行号。`prediction_index` 从 0 开始。

```json
{"row_uid":"合成示意ID","domain":"amazon_books","task":"rating","model":"your-model","prediction_index":2,"invalid":false,"probabilities":null}
```

无效输出必须使用 `prediction_index:null, invalid:true`。它是模型最终答案失败；接口请求尚未拿到模型答案时不要写这一行，留待重试。评分器拒绝缺失 UID，因此未完成接口请求不能产生看似完整的报告。域内 Acc 按题数，Macro-F1 先按每个任务的全部声明类别计算，再对任务等权。逐类 Precision/Recall/F1 与混淆矩阵另有 CSV。

原生概率适配器可填写：

```json
{"row_uid":"合成示意ID","domain":"amazon_books","task":"rating","model":"your-model","prediction_index":2,"invalid":false,"probabilities":[0.1,0.1,0.4,0.3,0.1],"probability_source":"normalized_option_logprobs"}
```

概率顺序与 `inputs.options` 严格一致，必须有限、非负、总和为 1（浮点容差见实现）。评分器不静默重归一化。允许声明的来源是 `native_option_logprobs`、`native_logprobs`、`native_probability_api`、`normalized_option_logprobs`、`native_logits`。来源字符串是适配器声明，须保留可审计的原始 API 证据；声明本身不是认证。不能添加模型自报概率或从答案构造 one-hot。

可另给完整 `log_probabilities` 保留原始 log-space 下极小概率；必须与概率一致。没有原生 logp 且真实 GT 概率低于 `1e-15` 时，NLL 显式使用该 floor，并报告 clipping/zero 计数，避免将浮点下溢当作已知精确似然。

输入里的 `option_values` 是数值映射的唯一依据。Books/Movies/Google 是星级；KuaiRec 是六个播放比例档位的序号；MIND/Tenrec 是单动作的 No/Yes。不得跨域混合相关系数。

H 使用离散选择的映射值；E 使用 `sum(p[k]*option_values[k])`。只有所有题目都有可用数据时才输出主表全队列相关性；否则保留 NA，并输出有效子集诊断及题数。输出报告中的指标是 0–1 的比例，Markdown 展示 Acc/F1 时转为百分数；Pearson/Spearman 不乘 100。

runner 会额外写入 prompt/input/request/response hash、模型标识、用量、无效原因。`run.json` 固定整个输入文件 hash、提示实现及解析器代码 hash、参数与选择范围；改变这些内容须换输出目录。续跑核对已提交 raw 与预测是否一致，不允许在同一 UID 多个已完成回答中择优。
