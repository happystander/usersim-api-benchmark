> 用户已于2026-12-03明确暂停全部训练和测评。下文的历史“继续运行”描述是暂停前快照；以HANDOFF.md为当前状态。此文件仅聚合结果，不含逐题预测或执行日志。

# 当前方案B组件消融

更新：2026-12-03T12:03:57.669930+08:00；状态：**PARTIAL_WITH_COLLECTION_OR_CAMPAIGN_FAILURE**。

已收集并通过seal校验的新增训练端点：**0/16**。未完成指标为NA，不填0。

四组从同一SFT4375出发，每轮124,316题，4轮共10,360步，global batch48；每轮均完整评测固定七域31,695题及三域自然Top10的A/C验证与测试。
原对照是既有4GPU联合SchemeB逐轮结果；新增消融因当时资源条件使用L40双卡，global batch与优化步数保持不变。硬件拓扑、浮点归约顺序并非完全相同；尚无多随机种子重复。

| 组别 | 排名课程 | λ | 额外κ | 补入GT权重 | 已完成epoch |
|---|---|---:|---:|---:|---|
| original_scheme_b（既有对照） | RHFC | 0.5 | 0.001 | 0.1 | 1,2,3,4 |
| no_rhfc | 全程C | 0.5 | 0.001 | 0.1 | NA（等待完整seal） |
| no_tiger_soft_prior | RHFC | 0.0 | 0.001 | 0.1 | NA（等待完整seal） |
| no_extra_kl | RHFC | 0.5 | 0.0 | 0.1 | NA（等待完整seal） |
| injected_weight_1 | RHFC | 0.5 | 0.001 | 1.0 | NA（等待完整seal） |

λ=0仅取消非GT的TIGER软奖励，保留冻结SFT在目标构造中的作用；κ=0仅移除额外KL项。所有组的TIGER候选池、GT位置和ρ=.7保持固定。

下列每个表使用预声明的同一epoch端点；不按验证或测试分数选择展示端点。Acc/F1及排名指标为%，F1按任务等权。评分相关性只在单一数值任务计算；不对候选字母位置计算Pearson/Spearman。

## 固定epoch1：七域Acc / Macro-F1

| 方法 | Books | Movies | Google Local | KuaiRand | KuaiRec | MIND | Tenrec |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_scheme_b | 37.92 / 34.92 | 37.38 / 33.55 | 35.47 / 31.09 | 45.05 / 29.21 | 28.75 / 26.27 | 58.23 / 57.02 | 53.62 / 44.75 |
| no_rhfc | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |

### epoch1：三评分域Pearson(E) / Spearman(E)

| 方法 | Books | Movies | Google Local |
|---|---:|---:|---:|
| original_scheme_b | 0.5349 / 0.5283 | 0.4779 / 0.4722 | 0.3616 / 0.3536 |
| no_rhfc | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA |

### epoch1：自然Top10测试NDCG@5 / NDCG@10

| 方法 | Input | Industrial | Games | Office |
|---|---|---:|---:|---:|
| original_scheme_b | A | 8.28 / 9.25 | 3.33 / 4.13 | 10.13 / 10.78 |
| original_scheme_b | C | 8.27 / 9.28 | 3.33 / 4.14 | 9.49 / 10.22 |
| no_rhfc | A | NA / NA | NA / NA | NA / NA |
| no_rhfc | C | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | A | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | C | NA / NA | NA / NA | NA / NA |
| no_extra_kl | A | NA / NA | NA / NA | NA / NA |
| no_extra_kl | C | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | A | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | C | NA / NA | NA / NA | NA / NA |

## 固定epoch2：七域Acc / Macro-F1

| 方法 | Books | Movies | Google Local | KuaiRand | KuaiRec | MIND | Tenrec |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_scheme_b | 37.79 / 34.69 | 37.24 / 33.25 | 35.35 / 30.97 | 45.02 / 28.97 | 28.83 / 26.33 | 58.27 / 56.85 | 53.83 / 45.12 |
| no_rhfc | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |

### epoch2：三评分域Pearson(E) / Spearman(E)

| 方法 | Books | Movies | Google Local |
|---|---:|---:|---:|
| original_scheme_b | 0.5337 / 0.5272 | 0.4780 / 0.4724 | 0.3616 / 0.3538 |
| no_rhfc | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA |

### epoch2：自然Top10测试NDCG@5 / NDCG@10

| 方法 | Input | Industrial | Games | Office |
|---|---|---:|---:|---:|
| original_scheme_b | A | 8.41 / 9.33 | 3.39 / 4.16 | 10.18 / 10.83 |
| original_scheme_b | C | 8.39 / 9.35 | 3.40 / 4.22 | 9.66 / 10.36 |
| no_rhfc | A | NA / NA | NA / NA | NA / NA |
| no_rhfc | C | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | A | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | C | NA / NA | NA / NA | NA / NA |
| no_extra_kl | A | NA / NA | NA / NA | NA / NA |
| no_extra_kl | C | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | A | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | C | NA / NA | NA / NA | NA / NA |

## 固定epoch3：七域Acc / Macro-F1

| 方法 | Books | Movies | Google Local | KuaiRand | KuaiRec | MIND | Tenrec |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_scheme_b | 37.96 / 34.87 | 37.01 / 32.97 | 35.26 / 30.83 | 44.98 / 28.95 | 28.50 / 26.07 | 58.30 / 56.89 | 54.04 / 45.37 |
| no_rhfc | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |

### epoch3：三评分域Pearson(E) / Spearman(E)

| 方法 | Books | Movies | Google Local |
|---|---:|---:|---:|
| original_scheme_b | 0.5333 / 0.5268 | 0.4776 / 0.4719 | 0.3611 / 0.3531 |
| no_rhfc | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA |

### epoch3：自然Top10测试NDCG@5 / NDCG@10

| 方法 | Input | Industrial | Games | Office |
|---|---|---:|---:|---:|
| original_scheme_b | A | 8.46 / 9.37 | 3.39 / 4.16 | 10.20 / 10.84 |
| original_scheme_b | C | 8.37 / 9.35 | 3.41 / 4.24 | 9.75 / 10.44 |
| no_rhfc | A | NA / NA | NA / NA | NA / NA |
| no_rhfc | C | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | A | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | C | NA / NA | NA / NA | NA / NA |
| no_extra_kl | A | NA / NA | NA / NA | NA / NA |
| no_extra_kl | C | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | A | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | C | NA / NA | NA / NA | NA / NA |

## 固定epoch4：七域Acc / Macro-F1

| 方法 | Books | Movies | Google Local | KuaiRand | KuaiRec | MIND | Tenrec |
|---|---:|---:|---:|---:|---:|---:|---:|
| original_scheme_b | 37.39 / 33.98 | 36.67 / 32.34 | 35.14 / 30.66 | 44.95 / 28.86 | 28.52 / 25.88 | 58.65 / 57.34 | 53.92 / 45.15 |
| no_rhfc | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA | NA / NA |

### epoch4：三评分域Pearson(E) / Spearman(E)

| 方法 | Books | Movies | Google Local |
|---|---:|---:|---:|
| original_scheme_b | 0.5293 / 0.5230 | 0.4760 / 0.4703 | 0.3595 / 0.3517 |
| no_rhfc | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | NA / NA | NA / NA | NA / NA |
| no_extra_kl | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | NA / NA | NA / NA | NA / NA |

### epoch4：自然Top10测试NDCG@5 / NDCG@10

| 方法 | Input | Industrial | Games | Office |
|---|---|---:|---:|---:|
| original_scheme_b | A | 8.47 / 9.39 | 3.39 / 4.18 | 10.27 / 10.92 |
| original_scheme_b | C | 8.46 / 9.44 | 3.49 / 4.28 | 9.95 / 10.62 |
| no_rhfc | A | NA / NA | NA / NA | NA / NA |
| no_rhfc | C | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | A | NA / NA | NA / NA | NA / NA |
| no_tiger_soft_prior | C | NA / NA | NA / NA | NA / NA |
| no_extra_kl | A | NA / NA | NA / NA | NA / NA |
| no_extra_kl | C | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | A | NA / NA | NA / NA | NA / NA |
| injected_weight_1 | C | NA / NA | NA / NA | NA / NA |

完整domain/task、H/E相关性、概率质量、Recall/MRR及验证集指标见配套CSV/JSON。当前报告只读取已评分聚合与seal，不读取原始GT或逐题文本，不加载模型。

原paper_data.md及其封存表格未覆盖。新增结果仅写此独立报告和本campaign collection/published目录。
