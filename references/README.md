# 冻结 Decider 六域参考结果

固定 27,695 题；Acc/F1 为百分数，相关系数不放大。JSON/CSV 保留全精度。

| Model | Books Acc/F1 | Movies Acc/F1 | Google Local Acc/F1 | KuaiRec Acc/F1 | MIND Acc/F1 | Tenrec Acc/F1 |
|---|---:|---:|---:|---:|---:|---:|
| Decider v8 zero-shot | 31.62 / 26.03 | 34.96 / 32.16 | 31.20 / 23.76 | 18.77 / 12.44 | 51.25 / 45.35 | 51.50 / 39.80 |
| Decider SFT epoch1 | 37.86 / 34.74 | 37.18 / 33.52 | 34.96 / 30.57 | 26.27 / 23.64 | 58.35 / 58.34 | 53.04 / 43.55 |
| Decider joint RL epoch4 | 37.39 / 33.98 | 36.67 / 32.34 | 35.14 / 30.66 | 28.52 / 25.88 | 58.65 / 57.34 | 53.92 / 45.15 |

## 评分及播放档位相关性

H=离散预测，E=原生完整概率分布的期望值。API 只有硬答案时应与 H 比较。

| Model | Task | H-Pearson | H-Spearman | E-Pearson | E-Spearman |
|---|---|---:|---:|---:|---:|
| Decider v8 zero-shot | amazon_books__rating | 0.3360 | 0.3129 | 0.4537 | 0.4509 |
| Decider v8 zero-shot | amazon_movies__rating | 0.3349 | 0.3386 | 0.4073 | 0.4111 |
| Decider v8 zero-shot | google_local_2021_new_york__rating | 0.1867 | 0.1527 | 0.2880 | 0.2755 |
| Decider v8 zero-shot | kuairec__watch_ratio | -0.0109 | -0.0043 | 0.0065 | 0.0027 |
| Decider SFT epoch1 | amazon_books__rating | 0.4063 | 0.3687 | 0.5257 | 0.5205 |
| Decider SFT epoch1 | amazon_movies__rating | 0.3934 | 0.3801 | 0.4738 | 0.4685 |
| Decider SFT epoch1 | google_local_2021_new_york__rating | 0.2551 | 0.2175 | 0.3515 | 0.3432 |
| Decider SFT epoch1 | kuairec__watch_ratio | 0.1876 | 0.1834 | 0.2561 | 0.2232 |
| Decider joint RL epoch4 | amazon_books__rating | 0.4018 | 0.3647 | 0.5293 | 0.5230 |
| Decider joint RL epoch4 | amazon_movies__rating | 0.3780 | 0.3639 | 0.4760 | 0.4703 |
| Decider joint RL epoch4 | google_local_2021_new_york__rating | 0.2636 | 0.2255 | 0.3595 | 0.3517 |
| Decider joint RL epoch4 | kuairec__watch_ratio | 0.2592 | 0.2569 | 0.3052 | 0.2804 |

## 二元动作相关性

H-Pearson 为 phi；H-Spearman 与它等价。E 使用 Yes 的概率。Tenrec 不混合不同动作。

| Model | Task | Acc % | Macro-F1 % | H-Pearson | H-Spearman | E-Pearson | E-Spearman |
|---|---|---:|---:|---:|---:|---:|---:|
| Decider v8 zero-shot | mind__click | 51.25 | 45.35 | 0.0332 | 0.0332 | 0.0506 | 0.0532 |
| Decider v8 zero-shot | tenrec__click | 53.67 | 53.57 | 0.0737 | 0.0737 | 0.1414 | 0.1299 |
| Decider v8 zero-shot | tenrec__follow | 50.33 | 34.07 | 0.0578 | 0.0578 | 0.0412 | -0.0606 |
| Decider v8 zero-shot | tenrec__like | 51.50 | 37.11 | 0.1030 | 0.1030 | -0.0769 | -0.1648 |
| Decider v8 zero-shot | tenrec__share | 50.50 | 34.43 | 0.0709 | 0.0709 | 0.0429 | -0.0022 |
| Decider SFT epoch1 | mind__click | 58.35 | 58.34 | 0.1671 | 0.1671 | 0.1992 | 0.1979 |
| Decider SFT epoch1 | tenrec__click | 53.67 | 53.48 | 0.0739 | 0.0739 | 0.1124 | 0.1100 |
| Decider SFT epoch1 | tenrec__follow | 55.33 | 44.81 | 0.2190 | 0.2190 | 0.3124 | 0.2919 |
| Decider SFT epoch1 | tenrec__like | 52.00 | 40.04 | 0.0890 | 0.0890 | 0.1131 | 0.0611 |
| Decider SFT epoch1 | tenrec__share | 51.17 | 35.87 | 0.1086 | 0.1086 | 0.2672 | 0.2693 |
| Decider joint RL epoch4 | mind__click | 58.65 | 57.34 | 0.1847 | 0.1847 | 0.2084 | 0.2089 |
| Decider joint RL epoch4 | tenrec__click | 53.67 | 52.83 | 0.0761 | 0.0761 | 0.1103 | 0.1097 |
| Decider joint RL epoch4 | tenrec__follow | 57.67 | 49.44 | 0.2594 | 0.2594 | 0.3683 | 0.3617 |
| Decider joint RL epoch4 | tenrec__like | 53.17 | 42.44 | 0.1255 | 0.1255 | 0.1628 | 0.1318 |
| Decider joint RL epoch4 | tenrec__share | 51.17 | 35.87 | 0.1086 | 0.1086 | 0.2964 | 0.2930 |

这些数值从已完成的固定单步实验提取，没有新推理，也没有混入连续五步队列。参考定义和边界见 [COMPARABILITY.md](../COMPARABILITY.md)。

源聚合 SHA-256：`05a293855968c7acea7e927af9dbd934a4adff039dfad79aba6fc5f299ccd120`。

三个模型各覆盖相同的全部 27,695 UID，0 个无效答案；原预测文件 SHA 与封存聚合一致。Acc、每任务 Macro-F1 和混淆矩阵由原预测与标签独立重算一致。

六域语义校验 SHA-256：`2fa2accb8f121b2045fcbdb39c5d52b4a071464efab19034d75cc51bd497c08f`。
