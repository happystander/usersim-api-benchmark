# 数据来源、使用范围与仓库发布范围

核对日期：2026-11-23。本包是项目既有、固定的六域单步用户反馈预测测试集，共 **27,695 题**，不是六个原始数据集的官方标准测试划分。完整数据在本地交付；GitHub 交付代码、固定协议、文件校验值、来源清单、合成示例和聚合参考结果，**不提交真实测试题、历史文本、逐题标签或逐题模型预测**。

| 域 | 固定题数 | 数据版本与来源 | 已核对的发布条件 |
|---|---:|---|---|
| Books | 2,985 | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)，官方 Books 5-core ratings-only + Books 静态元数据 | 官网与[官方数据卡](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)未声明明确的数据再分发许可；不推定网页可下载等于可重新发布 |
| Movies | 3,510 | 同版本，Movies_and_TV 5-core ratings-only + 静态元数据 | 同 Books |
| Google Local | 10,000 | [Google Local 2021](https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/)，New York 全量 ratings-only + business 元数据 | 已核对的发布页未明确授予再分发许可；不把项目代码许可套用给数据 |
| KuaiRec | 4,800 | [官方 KuaiRec](https://github.com/chongminggao/KuaiRec)；[官方 Zenodo 文件](https://zenodo.org/records/18164998)；big/small matrix 与内容字段 | 官方仓库 [LICENSE](https://github.com/chongminggao/KuaiRec/blob/main/LICENSE) 为 CC BY-SA 4.0；任何单独再发布仍需署名、标明修改并遵守相同方式共享；本次不混合发布部分真实域 |
| MIND | 4,000 | MIND-large dev；固定研究镜像的 `news.tsv`/`behaviors.tsv`；[官方网站](https://msnews.github.io/) | [Microsoft Research License](https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf) §2(a) 明确禁止分发 Dataset；§1(c)允许发表实验结果但不得包含数据的实质部分 |
| Tenrec | 2,400 | QB-video 的固定研究镜像子集；[官方项目](https://github.com/yuangh-x/2022-NIPS-Tenrec) | 官方要求下载者接受协议；作者[关于处理后数据发布的回复](https://github.com/yuangh-x/2022-NIPS-Tenrec/issues/19#issuecomment-1518043647)明确不允许提供二次处理数据的下载链接，建议开放处理代码 |

MIND 的许可原文是 “distribute the Dataset”。私有 GitHub 仓库本身不构成这项限制的例外，因此本次完整数据包也不上传私库。Tenrec 的[下载与使用协议入口](https://static.qblv.qq.com/qblv/h5/algo-frontend/tenrec_dataset.html)限制研究用途；作者[使用范围答复](https://github.com/yuangh-x/2022-NIPS-Tenrec/issues/12)说明可用于学术训练、测试和论文。此处记录实际条款与发布范围，不重新许可上游数据。

## 固定来源的精确性边界

- **Amazon**：交互来自官方 5-core 文件，不是所有原始评论；评分实际范围为 1–5。元数据是抓取快照，不能声称为交互当时的元数据。仅使用商品静态字段，不给目标评论、目标评分、全站平均评分或评分数量。
- **Google Local**：使用 New York ratings-only 全量文件，不是 10-core 文件；同样仅用静态商户字段及严格过去的用户评分。目标评论和目标评分不在输入中。
- **KuaiRec**：目标来自 small matrix 的观测交互；历史为 big+small 去重后的严格更早事件。六档是播放时长/视频时长的区间，不是星级；没有伪造点赞标签。官方 ZIP 的 MD5 与已下载文件一致。
- **MIND**：固定文件来自公开研究镜像 `Teemu5/news`，revision `a63a21fd8fdfd2daed6f63d2ddcd381261de5712`；镜像校验值已固定，**未证明其与官方 ZIP 字节相同**。历史是官方记录的既往点击新闻序列；没有每条历史点击的独立时间戳，不能生成不存在的时间信息。
- **Tenrec**：固定镜像来自 `TianhaoShi2001/DRFO`，commit `de98dc3a49d549d3de1046b2625147dae43a29cc`。CSV 含 1,048,575 行，与官方完整 QB-video 2,442,299 行不同；**不是官方完整数据文件**。时间顺序依据源内用户顺序，没有事件时间戳；内容是匿名视频 ID/类别编码，没有文章标题。此限制不会通过重新命名为“官方测试集”消失。

## 获取与重建

1. 本机的完整交付目录包含全部六域的固定输入和独立标签；使用前运行包内校验工具。
2. GitHub 克隆不包含真实数据。数据使用者应自行从上游合法获取并接受适用条款；源文件名、链接与 SHA-256 见 [sources_manifest.json](audit/sources_manifest.json)。
3. 拿到本项目相同的固定源 `inputs.jsonl` 和 `labels.jsonl` 后，可运行 `tools/build_data.py` 重建相同导出文件。该步骤核对源 SHA、UID 和模型可见内容，不会重新随机抽样。
4. 原始上游文件与“相同固定源文件”是两个层次。只下载新的官方大文件、替换镜像或重新抽样，不能保证重现本次既有队列；应核对导出 manifest 后再与参考结果比较。重建工具不绕过许可、下载注册或访问权限。

## 识别字段

导出移除非模型可见的原用户标识，保留不直接暴露原值的用户分组 hash；这不是完全匿名的保证。逐题 UID 仅用于本地对齐。原有输入中的商品/新闻/商户/视频标识、时间与历史反馈属于既有模型可见信息，不能在对照中单边更改。没有导出目标评论、评论者姓名、邮箱、API key、服务器凭证或训练权重。真实数据不因用户 ID 被 hash 就自动获得再分发授权。

API 调用脚本默认不提交任何请求。选择商业 API 时，由使用者根据其数据使用权限选择能接受该数据处理方式的端点；本包不自动宣称上游许可授权第三方保留或训练这些输入。

## 引用

数据论文的题名、年份及 DOI/官方页面见 [sources_manifest.json](audit/sources_manifest.json)。发表结果时应同时引用所用原始数据集及本包版本，并声明本包为选项均衡的诊断队列，不是自然分布的线上转化率测试。
