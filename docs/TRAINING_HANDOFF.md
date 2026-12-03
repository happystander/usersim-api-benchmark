# 四组组件消融训练交接

更新时间：2026-12-03。本文描述**已冻结的科学方案、实际暂停位置和尚未满足的恢复条件**。当前用户指令是暂停训练并交接；本文件中的示例命令仅供以后获得明确恢复授权时使用，现在不得据此启动训练、测评或巡卡。

**交付修复入口：** [HANDOFF_REPAIR_20261203](HANDOFF_REPAIR_20261203.md)。旧包的七域OOD缺件和新机原路径身份阻断均需单独处理；下载训练包成功不代表固定评测输入齐全。新增私有测评manifest补齐原封存31,695题的两个native缓存，不改变旧checkpoint或其COMPLETE。

## 1. 当前状态：已暂停，不自动恢复

2026-12-03 12:04:09（Asia/Shanghai），本项目当时捕获到的本机训练／测评／调度／结果回收进程已终止，checkpoint 未删除，未对其他用户进程发送信号。暂停凭据位于原服务器：

- `/data3/lyq/decider_component_ablations_20261201/USER_PAUSED_DO_NOT_AUTORESTART.json`：`status=USER_PAUSED`、`automatic_resume_authorized=false`。
- `/data3/lyq/decider_component_ablations_20261201/recovery_20261202/handoff_20261203/PAUSE_RESULT.json`：`PAUSED_ALL_CAPTURED_PROJECT_PROCESSES_TERMINATED`、`remaining=[]`。
- 后续对 L40、旧 L20、A800 的一次只读自有 UID `/proc` 盘点，没有发现命令、工作目录或明确项目环境匹配的存活本项目进程；这不是对其他用户作业的判断。

本次暂停包含原 GPU idle watcher、自动接续观察器和 collector。不要恢复这些观察器来抢占卡，也不要根据旧 GPU 索引或历史 claim 推断现在的资源归属。原 runner 尚未识别这个后来新增的暂停标记，使用者必须在入口之外遵守暂停约束。

| 训练组 | 实际训练状态 | 完整端点评测／报告状态 |
|---|---|---|
| `no_rhfc` | epoch1 已完成，step2590，124,316 题；原 checkpoint 完整 | 七域 OOD 完整；自然推荐评测部分完成；epoch1 总报告尚未封存 |
| `no_tiger_soft_prior` | 尚未开始 production training | 尚未评测 |
| `no_extra_kl` | 尚未开始 production training | 尚未评测 |
| `injected_weight_1` | 尚未开始 production training | 尚未评测 |

`runs/no_rhfc/reports/epoch1/COMPLETE` 与 `results/epoch1/COMPLETE` 尚不存在。原结果回收表显示 **0/16 个完整 arm–epoch seal**，意思是完整训练＋全部评测＋报告没有封齐，**不代表训练了0步或七域尚未评测**。暂停导致的 `FAILED.json`、collector `KeyboardInterrupt` 等状态要与已成功的 checkpoint、单任务 seal 分开看；不要把未完成项填成0。

### noRHFC epoch1 的准确接续位置

七域 OOD 共31,695题，两个执行作业 `rating` 和 `usersim` 均有 `COMPLETE`、指标和自然 EXIT0。三域自然 Top10 评测的12个作业状态如下：

| 域 | A validation | A test | C validation | C test |
|---|---|---|---|---|
| Industrial | 4,532题，推理＋CPU指标完成 | 4,533题，推理＋CPU指标完成 | 4,532题，推理＋CPU指标完成 | 4,533题，推理＋CPU指标完成 |
| Games | 6,142题，推理＋CPU指标完成 | 6,142题，推理＋CPU指标完成 | 6,142题，推理＋CPU指标完成 | 6,142题，推理完成，CPU指标尚未完成 |
| Office | **2,340/4,866题 partial**，有 journal／`STOPPED.json`，原 physical device 为4 | 尚未启动 | 尚未启动 | 尚未启动 |

因此为 **10/14 个推理作业完成、9/14 个含指标的完整作业完成**，不是一个已经完成的14-stage endpoint。不要删除 Office journal、其 `run_config.json` 或原 queue attempts；恢复应由原协议追加新 attempt 并使用 `--resume`，而不是覆盖既有输出。上述状态来自原目录的 seal/status 与暂停凭据，不依赖旧汇总表中可能滞后的 NA。

## 2. 实验目的和公平比较单位

这轮检验联合三域 Scheme-B 推荐后训练中四个组件的贡献：RHFC 排名提示渐隐课程、TIGER 非GT软先验、额外 policy-to-SFT KL，以及训练中补入GT样本的降权。四组各自从**同一个联合 SFT 第一轮 `step4375`**初始化，并以它作为全程冻结参考策略；不是从其他组已训练的 RL 权重继续，也不是直接从裸 v8 开始。

既有对照为 `sidreasoner_joint_rl4_20261021_v2` 的联合 Scheme-B 四轮模型。对照使用4个GPU，新消融采用两个逻辑 DDP rank；global batch、样本、步数、目标函数和固定评测端点保持一致。硬件／DDP浮点归约顺序不同，不能声称跨拓扑逐bit等价，也没有多随机种子重复来估计方差。

每个训练组完整使用124,316条训练题，每轮2,590次 optimizer update，训练4轮，共10,360步／497,264次样本使用。global batch上限48，最后一批44题，不丢弃、不补重复样本。每轮使用已封存的联合随机排列，各 rank 按不重叠索引取样。不得重新抽样、修改 seed、使用测试分数选择 checkpoint 或删去表现不好的组。

### 四组唯一差异

| 组别 | 排名提示课程 | TIGER软奖励 λ | 额外KL κ | 补入GT样本权重 | 其余设置 |
|---|---|---:|---:|---:|---|
| 既有 Scheme-B 对照 | RHFC | 0.5 | 0.001 | 0.1 | 已有对照，不是第5个新训练组 |
| `no_rhfc` | 四轮全部C | 0.5 | 0.001 | 0.1 | 只移除排名课程 |
| `no_tiger_soft_prior` | RHFC | **0** | 0.001 | 0.1 | 只去非GT的TIGER软奖励；保留冻结SFT参考及候选池 |
| `no_extra_kl` | RHFC | 0.5 | **0** | 0.1 | 只去损失中的额外KL；目标构造仍依赖冻结SFT |
| `injected_weight_1` | RHFC | 0.5 | 0.001 | **1** | 只取消补入GT样本的降权 |

A 为每个候选都显示真实 TIGER 排名；B 为每个候选独立以50%概率显示排名；C 完全不显示排名。这里随机的是**是否显示真实排名**，不是伪造／打乱排名值。除 noRHFC 外：

| epoch | A比例 | B比例 | C比例 |
|---|---:|---:|---:|
| 1 | 0.8 | 0.1 | 0.1 |
| 2 | 0.4 | 0.3 | 0.3 |
| 3 | 0 | 0.3 | 0.7 |
| 4 | 0 | 0 | 1 |

noRHFC 的封存数据视图逐轮全部使用C，仍保留相同样本、候选、GT位置和联合排列。C提示已检查不包含 `TIGER retrieval rank:`、`gt_injected`、`target_sid`、`correct_index`、候选TIGER分数等标签／训练侧信息；训练侧计算软目标所需的TIGER分数和补入标记不发送给模型。

## 3. 训练数据和防泄漏边界

数据来自本项目已经按 SIDReasoner 论文划分复现的三个 Amazon 域，冻结 author-training query 集合：

| 域 | 训练题 | validation题 | test题 |
|---|---:|---:|---:|
| Amazon Industrial | 36,259 | 4,532 | 4,533 |
| Amazon Games | 49,133 | 6,142 | 6,142 |
| Amazon Office | 38,924 | 4,866 | 4,866 |
| 合计 | **124,316** | **15,540** | **15,541** |

训练输入为用户历史＋候选商品选项，预测目标商品的选项。候选来自对应域的 TIGER，训练候选数 K∈[8,14]，沿用已经封存的候选和补入GT规则；GT不在召回池时，训练中按原封存构造补入一个GT候选，自然召回样本权重为1、补入样本默认0.1。本轮不是另抽5万条，也不是重新进行时间切分或重新训练TIGER。

基础联合缓存为 canonical 根下的 `data/processed/sidreasoner_joint_rl_20261021`；noRHFC 数据视图为 campaign 的 `rhfc_prepare/data_no_rhfc`。联合 manifest 保存每域 author source、train/validation/test query SHA、训练与两个留出集交集数0、每轮坐标排列和A/B/C源缓存引用。必须一起恢复所有被引用的源缓存；联合缓存本身包含引用／offset，不能只下载它的一个小 manifest 就认为数据齐了。样本历史采用封存版本，不额外承诺本轮所有训练历史都超过50条；10,000 token是训练上限，OOD历史资格是另一套协议。

自然推荐 validation/test 使用冻结自然 Top10 候选，不为了提高重排指标补入GT。报告全体 query 的 Recall/NDCG@5、@10，GT没有被召回时不能从分母删掉。A/C共享样本与候选，只改变可见排名信息；不将模型选项字母当有序数值计算 Pearson。对应标签目录、SFT参考输出和查询分割均由 `experiment_config.json.inputs` 固定。

## 4. 实际训练目标：Scheme-B soft KL tilt

当前四组使用 `arm=tiltsoft`。不要把更早的 `0.8*(1-p_GT)+0.2*hard_CE` 实验当成本轮方法。

对第i题的有效候选j，记冻结 SFT4375 的分布为 (p_{0,i})，当前策略为 (p_{\theta,i})，GT为 (g_i)，冻结 TIGER 分数为 (s_{ij})。先构造：

\[
q_{ij}=\operatorname{softmax}_{j\in C_i}(s_{ij}/\tau),\qquad
r_{ij}=\begin{cases}1,&j=g_i\\\lambda q_{ij},&j\ne g_i.\end{cases}
\]

\[
p^*_{ij}=\frac{p_{0,ij}\exp(\eta_i r_{ij})}
 {\sum_{k\in C_i}p_{0,ik}\exp(\eta_i r_{ik})},\qquad
p^*_{i,g_i}=\max(\rho,p_{0,i,g_i}).
\]

\(\rho=0.7\)、\(\tau=1\)，\(\eta_i\ge0\)由自适应扩区间和64次二分求解；参考GT概率已≥ρ时取η=0。参考预测、TIGER分数、奖励、目标和样本权重都停止梯度。额外KL使最终策略的最优点受到参考约束，不能据目标构造声称实际模型每题GT概率都≥0.7。

每个全局 optimizer batch B 的损失为：

\[
\mathcal L_B=\frac1{\sum_{i\in B}w_i}\sum_{i\in B}w_i
\left[-\sum_{j\in C_i}p^*_{ij}\log p_{\theta,ij}
+\kappa\sum_{j\in C_i}p_{\theta,ij}\log\frac{p_{\theta,ij}}{p_{0,ij}}\right].
\]

每个 microbatch 使用同一个全局 batch 权重和，不再平均 microbatch；DDP使用原有 `world_size × local numerator / global_weight_sum` 后取rank均值。无效候选槽被mask。λ=0后非GT奖励为0，但非GT目标仍保留 SFT 参考形状，不等于均匀label smoothing；κ=0也不移除软目标中的SFT参考。

实际实现为冻结源码 `training/project/scripts/train_sidreasoner_tiger_prior.py:objective_loss` 和 `training/project/src/decider_usersim/sidreasoner_tiger_prior_objective.py`，四组约束在 `scripts/train_decider_component_ablation.py`。以源码和封存配置为准，不应根据历史聊天名称替换目标函数。

## 5. 模型、环境和固定超参数

基座为 **Mapika/decider-2b v8，2B**，`Qwen/Qwen3.5-2B-Base` 架构；采用 v8 在 v10 RL之前的固定 revision：

`7789eb65d5cf519737608e218fa88819bddea0af`

模型锁记录 annotated tag v8 的解析和逐文件SHA。不能下载最新 main/v10替换；官方该revision已经是完整 Decider 权重，不需要另找一个名称相近的基础模型。所有四组加载同一个 SFT4375 adapter作为初始化，并各自加载一个冻结SFT4375参考模型。

只更新 LoRA A/B，r=16、alpha=32，372个可训练LoRA张量；基座、embedding和LM head冻结。目标模块包括 `in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj` 以及 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`。沿用SFT adapter配置，训练期间dropout禁用，BF16、gradient checkpointing启用。

| 项目 | 固定值 |
|---|---|
| Python | 3.12.14，canonical `.venv-decider` |
| torch / CUDA build | 2.8.0 / 12.8（不是系统驱动版本） |
| transformers / peft | 5.17.0 / 0.21.0 |
| numpy / safetensors | 1.26.4 / 0.8.0 |
| DDP world size / global batch | 2 / 48 |
| microbatch限制 | 至多12行，至多32,768 token |
| 最大训练上下文 | 10,000 token |
| LR / warmup | 1e-6 / 50 updates |
| AdamW | betas=(0.9,0.95)，weight_decay=0 |
| gradient clip / seed | 1 / 20261018 |
| 保存／记录 | 每100步保存；每10步记录；每轮endpoint保留 |
| LR时序 | 前3轮一个warmup＋cosine；第4轮重启warmup＋cosine但保留Adam moments |

这是原环境的版本说明，不等于新服务器已安装或相同驱动已验证。GPU负载与系统驱动不得通过修改其他用户环境或全局库来解决。

## 6. 固定执行顺序和完整评测协议

调度是 **epoch在外、arm在内**：epoch1依次 `no_rhfc → no_tiger_soft_prior → no_extra_kl → injected_weight_1`，再epoch2同顺序，直到epoch4。每个组首次访问先独立smoke2→resume4，再从SFT重新开始production；smoke权重／optimizer不得用于production。

每个arm的固定端点都是：

| epoch | update | 已使用训练题累计 |
|---|---:|---:|
| 1 | 2,590 | 124,316 |
| 2 | 5,180 | 248,632 |
| 3 | 7,770 | 372,948 |
| 4 | 10,360 | 497,264 |

合计16个arm–epoch端点，全部报告，不按测试结果选择。每个端点是14个推理作业：**两个OOD作业覆盖七域**，再加 **3个Amazon域×A/C×validation/test=12个自然推荐作业**。不是“七个OOD作业再加12个”共19个。全实验224个推理作业，另有192个自然推荐CPU计分作业。

| OOD域 | 固定题数 | 任务 |
|---|---:|---|
| Books | 2,985 | 1–5 rating |
| Movies | 3,510 | 1–5 rating |
| Google Local New York | 10,000 | 1–5 rating |
| KuaiRand | 4,000 | 5种二元行为＋6档watch ratio |
| KuaiRec | 4,800 | 6档watch ratio |
| MIND | 4,000 | click二元 |
| Tenrec | 2,400 | click/like/follow/share二元 |
| 合计 | **31,695** | 固定均衡诊断cohort |

三评分域使用已冻结的长历史均衡、每域最多10k版本，完整prompt上限8192 token；四行为域使用冻结的10k-token native版本。不要临时改成旧短历史集、20%原候选集或另外抽样的数据。Acc／macro-F1以选项argmax计算；有明确数值语义的任务另计算argmax或概率加权期望值的Pearson／Spearman，必须注明口径。不能把不同动作、不同量纲的标签混合计算一个相关系数。原始 test 仅用于固定测评，不进入本轮训练或测试分数选点。

这两个OOD作业依赖的缓存目录为`decider_rating_ood_hist50_capped10k_8k_v1`和`decider_usersim_ood4_20261009/native/combined`。旧`training/ASSET_MANIFEST.json`的`all_seven_OOD_dataset_contents`排除项确实意味着原交付缺件，最多只能准备12/14个阶段；本次新增[evaluation/EVALUATION_ASSET_MANIFEST.json](../evaluation/EVALUATION_ASSET_MANIFEST.json)下的`ood7_native_caches`包保留这13个原文件的字节与封存身份。只有两个OOD作业和12个自然推荐作业都真实完成、对应指标及自然EXIT血缘齐全，才能称14/14完整端点；资产验证不能替代推理结果。

## 7. 原服务器路径和必须保留的状态

为避免混淆，下文约定：

```text
C = /data3/lyq/decider_component_ablations_20261201
P = C/project
R = C/recovery_20261202
K = /data2/lyq/laya_usersim/laya_usersim
PY = K/.venv-decider/bin/python
```

| 内容 | 原服务器实际位置 |
|---|---|
| 冻结campaign配置 | `C/experiment_config.json`，SHA `57bf39ca4f8e81d86aafe738b6ce0b9ffeb64f2e6137786b9ef99402e6ddeb5c` |
| 原runner／trainer | `P/scripts/run_decider_component_ablations.py` / `train_decider_component_ablation.py` |
| 已验证资源运输桥 | `R/transport_executor.py`，原科学runner保持不变 |
| 当前桥session | `R/sessions/12f16e5499c4641f813c/TRANSPORT_CONFIG.json` |
| 基座／锁 | `K/archives/l20_return_20261015/root/data/models/decider_2b_v8` / `.../configs/decider_model_lock.json` |
| SFT4375 | `K/archives/l20_return_20261015/root/runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375` |
| 已训练原2590 | `C/runs/no_rhfc/train/checkpoints/step_00002590` |
| 推理与指标 | `C/runs/{arm}/{ood,eval}/epoch{e}/...`；metrics是独立seal |
| per-arm总报告／global报告 | `C/runs/{arm}/reports/epoch{e}/COMPLETE` / `C/results/epoch{e}/COMPLETE` |
| stage生产者与退出凭据 | `C/queue/stages/{stage}/attempt_*/`，保留CURRENT／REQUEST／自然EXIT的对应关系 |
| 既有对照 | `K/runs/sidreasoner_joint_rl4_20261021_v2`，冻结各轮结果而非选最优轮 |

原2590的关键pin：

```text
COMPLETE:             95d45d3b94855d7ce42c17ad44715b62446131bce8ec8e1b42f88326007ebfa8
run_config.json:      ba845b06f1041821b43a5d518cebd8fa32e661c96b00ea1bd7072a22159da616
adapter_model:        ed6011222997220c06ed69b4d8eba845bcce86aab7d6ebaab8671d60c1009896
trainer_state.pt:     916a9b3fc0baea64b0d4e27f260f1d836cf5570181aaab34c063b398720c38ec
```

原服务器checkpoint包含相对链接：`progress.json → training_state/progress.json`、`trainer_state.pt → training_state/trainer_state.pt`，`training_state`又指向该checkpoint内的 `training_state_versions/...`。直接搬运原目录时必须保留完整树与链接目标。HF恢复包则有意将七个密封payload平铺成相同字节的常规文件，保留原COMPLETE；它是内容等价的最小恢复包，不是原symlink树的逐形态副本。下载后应以真实文件布局运行原验证器，并为新布局重新生成和审查迁移计划，不能声称旧tree_manifest原样复现。只有LoRA权重可做推理，不能精确续训；续训还需要Adam、scheduler、两rank RNG、progress和原配置。不要修改 `physical_gpus`、`out`、cursor或旧COMPLETE来“修复”配置比较。

## 8. 将来如何在原服务器显式恢复

**以下命令现在不执行。** 必须先取得后续恢复授权、记录解除暂停、核验输入SHA／原生产者终态，并经过新的 **至少600秒空闲窗口观察、fresh准入、新claim绑定及review**，确认真实当前UUID、占用和锁情况。用户暂停后，旧4/5 allocation已经不能被当成持续占有的资源；历史空闲观察和旧claim不是当前准入凭据。不能重新填写时间使旧资格看似新鲜。

优先争取原训练的6/7位置及原UUID，以避免修改saved config；“同6/7”必须同时匹配原节点与UUID，不是任意机器上恰好叫6/7的卡。原campaign记录的UUID为6=`GPU-35a013a8-1dbe-bb11-7666-4d2cf7a26344`、7=`GPU-ca7cfc49-9441-fcbb-f8b8-538045062dfa`。若恢复到这对卡，可在处理好Office partial后走原runner；不必为了迁移而强行使用已失效的owned4/5候选。

### 8.1 只补 noRHFC epoch1 的剩余评测

在同机、同规范路径、同 physical4/5 UUID 且得到新的合法资源准入时，原桥的 `endpoint-only` 模式会采用已经成功的2590，复用已封存输出，恢复相同设备上的Office partial，补Games的CPU指标，完成其余Office A/C，再封noRHFC epoch1报告；不会训练其他组。

```bash
/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B \
  /data3/lyq/decider_component_ablations_20261201/recovery_20261202/transport_executor.py run \
  --mode endpoint-only \
  --graphics-allowlist /ABS/PATH/TO/NEWLY_VERIFIED_GRAPHICS_ALLOWLIST.json \
  --gpu 4=GPU-8d60af44-36ce-89f9-57bb-28e79e8d6773 \
  --gpu 5=GPU-6ebb6041-cc30-5643-e61a-5ef7844858c7
```

allowlist必须是当次实际审核的精确graphics PID/路径/显存规则；没有graphics客户端可使用空JSON列表。不得复用旧Xorg PID猜测，也不允许外部compute客户端。原桥先获取campaign排他锁、保留旧failure状态，然后按stage新attempt接续；Office partial会根据原REQUEST／NVML证据要求同一physical4。不要直接在同一个输出目录裸跑评测脚本并跳过queue wrapper，否则虽然可能有预测，原报告要求的自然EXIT血缘不齐。输入／设备无法吻合时应停下准备新受审计划，不能覆盖旧 journal。

### 8.2 继续原冻结队列

原4/5运输桥的完整队列入口与上例相同，只将 `--mode` 改成 `safe-queue`。它会先完成noRHFC epoch1评测，再按顺序训练其余三个arm的epoch1，从同SFT重新开始，最后尝试noRHFC epoch2。

原科学runner另保留：

```bash
/data2/lyq/laya_usersim/laya_usersim/.venv-decider/bin/python -B \
  /data3/lyq/decider_component_ablations_20261201/project/scripts/run_decider_component_ablations.py \
  --out /data3/lyq/decider_component_ablations_20261201 --resume
```

这个原runner固定原6/7资源和UUID，不是当前4/5运输入口；已有Office partial保存的是4卡，不能把上式当作直接改卡接续办法。若切到原6/7或另一UUID，先明确保留归档该partial、其run_config、journal和旧queue attempts，再在有审计记录的新attempt中**从头重算Office该stage**；不能将换卡重算伪装成原4卡journal的resume，也不能改旧physical_devices。该归档／重算需恢复负责人按原封存输入显式安排，本次交接没有执行。两个runner不能同时运行，不能与旧自动接续器同时争用同一campaign。没有用户授权时保持暂停，不能复活旧PID。

### 8.3 epoch2的硬阻断

先区分新机的**原路径缺失**：`no_rhfc` epoch1只读评测也会按原`run_config.json`重新哈希`/data3/lyq/decider_component_ablations_20261201/rhfc_prepare/data_no_rhfc/manifest.json`。应按修复指南恢复相同字节的原路径，运行`config=None`只读checkpoint预检；不能改`run_config.json`使哈希检查绕过。路径恢复后能读取epoch1 checkpoint，不等于下述跨GPU production续训迁移已经完成。

原noRHFC的2590完整配置如实保存 `physical_gpus=[6,7]`，而当前桥实际使用4/5。评测可以验证并使用原2590，但production续训的严格config比较不会接受这个差异。`safe-queue` 到noRHFC epoch2会写 `MIGRATION_REQUIRED_no_rhfc_epoch2.json` 并自然失败退出，而不是重置优化器或假装卡号没变。

不能编辑旧配置来继续，也不能把CPU transport fixture或诊断的step6当production起点。解决该阻断需要下一节尚未接入的、明确有血缘的生产接续。

## 9. v3 owned诊断／production revision2：仅CPU审查通过

两个候选分别在 `R/transport_v3_owned_handover_candidate` 与 `R/transport_v3_production_candidate`。独立审查确认production revision2的两项metadata问题已关闭，29项作者CPU回归＋5项独立CPU回归通过，包括真实原prepare在epoch2/3/4输入下的配置一致性。**尚无真实两GPU诊断、尚无root登记、尚未接入live；用户暂停又已打断旧continuous allocation，因此旧2d45 owned／v3计划现在仅供参考，绝不可直接执行。不能据READY字样、旧资格或改时间启动production。**

| 候选／凭据 | 版本身份 |
|---|---|
| owned诊断 `diagnostic.py` | SHA `d728b3514a63de8fe6d2f2ea31a8a3d3b7abb62360d5170cf7f9255e51e58262` |
| owned helper | SHA `237d65436b224529a4a4fa8b0afccd0c40cb4b9fc50781dd21e898e67307a752` |
| production revision2 `production.py` | SHA `4fba8a50a1ff46d01247ee855839f8d3fbddcafcc875702fcad85e998bda8929` |
| production revision2 `gates.py` | SHA `834f428ba7de3fec4b6a39378ae83fc6d61985c8e89f70b87cdca0efd05bfaaf` |
| `CANDIDATE_PLAN.rev2.json` | 文件SHA `6f3fc04afa2889f4c5120f60a3f98902f28a914aa44cd1c0be1f84a4337c14c1`；canonical contentSHA `2adb19a215f52bb929cc08ac3ffa6fb7c7100a509fc84d63d2bc06c95b65819f` |
| 独立CPU审查 | `R/review_production_candidate/REVIEW_REV2.json`，`production_ready=false` |

旧production `1fbd...`／gates `cbb6...` 已明确撤回，保存在 `versions/rev1_1fbd_cbb6_WITHDRAWN`；不得执行。新revision先完成REQUEST的真实环境字段，再封原TRANSPORT_BINDING，使全部REQUEST SHA一致；admission、rank入口、endpoint发布和alias验证都精确绑定同一arm、epoch、完整torchrun argv、plan/registry路径与CVD/order，拒绝240秒内跨epoch或另命令复用。

### 必须先取得的真实证据

1. 四个arm的epoch1训练及完整14-stage报告全部封存，形成global epoch1 seal；原队列在noRHFC epoch2的预期migration边界**整个controller／worker自然退出**。旧controller的预期migration退出可以非0；不能把任意中断或当前用户暂停退出冒充该边界。
2. 证明原已授权allocation未释放、所有旧GPU生产子树终态、恢复observer已quiescent，记录每个PID／UID／startticks及全后代，UNKNOWN不接受；负责人给新鲜source-bound交接。该owned候选硬编码历史claim `2d45bfdfe342e8434ccd4993`、4/5有序UUID，不能把另外的卡或新claim塞进去。
3. 真正执行两个明确nonpaper诊断：原smoke4→6，两rank真实恢复及backward；原production2590 restore-only，不能推进update／改变原字节。两项都需要自然torchrun EXIT0、两rank自然返回、完整source/env/boot/UUID/world2/global48/原checkpoint绑定的 `DIAGNOSTIC_COMPLETE.json`。
4. 负责人独立核全部诊断进程和后代终态，生成 `OWNED_TREE_TERMINAL.json`；生产者自己的rank-return不能代替整树终态。负责人登记精确plan/source/diagnostic/terminal/globalepoch1的byteSHA，形成 `decider_component_production_diagnostic_registry_v1`，状态 `PASS_ROOT_REGISTERED_REAL_GPU_DIAGNOSTICS`。
5. 新production controller在两把原排他锁 `C/controller.lock`、`R/auto_handoff_v2/node_claim.lock` 下接管；root最初handover须≤240s。此后同PID／UID／startticks、同allocation、同锁FD持续持有，逐epoch重新获得≤240s的真实NVML与CUDA ordinal→UUID准入。历史静态诊断不设任意小时TTL；source、环境、boot或UUID变更会使身份不再匹配。

**当前用户暂停已中断旧controller／observer生命周期，旧资格不再满足连续持有前提。** 后续agent应重新经历fresh≥600秒空闲观察与当次准入，绑定新claim，再针对明确授权资源审查新计划，保留原证据。旧owned模板不是这个新流程的可运行替代物；不能伪造空闲时间、改旧claim、重写旧退出分类或放宽现有门。

### 最少接入接口和血缘规则

生产候选没有“启动整个controller”的CLI，只提供待未来入口显式接入的组件：

```text
gates.validate_registered_diagnostics(plan, registry_path)
production.bind_locked_controller(plan, registry_path, root_handover_path, activation_dir, lock_fds)
production.ProductionContinuation(controller, plan_path, registry_path, continuity_path).attach()
```

接入点是新受审的前台controller，不是向仍运行的旧controller热替换。handler只分流noRHFC epoch≥2，其他三个arm、原epoch1、评测与汇总走原逻辑。原trainer main和数值函数保持身份；Adam、scheduler、两rank RNG、cursor和原LR预算完整恢复。

候选计划的新实际训练root为 `C/continuations/no_rhfc_owned45/train`，**目前尚未创建**。该历史候选设计首先物理复制原2590完整树，不改变原COMPLETE／adapter／state字节；若使用HF平铺payload，必须基于实际新树另生成并审查计划，不复用旧tree_manifest。新配置只允许 `out`、`physical_gpus`、`transport_execution` 三字段差异。每个新endpoint经原production seal、完整cursor、两rank返回、自然EXIT0及血缘检查后，才可在旧logical endpoint发布**整个目录alias**，不得覆盖已存在路径。

稳定lineage被写入新cfg的 `transport_execution`，再由原checkpoint config→COMPLETE→报告checkpoint／EXIT seal传递绑定；动态准入放当轮launch凭据，不逐轮改静态cfg。真实报告目录不能改为symlink，不能向原精确CHECKPOINT_FILES集合添加额外文件，不能事后改已发布report seal。这保持现有collector兼容，但不是声称已实跑生产。

## 10. Git代码、HF数据／状态与新机器恢复

本Git仓库的 `training/project`、`training/recovery` 是冻结源码副本，**不包含完整训练运行目录、模型、私有训练数据或执行日志**。原脚本仍保留原绝对路径和hash约束，不因为复制到Git就变成portable one-click。代码、输入、可续训状态、未完成预测journal是不同交付项。

以下私有HF仓库已创建；仓库创建与全部资产上传／校验完成是不同状态，具体文件仍以最终manifest为准：

| 用途 | 目标仓库 | 使用原则 |
|---|---|---|
| 训练数据／封存输入依赖 | `happystander/usersim-training-handoff`，private dataset | 以实际生成的远端文件manifest、SHA和上传完成凭据为准 |
| SFT LoRA／原2590 LoRA与可续训状态 | `happystander/decider-usersim-handoff`，private model | 取得完整可续训payload；HF平铺形态不同于原软链树，不能只取adapter而丢optimizer／RNG |
| 七域OOD／六域API固定题集与canonical审计 | `happystander/usersim-evaluation-handoff`，private dataset | 用户确认权限后的本人私有备份；独立测评manifest，不额外公开再分发 |
| 原始2B模型 | `Mapika/decider-2b`固定v8 revision | 按原model lock逐文件核验，不用latest main |

HF账号显示名 `luyuqi` 不是这里仓库ID的替代写法。训练与恢复状态入口是 `training/ASSET_MANIFEST.json`，本次新增测评入口是 `evaluation/EVALUATION_ASSET_MANIFEST.json`；二者都使用`tools/fetch_training_assets.py`，以各manifest实际远端对象、固定revision及SHA为准：

```bash
python tools/fetch_training_assets.py \
  --manifest training/ASSET_MANIFEST.json \
  --output-dir /data3/lyq/usersim_handoff_assets \
  --include-checkpoints
python tools/fetch_training_assets.py \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --output-dir /data3/lyq/usersim_handoff_assets
```

需要对上述private dataset／model有读权限，在环境中安全配置HF身份；不要把token写进Git。默认下载RL训练、native评测和support bundles；`--include-checkpoints`另外取得私有model中的SFT LoRA和2590恢复包。helper只在指定output-dir的 `legacy-layout/` 下恢复按原绝对路径展开的相对树，**不自动写回原位置、不启动任何任务**。原服务器原资产仍在，无需为接续重复下载。缺项应报告缺项，不能在新机重新随机生成后冒充同数据。

两个manifest下载到同一输出根后，按[修复指南](HANDOFF_REPAIR_20261203.md)先运行路径工具默认dry-run，再在明确`--allow-prefix`范围内`--apply`。工具保留原cfg、manifest及COMPLETE；它恢复路径身份，不完成环境兼容、GPU准入或production迁移，也不会自动恢复训练。

### 原服务器与新机器的区别

| 场景 | 可沿用什么 | 仍须完成什么 |
|---|---|---|
| 原服务器直接接续 | 原完整路径、源数据缓存、checkpoint、partial journal和queue attempts | 新的恢复授权、真实资源准入、生产者终态／锁；按前述partial和migration门接续 |
| 新服务器恢复 | Git冻结源码、HF中实际已验证的输入与状态、官方固定基座 | 恢复全部已验证payload，区分原symlink树与HF平铺布局；创建兼容环境；解析／验证原绝对路径；重新审查source／配置／机器身份／GPU映射和迁移方案 |

新机至少要恢复 `experiment_config.inputs` 指向的全部数据、labels、SFT基线输出和引用缓存，基座与SFT4375、原2590完整状态，以及继续partial所需的journal和生产血缘。原CPython解释器路径、venv shebang、Python包、CUDA运行时与驱动兼容性也要验证。只把 `C` 或 `K` 字符串批量替换会破坏已封存cfg/source identity；原代码的 `Path.resolve()` 使某些随意symlink改根也不等价。

此前A800的私有user/mount namespace方案只做了CPU镜像／路径验证，不代表新机GPU续训已验证；它具有精确的路径、UID和mount边界。不要全局挂载、改驱动、覆盖其他人目录，或把该方案默认套在新机器上。新机器的恢复应作为新的显式受审运输计划记录，不宣称已跨机一键跑通。

后续负责人首先校验暂停、交付清单与现有成功seal，补完当前noRHFC epoch1评测，再决定新的明确资源与迁移路线；只有真实满足上述门并获得用户恢复授权之后，才推进剩余15个完整arm–epoch端点。
