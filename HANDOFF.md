# 两项任务交接：先读此文件

交接日期：2026-12-03。**全部训练、GPU测评、显卡观察及自动接续均已按用户要求暂停**；此仓库、下载脚本和测试不会自动恢复它们。

**当前 noRHFC epoch1 原路径报错：** 请先执行[专用恢复指南](docs/NO_RHFC_EPOCH1_RECOVERY.md)。`rhfc_prepare/data_no_rhfc` 的 38 文件在原 `train_native.tar.gz` 中，新 OOD/API 包不包含它们。只下载测评包、只复制根 manifest 或修改 `run_config.json` 均不能恢复密封依赖；需要原训练包及完整原路径。已在看不到原数据目录的隔离环境中实际恢复并通过原 checkpoint 验证器。

## 任务与当前结果

| 任务 | 当前状态 | 下一步 | 完整交接 |
|---|---|---|---|
| 四组组件消融训练与测评 | noRHFC第1轮step2590训练完成，七域响应测评完成；完整14阶段端点仍0/16；其他三组尚未训练 | 获得继续任务后，重新准入资源，补完当前native测评，再恢复预声明队列 | [训练交接](docs/TRAINING_HANDOFF.md) |
| 大模型API behavior benchmark | 六域27,695题、9任务；调用/解析/评分/参考结果代码已备；当前无API作业运行 | 在有权使用的固定数据上，填写真实模型和端点，dry-run、独立冒烟、全量调用、评分 | [API交接](docs/API_BENCHMARK_HANDOFF.md) |

原服务器工作目录为`/data2/lyq/laya_usersim`。训练实际目录为`/data3/lyq/decider_component_ablations_20261201`，完整API数据包为`/data3/lyq/usersim_api_benchmark_20261123`。这些是原服务器路径，克隆Git不会自动生成这些目录。

**本次修复：** 旧训练包确实排除了七域OOD内容，也未交付真实API题集；上一版仅下载成功不足以接续完整测评。现以独立[evaluation/EVALUATION_ASSET_MANIFEST.json](evaluation/EVALUATION_ASSET_MANIFEST.json)补齐三个测评包，并以[完整修复指南](docs/HANDOFF_REPAIR_20261203.md)说明下载、原路径恢复及CPU预检。旧训练manifest的excluded仍说明其自身包范围，测评资产以新独立manifest为准。数据补齐不代表已有14阶段结果已经封齐。

暂停时native进度：Industrial的A/C×validation/test四项均完成推理与指标；Games四项推理完成，C/test的CPU指标未完成；Office A/validation保留部分预测，其余三项未开始。共10/14推理完成、9/14完整阶段完成；不能将它当作完整端点。

## 1. 获取代码与资产

代码仓库：`git@github.com:happystander/usersim-api-benchmark.git`。

训练缓存和native评测支持数据位于私有HF仓库：

- [happystander/usersim-training-handoff](https://huggingface.co/datasets/happystander/usersim-training-handoff)
- SFT4375 LoRA及step2590完整恢复状态：[happystander/decider-usersim-handoff](https://huggingface.co/happystander/decider-usersim-handoff)
- 七域OOD缓存、六域API固定题集及canonical审计依赖：[happystander/usersim-evaluation-handoff](https://huggingface.co/datasets/happystander/usersim-evaluation-handoff)，仅用户本人授权的私有备份，不额外公开或向第三方再分发

HF的用户名是`happystander`，显示名是`luyuqi`。其他agent需使用获准访问的HF登录或`HF_TOKEN`；凭证不在代码仓库内。

```bash
python -m pip install huggingface_hub
hf auth login
python tools/fetch_training_assets.py --manifest training/ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets --include-checkpoints
python tools/fetch_training_assets.py --manifest training/ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets --include-checkpoints --verify-only
python tools/fetch_training_assets.py --manifest evaluation/EVALUATION_ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets
python tools/fetch_training_assets.py --manifest evaluation/EVALUATION_ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets --verify-only
```

下载器固定HF commit，校验每个压缩包及每个文件的SHA-256，仅提取allowlist中的常规文件；不会执行其中的代码，也不会覆盖原服务器路径。结果放在`--output-dir/legacy-layout/<原绝对路径去掉开头斜线>`。`--download-only`只下载和检查压缩包；`--verify-only`不联网。

**同服务器接手优先使用现存原资产，不需要重复下载。新机器需按manifest恢复所需绝对路径布局或建立经过验证的路径适配，不要直接改密封JSON后仍声称原字节身份。**

## 2. 训练资产组成

| 包 | 用途 | 不包含 |
|---|---|---|
| `train_native.tar.gz` | 三域124,316条训练身份的四轮ABC/全C payload、联合/noRHFC视图、自然Top10 A/B/C验证测试和独立GT | 210k SFT原训练集、七域OOD真实内容 |
| `native_sft_reference.tar.gz` | 三域A/C native评测的固定SFT参考预测及封存依赖 | 原stdout/stderr及12份空日志 |
| `checkpoints.tar.gz` | SFT4375五文件；step2590七个密封恢复文件，含Adam、scheduler、两rank RNG和cursor | 原始2B基模权重、执行日志 |
| `ood7_native_caches.tar.gz` | 新独立测评manifest：两组原始native缓存，覆盖七域31,695题；13个文件，保留COMPLETE及原hash | 模型权重、原始源数据下载、执行日志 |
| `api6_fixed_cohort.tar.gz` | 新独立测评manifest：六域27,695题的完整inputs/labels及三份元数据 | KuaiRand、逐题模型预测 |
| `api6_canonical_audit.tar.gz` | 新独立测评manifest：56个分片及DATA_COMPLETE、per-row bridge、data audit，补齐原canonical审计闭包 | API请求或响应、执行日志 |

逐文件列表、原路径、字节数、SHA及HF提交见[ASSET_MANIFEST.json](training/ASSET_MANIFEST.json)。恢复文件的内部软链已按相同字节存成常规文件；原COMPLETE内容不变。

原基模必须使用`Mapika/decider-2b` v8，revision `7789eb65d5cf519737608e218fa88819bddea0af`；manifest列出19个基模文件校验。不要用最新main、RL版或另一Qwen权重代替。基模未重复镜像到HF交接仓库。PEFT另需`base_model.legacy_config_alias`列出的config-only兼容路径，复制原config字节即可，无需第二份权重。

只接四组RL不需要重做SFT：SFT4375就是初始化和冻结参考。若要重做SFT，210k缓存另在原服务器，见训练交接文档；它不在此次必需RL数据包内。

## 3. 恢复训练前的硬边界

1. 先确认本项目旧进程均已停止；其他人的作业不在本任务范围。
2. 旧显卡分配已经释放，**旧2d45 claim和continuous-owned交接资格已失效**。不得改旧时间、伪装显卡编号或复用过期准入。
3. 新资源按授权协议重新确认至少600秒、六次观测的空闲资格，再做真实UUID和启动前准入；不要后台抢占或停止他人进程。
4. 原noRHFC训练配置记录6/7卡，暂停前部分推理记录本机4/5及UUID。换卡时要保留部分输出与原来源，按验证器要求显式恢复/重算；不能只改`CUDA_VISIBLE_DEVICES`就跳过配置校验。
5. `training/recovery/transport_v3_*`是待真实GPU验收的代码候选。CPU测试、静态审查、已有step2590不是新GPU恢复成功证明。尤其旧owned计划暂停后不可直接执行。
6. 参考始终为SFT4375。保留原Adam、scheduler、两rank RNG、global batch48、每轮124,316题、固定端点与全部分母；不得按测试成绩选模型或删难例。

原队列以epoch为外循环、四组为内循环。补完noRHFC epoch1后应先跑其余三组epoch1；不是直接跳到noRHFC epoch2。

## 4. API测评恢复

根目录的`benchmark.py`与`src/usersim_eval/`为标准库实现。固定六域包括Books、Movies、Google Local、KuaiRec、MIND、Tenrec；不含KuaiRand。消融的七域测试另含KuaiRand，不能混淆总数。

完整六域数据和GT在原服务器合法持有的本地包中，并已为本人授权私有备份建立独立测评交付。Git与HF训练包不包含MIND/Tenrec文本或可逆token缓存；测评内容仅通过新的私有测评manifest交付，不额外公开再分发。获取和使用边界见[DATA_SOURCES.md](DATA_SOURCES.md)。仅下载当前官方原包，不一定能重建既有镜像/抽样的精确UID；比对现有参考前必须通过固定hash和完整覆盖检查。

```bash
python benchmark.py run --inputs /data3/lyq/usersim_api_benchmark_20261123/data/inputs.jsonl --config configs/my_model.json --out outputs/my_model --dry-run
python benchmark.py run --inputs /data3/lyq/usersim_api_benchmark_20261123/data/inputs.jsonl --config configs/my_model.json --out outputs/my_model
python benchmark.py score --inputs /data3/lyq/usersim_api_benchmark_20261123/data/inputs.jsonl --labels /data3/lyq/usersim_api_benchmark_20261123/data/labels.jsonl --predictions outputs/my_model/predictions.jsonl --expected-hashes data/EXPECTED_HASHES.json --references references/decider_references.json --out outputs/my_model/metrics.json
```

先复制并填写真实供应商配置；模型ID不预设为未经验证的“GPT6”。密钥只放环境变量。模型只看到冻结历史、候选、问题和选项，GT只在评分时读取。只有正式`run`会调用收费API。

Acc/F1按硬答案；H-Pearson/Spearman用硬选项数值；E指标需要真实完整概率，不能用自报置信度或one-hot冒充。pending需续跑；invalid保留分母；不静默截断历史或按GT调prompt。

## 5. 代码与状态边界

- `training/project/`：原科学源码快照；[SOURCE_PINS.json](training/SOURCE_PINS.json)逐文件记录原hash。
- `training/campaign/`：原预声明配置和协议，保留绝对路径身份。
- `training/recovery/`、`training/collection/`：恢复/准入/回收源码；不是已启动的服务。
- `results/`：聚合结果快照，不含逐题预测、训练日志或API响应。
- 原完整执行回执、逐题输出、optimizer状态与服务器环境仍在原路径；其中恢复必需状态另已放私有HF模型包。

仓库不含凭证、执行日志、原始2B权重或真实六域测试集。第三方代码和数据保留原来源与适用条件；私有交接不授予额外公开再分发许可。
