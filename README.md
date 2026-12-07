# UserSim：训练与API测评交接

**2026-12-03：所有训练、GPU测评、显卡观察与自动接续均已暂停。** 下载、验证和测试不会自动恢复任务。

先读 **[HANDOFF.md](HANDOFF.md)**，再按任务进入：

**noRHFC epoch1 因 `rhfc_prepare/data_no_rhfc/manifest.json` 原路径缺失而失败：** 直接按[专用恢复步骤](docs/NO_RHFC_EPOCH1_RECOVERY.md)下载原训练包并恢复完整依赖。新增 OOD/API 包不含这 38 个 noRHFC 文件；它们已在 `usersim-training-handoff/train_native.tar.gz`。不要修改 checkpoint 配置或 seal。本次另已完成遮蔽原数据路径的隔离冷恢复验证。

**交接缺件修复：** [修复与完整恢复步骤](docs/HANDOFF_REPAIR_20261203.md)补齐旧包遗漏的七域 OOD 缓存和六域 API 固定题集。测试数据仍不进 Git；用户确认具相应权限后，仅在本人私有 HF [happystander/usersim-evaluation-handoff](https://huggingface.co/datasets/happystander/usersim-evaluation-handoff)备份，不额外公开或向第三方再分发。

| 任务 | 文档 | 代码 | 当前进度 |
|---|---|---|---|
| 四组RL组件消融及七域／三域A-C测评 | [TRAINING_HANDOFF](docs/TRAINING_HANDOFF.md) | [training/project](training/project)、[恢复候选](training/recovery/PAUSED_READ_FIRST.md) | noRHFC step2590；七域完成；native部分；其余三组未训练 |
| 大模型API behavior benchmark | [API_BENCHMARK_HANDOFF](docs/API_BENCHMARK_HANDOFF.md) | [benchmark.py](benchmark.py)、[src/usersim_eval](src/usersim_eval) | 固定六域27,695题／9任务；代码就绪，当前未运行API |
| 三组 Qwen3-8B 引导训练 | [8B 接手入口](wmg_qwen3_8b/README.md) | [训练、续算与评测代码](wmg_qwen3_8b/code) | GRM 与 RL4 奖励齐备，SFT4375 已暂停于 122,988 / 192,076 条，三组学生待启动 |

训练数据在私有HF [happystander/usersim-training-handoff](https://huggingface.co/datasets/happystander/usersim-training-handoff)，SFT4375 LoRA与step2590完整恢复包在 [happystander/decider-usersim-handoff](https://huggingface.co/happystander/decider-usersim-handoff)。账户用户名happystander，显示名luyuqi。

```bash
python -m pip install huggingface_hub
hf auth login
python tools/fetch_training_assets.py --manifest training/ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets --include-checkpoints
python tools/fetch_training_assets.py --manifest evaluation/EVALUATION_ASSET_MANIFEST.json --output-dir /data3/lyq/usersim_handoff_assets
```

训练／checkpoint 的固定HF commit、压缩包及逐文件SHA由[ASSET_MANIFEST](training/ASSET_MANIFEST.json)约束；三个测评包由独立[EVALUATION_ASSET_MANIFEST](evaluation/EVALUATION_ASSET_MANIFEST.json)约束。两次下载使用同一输出根，解压到其legacy-layout，不写原路径，不启动模型。旧训练 manifest 的 excluded 记录原交付范围，不能据此忽略新的测评 manifest。原始2B权重从manifest固定的Mapika/decider-2b v8 revision另取。

API测评运行和评分仅需Python≥3.10标准库。原服务器完整六域目录为`/data3/lyq/usersim_api_benchmark_20261123`；新机可通过上述独立私有测评 manifest 取得相同27,695题及canonical审计依赖。七域native缓存为31,695题，API六域不含KuaiRand，二者不能混称。详见[数据来源与限制](DATA_SOURCES.md)、[完整API说明](API_BENCHMARK_README.md)、[公平比较协议](COMPARABILITY.md)。

```bash
python benchmark.py preview --inputs examples/synthetic_inputs.jsonl
python -m unittest discover -s tests -v
```

完整训练环境版本见[ENVIRONMENT.json](training/ENVIRONMENT.json)。冻结科学源码保留原绝对路径和hash，**不是克隆后即可在任意新路径直接启动的训练工程**；同服务器可复用现有环境，新机布局与恢复边界见交接文档。旧continuous allocation已因暂停失效；CPU审查的V3候选不能直接当生产启动许可。

本仓库包含代码、配置、协议、合成样例、校验清单和聚合指标；**不包含执行日志、密钥、模型权重、真实逐题测试数据或逐题预测**。来源与许可见[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md)。
