# no_rhfc epoch1：修复训练数据绝对路径阻断

本指南只恢复依赖并进行 CPU 只读校验；训练仍保持暂停。请在最新 `main` 的仓库根目录，使用原训练环境的 Python，并以有权访问私有资产的身份登录 HF。

新增 `evaluation/EVALUATION_ASSET_MANIFEST.json` 只交付 OOD/API 测评数据，**不包含** `rhfc_prepare/data_no_rhfc`。该目录的 38 个文件已经在原训练包中：

| 项目 | 固定值 |
|---|---|
| HF dataset | `happystander/usersim-training-handoff` |
| 包 | `train_native.tar.gz` |
| HF revision | `ee63916f7ef8b5fb30f95038e3d3e78367b036a7` |
| 解压成员前缀 | `legacy-layout/data3/lyq/decider_component_ablations_20261201/rhfc_prepare/data_no_rhfc/` |
| 根 `manifest.json` | 25,845 字节 |
| 根 manifest SHA256 | `7fe55572cebf923e7151116dd6977e14516ce646242bae349c477b7af86d53f6` |

checkpoint 钉住的是上述目录在原服务器的**绝对路径**。仅下载或解压不会创建该路径；只补一个 manifest 也不够。原验证器会继续检查 canonical control、四轮索引、12 个来源缓存、来源及验证集元数据、初始化 adapter 和模型锁。此次核查得到 263 个数据／权重／配置路径，均已包含在原训练／checkpoint 包及 Git 静态配置中，另有 121 份冻结源码由 Git 提供并核验；38 个 noRHFC 文件已从真实 HF 固定包逐个核验 SHA。

## 1. 下载训练依赖和 checkpoint

以下目录必须位于仓库外；需要安装 `huggingface_hub` 并完成 `hf auth login`。不要只下载 evaluation manifest。

```bash
export USERSIM_ASSETS=/data3/lyq/usersim_no_rhfc_assets
export USERSIM_CHECKS="$(mktemp -d /tmp/usersim-no-rhfc.XXXXXX)"

python tools/fetch_training_assets.py \
  --manifest training/ASSET_MANIFEST.json \
  --output-dir "$USERSIM_ASSETS" --include-checkpoints
```

该训练 manifest 同时获取训练缓存、固定 SFT 参考以及两个 checkpoint，共 484 个文件。下载器固定 HF revision 并逐个核验 SHA，不启动模型。

## 2. 在原绝对路径恢复相同字节

```bash
python -B tools/restore_legacy_paths.py \
  --manifest training/ASSET_MANIFEST.json \
  --assets-dir "$USERSIM_ASSETS" \
  --allow-prefix /data2/lyq/laya_usersim/laya_usersim \
  --allow-prefix /data3/lyq/decider_component_ablations_20261201 \
  --apply \
  --report "$USERSIM_CHECKS/legacy_paths_applied.json"
```

先审查计划时可去掉 `--apply`，并将 `--report` 改成另一个新文件。正式成功报告应为 `PATHS_VERIFIED`，且 `verified_legacy_files == verified_input_files`；本清单通常为 487，即 484 个资产文件加 3 个 Git 静态配置。

工具保留 `run_config.json` 和全部 seal 的原字节，拒绝覆盖不同内容。严格的 source cache 路径使用常规文件；其他完整目录可能建立经过校验的 alias，因此恢复后请保留 `$USERSIM_ASSETS`。若原 `/data2`、`/data3` 前缀不可写，需让接收机管理员提供相应目录权限或隔离挂载布局；**不要修改密封 JSON、伪造报告或覆盖其他项目文件**。

## 3. 验证 epoch1 checkpoint

```bash
python -B tools/preflight_handoff.py \
  --manifest training/ASSET_MANIFEST.json \
  --assets-dir "$USERSIM_ASSETS" \
  --checkpoint "$USERSIM_ASSETS/legacy-layout/data3/lyq/decider_component_ablations_20261201/runs/no_rhfc/train/checkpoints/step_00002590" \
  --legacy-path-report "$USERSIM_CHECKS/legacy_paths_applied.json" \
  > "$USERSIM_CHECKS/checkpoint_preflight.json"
```

检查退出码为 0，JSON 中 `transfer`、`legacy_path_validation`、`checkpoint` 的 `status` 都是 `PASS`，并确认 `checkpoint.update == 2590`。该工具调用原 `validate_checkpoint(config=None, epoch=1, require_production=True)`，保持 seal 不变。

此次仅请求 checkpoint 检查，OOD/API 项为 `NOT_REQUESTED`、`full_handoff_preconditions_passed` 为 `false` 属于正确结果；它们不是本报错的依赖。CPU 检查不需要下载 OOD/API 数据或原基模权重；需要训练环境的 Python 依赖。正式 GPU 测评另需原 v8 基模、对应测评数据及运行环境。

## 已验证范围

除真实 HF 包成员核查外，已在 bwrap 空根环境进行冷验证：未绑定主机原 `/data2`、`/data3`，从空的路径布局运行上述恢复工具，创建 487 个依赖，再运行原 epoch1 production 验证器，退出码为 0。checkpoint COMPLETE SHA 保持 `95d45d3b94855d7ce42c17ad44715b62446131bce8ec8e1b42f88326007ebfa8`。

这证明交接资产可以独立闭合该依赖，不代表接收机已经恢复成功；接手 agent 仍须在自己的机器执行上述步骤。也不代表已完成 GPU 迁移、域外预测或任何 14/14 完整测评端点。完整恢复边界见 [交接修复指南](HANDOFF_REPAIR_20261203.md)。
