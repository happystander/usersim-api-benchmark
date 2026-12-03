# 2026-12-03 交接缺件修复与恢复步骤

本次修复交付依赖，**不恢复训练、GPU评测、API调用或显卡监控**。所有任务继续保持用户暂停状态。

旧交接存在三个实际阻断：训练包排除了两个七域OOD缓存；新机缺少checkpoint配置引用的原绝对路径；API代码存在，但没有完整固定题集。下面分别补齐数据、路径和只读验证。不能把下载成功、合成测试通过或路径恢复成功称为完整实验端点。

**如果当前只卡在 noRHFC epoch1 的 `rhfc_prepare/data_no_rhfc/manifest.json`：** 先走[专用三步恢复](NO_RHFC_EPOCH1_RECOVERY.md)。该目录的 38 个文件在原训练包 `train_native.tar.gz`，不在新增测评包中；仅执行本页测评 manifest 的下载命令不能解决这个依赖。

## 先取得本次main交接版本

本次修复发布在`main`；远端`origin/HEAD`仍指向旧API版`master`，不能假定默认clone已经取得完整交接。首次下载明确指定分支：

```bash
git clone --branch main git@github.com:happystander/usersim-api-benchmark.git
cd usersim-api-benchmark
```

已有checkout先保留未提交修改（提交或stash），然后更新；不要用reset丢弃本地工作：

```bash
git fetch origin
git switch main
git pull --ff-only origin main
```

这些步骤不修改远端默认分支，也不覆盖`master`。后面的命令均在更新后的仓库根目录执行。

## 1. 新增资产与使用范围

用户确认具相应权限后，本次仅将既有数据备份至本人私有HF仓库`happystander/usersim-evaluation-handoff`，不通过SSH交付、不把真实内容放进Git，也不额外公开或向第三方再分发。该备份不改变上游数据权利，详见[DATA_SOURCES](../DATA_SOURCES.md)。

三个压缩包固定HF revision：`1e9c8539b1330e20753966cec99723810ce66971`。独立入口为[evaluation/EVALUATION_ASSET_MANIFEST.json](../evaluation/EVALUATION_ASSET_MANIFEST.json)；HF中manifest更新提交为`de7de9d87212421b413962356a2345f5f8b0b0e0`。下载器使用各bundle记录的archive revision，不依赖浮动main。

| 包 | 内容与固定队列 | 文件数 | 压缩字节数 |
|---|---|---:|---:|
| `ood7_native_caches.tar.gz` | 七域31,695题的两个原native缓存，保留原COMPLETE和全部payload | 13 | 286,417,399 |
| `api6_fixed_cohort.tar.gz` | 六域27,695题的完整inputs/labels和三份元数据 | 5 | 139,052,634 |
| `api6_canonical_audit.tar.gz` | 原canonical审计需要的56个分片、DATA_COMPLETE、per-row bridge和data audit | 59 | 131,346,456 |

77个成员均为常规文件，压缩合计556,816,489字节，未压缩文件合计2,282,681,700字节。逐文件与逐包SHA见manifest。七域OOD包含KuaiRand；六域API不包含KuaiRand，两者有重叠，不能相加为独立题数。

旧`training/ASSET_MANIFEST.json`的`excluded`反映旧训练包的真实范围；此次测评内容通过独立manifest补交，不把旧包改称原本完整。训练缓存、SFT参考及checkpoint仍从原训练／模型仓库获取。

## 2. 下载到同一个输出根并校验

以下命令在Git仓库根目录执行。只下载、解压和校验，不启动模型。HF登录需使用获准访问本人私有备份的身份；不要把token写进命令、仓库或文档。

```bash
python -m pip install huggingface_hub
hf auth login
export USERSIM_ASSETS=/data3/lyq/usersim_handoff_assets

python tools/fetch_training_assets.py \
  --manifest training/ASSET_MANIFEST.json \
  --output-dir "$USERSIM_ASSETS" --include-checkpoints

python tools/fetch_training_assets.py \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --output-dir "$USERSIM_ASSETS"

python tools/fetch_training_assets.py \
  --manifest training/ASSET_MANIFEST.json \
  --output-dir "$USERSIM_ASSETS" --include-checkpoints --verify-only

python tools/fetch_training_assets.py \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --output-dir "$USERSIM_ASSETS" --verify-only
```

两次下载使用**同一输出根**；里面直接包含`legacy-layout/`。`--verify-only`不联网，必须在下载和解压后运行。下载器固定远端commit，核压缩包与全部成员SHA，并只提取allowlist中的常规文件。输出仍在指定目录内，不会自动占用原绝对路径。

**API测评与本次CPU checkpoint只读预检可跳过基座权重下载。** 静态config及兼容alias已由Git中的固定清单提供；CPU修复不会加载或要求约3.78GB基座权重。后续真正进行模型推理／训练时才需要另取固定v8，不能拿最新main或其他模型代替：

```bash
export USERSIM_BASE=/data3/lyq/usersim_decider_v8
hf download Mapika/decider-2b \
  --revision 7789eb65d5cf519737608e218fa88819bddea0af \
  --local-dir "$USERSIM_BASE"
```

若已下载这份基座，可向后面的路径工具命令额外添加`--base-model-dir "$USERSIM_BASE"`，按训练manifest核验并恢复19个基座文件；这是可选步骤，不是CPU预检或API任务前提。仅下载不等于GPU环境已兼容。API固定导出测评本身不需要模型权重、tokenizer或GPU。

## 3. 恢复原路径：先dry-run，再按允许范围apply

旧checkpoint和数据manifest保留原绝对路径。**不要修改`run_config.json`、`manifest.json`或`COMPLETE`来绕过哈希检查。** 工具默认仅输出计划，不改文件：

```bash
python -B tools/restore_legacy_paths.py \
  --manifest training/ASSET_MANIFEST.json \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --assets-dir "$USERSIM_ASSETS" \
  --report /data3/lyq/usersim_restore_dryrun.json
```

检查JSON的源路径、目标路径和行动列表；默认状态应为`DRY_RUN_NO_CHANGES`。它也读取Git中固定的`training/LEGACY_STATIC_FILES.json`，恢复所需小配置的原字节。`--report`必须指向一个不存在的新文件，不覆盖旧报告。

仅当报告中的目标确实属于本任务时，显式应用相同范围：

```bash
python -B tools/restore_legacy_paths.py \
  --manifest training/ASSET_MANIFEST.json \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --assets-dir "$USERSIM_ASSETS" \
  --allow-prefix /data2/lyq/laya_usersim/laya_usersim \
  --allow-prefix /data3/lyq/decider_component_ablations_20261201 \
  --allow-prefix /data3/lyq/usersim_api_benchmark_20261123 \
  --apply \
  --report /data3/lyq/usersim_restore_applied.json
```

`--apply`必须配显式`--allow-prefix`。工具只修复获准范围内缺失的路径，拒绝冲突，不覆盖其他目录；需要严格路径身份的source caches使用常规文件，不能随意把整棵根目录替换为软链。成功报告应为`PATHS_VERIFIED`且`verified_legacy_files == verified_input_files`。

原服务器已有全部路径时，可在相同命令额外加`--require-no-actions`做零写入验证；新接收机真正需要恢复路径时不要加此flag。上述报告只证明路径与字节身份；`scientific_validator_run=false`，不是科学checkpoint验证、更不是GPU迁移证明。

## 4. API固定队列和canonical全题审计

不需要先恢复原绝对路径即可在解压根检查API数据：

```bash
export USERSIM_API_ROOT="$USERSIM_ASSETS/legacy-layout/data3/lyq/usersim_api_benchmark_20261123"

python benchmark.py validate \
  --inputs "$USERSIM_API_ROOT/data/inputs.jsonl"

python audit/verify_data.py --root "$USERSIM_API_ROOT"

PYTHONPATH=src python -m unittest discover -s tests -v
```

canonical审计需要**两个API包**，只下载inputs/labels不能通过全部检查。它核对27,695题的完整覆盖、分片精确恢复、UID/GT/native bridge一致、上下文和逐行hash、逐任务类均衡及27,695条native-token round-trip收据，输出聚合`audit/INDEPENDENT_DATA_VERIFICATION.json`。检查只读真实输入，审计报告写在此解压目录，不调用API、不初始化GPU。

生成时只给`inputs.jsonl`，评分时才读取`labels.jsonl`。按[API交接](API_BENCHMARK_HANDOFF.md)另填真实模型配置并获得后续执行授权；本次下载和审计不启动收费调用。Acc/F1与硬预测H相关性可以比较；期望E相关性仍要求完整真实选项概率，不能用自报概率代替。

## 5. noRHFC checkpoint只读预检及边界

原`no_rhfc` epoch1 checkpoint的`run_config.json`会重新哈希原路径`/data3/lyq/decider_component_ablations_20261201/rhfc_prepare/data_no_rhfc/manifest.json`。第3节恢复相同文件字节，不能通过修改cfg来修复。科学预检应使用原验证器`validate_checkpoint(checkpoint, config=None)`，核验COMPLETE、完整payload和原依赖，保持只读，不构造新的训练cfg。

以下命令需要按[训练环境](../training/ENVIRONMENT.json)准备的Python环境（包含NumPy、PyTorch等CPU导入依赖）。用该环境中的`python`执行；不会加载模型或初始化CUDA。`--canonical-stage-dir`指定一个新的审计目录，避免覆盖既有审计回执：

```bash
python -B tools/preflight_handoff.py \
  --manifest training/ASSET_MANIFEST.json \
  --manifest evaluation/EVALUATION_ASSET_MANIFEST.json \
  --assets-dir "$USERSIM_ASSETS" \
  --rating-cache "$USERSIM_ASSETS/legacy-layout/data2/lyq/laya_usersim/laya_usersim/data/processed/decider_rating_ood_hist50_capped10k_8k_v1" \
  --usersim-cache "$USERSIM_ASSETS/legacy-layout/data2/lyq/laya_usersim/laya_usersim/data/processed/decider_usersim_ood4_20261009/native/combined" \
  --api-root "$USERSIM_API_ROOT" \
  --canonical-stage-dir /data3/lyq/usersim_handoff_preflight/api_audit_new \
  --checkpoint "$USERSIM_ASSETS/legacy-layout/data3/lyq/decider_component_ablations_20261201/runs/no_rhfc/train/checkpoints/step_00002590" \
  --legacy-path-report /data3/lyq/usersim_restore_applied.json
```

完整JSON输出到stdout，可另存为新的本地回执；没有`--report`参数。在真实通过前，只报告路径已验证，不能把它写为checkpoint科学验证成功。只有API任务时可选择`--bundle api6_fixed_cohort --bundle api6_canonical_audit`，显式提供`--api-root`和新的`--canonical-stage-dir`；不要用API-only通过代替完整训练依赖预检。

**只读`config=None`检查通过不等于跨GPU续训迁移通过。** 旧配置记录的physical GPU、原UUID、全局batch、optimizer/RNG/cursor与新的production配置比较仍遵循[训练交接§8.3](TRAINING_HANDOFF.md#83-epoch2的硬阻断)。旧allocation与claim已失效，不能凭旧资格启动，也不能仅改`CUDA_VISIBLE_DEVICES`继续。

## 6. 什么才算修复完成或实验完成

数据交付完成需要固定HF对象可读、三个压缩包及77成员逐一校验，API canonical审计通过；原路径修复还需要对应路径报告和独立checkpoint只读预检。这些都不会生成模型预测，也不会更新实验指标。

每个arm–epoch仍需2个OOD作业＋12个三域A/C自然推荐作业全部完成、各指标和自然退出血缘齐全，才能封14/14端点。原暂停时为10/14推理、9/14含指标的阶段，完整arm–epoch端点0/16；此次补交不改变这些结果。用户未解除暂停前，不恢复训练、GPU测评、显卡监控或API调用。


## 7. 本次实际验收

以下检查已在原服务器完成，使用新HF下载并解压的副本；不是接收机独立验收，也没有启动GPU或模型API。

| 检查 | 结果 |
|---|---|
| 新增三个私有HF包 | 固定revision可读，77/77文件大小和SHA全部通过 |
| 六个包的解压副本 | 561/561文件SHA通过 |
| 两个真实OOD cache loader | 16,495＋15,200题，通过原payload哈希与结构验证 |
| API真实固定题集＋canonical审计 | 27,695题、6域、9任务、56分片，完整覆盖通过 |
| 原路径依赖 | 484个训练依赖＋3份Git静态配置原字节通过，零恢复写入 |
| 新下载noRHFC epoch1/step2590 | 原`validate_checkpoint(config=None, epoch=1, require_production=True)`通过，COMPLETE未改 |
| 回归测试 | 87/87通过 |

数据检查和checkpoint检查为两次独立CPU调用；聚合结果见[VERIFICATION_SUMMARY.json](../VERIFICATION_SUMMARY.json)。新机器仍须执行第3、5节验收，原服务器已有路径通过不能替代接收端路径权限、依赖和后续跨GPU恢复检查。完整实验端点仍为0/16，本次没有新增模型测评指标。

随后补做真正隔离的冷恢复：空根 namespace 中未挂载原数据 `/data2`、`/data3`，仅提供 Python 运行时、Git 与 HF 下载副本；487 个目标文件起初均缺失。现有恢复工具重建全部依赖后，原 `validate_checkpoint(config=None, epoch=1, require_production=True)` 通过，COMPLETE SHA 仍为 `95d45d3b94855d7ce42c17ad44715b62446131bce8ec8e1b42f88326007ebfa8`。这证明资产与恢复流程可在没有原数据的环境中闭合，接收端仍须实际执行恢复并具备相应目标路径权限。
