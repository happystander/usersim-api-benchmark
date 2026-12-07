# Qwen3-8B 引导训练与评测

GRM、Decider SFT4375、Decider RL4 三组分别从同一套 **Qwen/Qwen3-8B** 后训练权重开始。模型大小与画像基线的生成模型对齐。训练时用冻结教师已缓存的四候选奖励，评测时由训练后的 8B 学生独立作答。

## 固定协议

| 项目 | 设置 |
| --- | --- |
| 训练域与数量 | Amazon Books 8,256、Amazon Movies & TV 2,612、Google Local NY 37,151，共 48,019 题 |
| 验证和测试 | 3,358 道归档验证题、16,495 道固定四选一测试题。训练这一阶段不使用验证或测试标签 |
| 采样 | Qwen 原生思考，每题采样 6 次，温度 1、top-p 1，输入上限 8,192、新增上限 512 |
| GRPO | 全参数，组内奖励标准化，token 级比率裁剪 0.2，冻结初始化参考 KL 0.001，AdamW 恒定学习率 1e−6，seed 42 |
| 有效批量 | 每 rollout 512 道提示与 3,072 个回答，每更新 128 道提示与 768 个回答 |
| 预算 | 2 epoch，每轮 376 次更新。比较端点 step376、step440、step752 |
| 教师奖励 | GRM 使用缓存的原始 1–10 分。两个 Decider 权重各以温度 1 计算 1–5 分的概率加权期望。无效学生答案奖励为 0 |
| 训练节点 | 建议同一节点至少 4 张 80 GB GPU。FSDP1 FULL_SHARD，vLLM TP 4 是首次试跑配置 |

准备器校验三组的 (\mathrm{UID}\)、数据域、输入摘要、完整提示和顺序逐题一致。教师身份、封存奖励与各组输出目录由各自配置绑定。公开学生模型从仓库的固定 revision 获取，权重和 tokenizer 逐文件验 SHA-256。

## 1. 在新服务器准备

以下命令从交接目录执行，`assets` 是私有 HF 资产还原后的目录。安装训练环境需要兼容 CUDA 的 NVIDIA 驱动，使用同一 Python 环境执行 `torchrun` 与离线评测。`requirements-student.txt` 固定 PyTorch 2.8.0、TRL 0.24.0、Transformers 4.57.3、Accelerate 1.11.0、vLLM 0.11.0。SFT4375 奖励使用另一套 Decider 环境。 [交接入口](README.md)

```bash
python -m pip install -r requirements-student.txt
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir assets/models/qwen3_8b
python -B code/train_qwen3_8b.py self-test
python -B code/train_qwen3_8b.py loss-probe
```

`--local-dir` 下载模型，使所有文件都在本地模型目录下。若使用已有的模型拷贝，传该目录即可。模型校验以本地字节 SHA-256 为准。 [Qwen3-8B 固定 revision](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

## 2. 小规模实卡验证和正式训练

使用这一节点上实际获分配的 GPU，且 `CUDA_VISIBLE_DEVICES` 必须与配置一致。首轮先用 32 道真实 RL4 提示做短 smoke，验证生成、更新和 step2 checkpoint 保存。该 smoke 与生产产物目录独立。交付时已经做了 CPU 校验，完整 8B GPU 运行仍待接手节点验证。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
python -B code/prepare_wmg8b.py --assets assets --model assets/models/qwen3_8b --output runs \
  --gpus "$CUDA_VISIBLE_DEVICES" --smoke
torchrun --standalone --nproc_per_node=4 code/train_qwen3_8b.py train --config runs/smoke/config.json
```

正式配置默认要求三套已封存 actor。若要先配置 GRM 与 RL4，使用 `--allow-pending-sft`。SFT 的产物目录应为 `assets/data/train/actors/sft4375`，其中有 `COMPLETE.json`、`reward_cache.jsonl` 和 `actor_inputs.jsonl`，等 SFT 缓存封存后可再次执行准备器生成第三组配置。

```bash
python -B code/prepare_wmg8b.py --assets assets --model assets/models/qwen3_8b --output runs \
  --gpus "$CUDA_VISIBLE_DEVICES"
for arm in grm rl4 sft4375; do
  python -B code/train_qwen3_8b.py check --config "runs/$arm/config.json" || exit
  torchrun --standalone --nproc_per_node=4 code/train_qwen3_8b.py train --config "runs/$arm/config.json" || exit
done
```

如果显存容纳困难，先在 smoke 上试跑相同 GPU 的其他 `--tp`（2 或 4）和 `--vllm-mem`。一旦通过验证，三组使用相同的布局和内存设置。新布局写入新的 `--output` 路径，避免覆盖绑定。四卡时每卡微批 1，累积 192 个微步。训练日志见各组 `train/training_metrics.jsonl`。三个比较端点都导出可推理的全权重，step440 额外保存恢复状态。用同一配置重启该组时传 `--resume-from runs/组名/train/checkpoint-440`。先核对保存空间，每组计划约 192 GB 量级，具体取决于 checkpoint 序列化。

## 3. 固定测试和指标记录

评测 pack 保留原三域 16,495 题的所有提示与候选顺序。生成使用相同短思考提示和严格 JSON 选择解析，温度 0、seed 42，每题生成上限 512。评测基座时把 `--model` 与 `--base-model` 都指向相同初始模型目录。评测已训练权重时 `--base-model` 仍指向固定初始模型，以使用相同的 tokenizer，`--model` 指向已封存的 step376、440 或 752。

```bash
PROMPTS=assets/data/eval/test_prompts.jsonl.gz
python -B code/eval_wmg8b.py check --prompts "$PROMPTS"
python -B code/eval_wmg8b.py generate --prompts "$PROMPTS" --base-model assets/models/qwen3_8b \
  --model runs/rl4/train/checkpoint-440 --gpu 0 --out runs/rl4/eval440
python -B code/eval_wmg8b.py score --prompts "$PROMPTS" \
  --labels assets/data/eval/test/labels.jsonl --predictions runs/rl4/eval440 --out runs/rl4/metrics440.json
```

生成与评分用独立进程。生成可加 `--resume` 从完整预测行接续。CPU 评分先验证匹配的 `COMPLETE.json` 和该生成进程正常退出的 `EXIT.json`，再读原标签，汇总整体和分域的 Accuracy、Macro-F1、无效输出数及选项位置 F1。无效输出留在分母中。任务目标是所选物品的位置，Pearson 和 Spearman 适用于另行评测的有序评分任务。
