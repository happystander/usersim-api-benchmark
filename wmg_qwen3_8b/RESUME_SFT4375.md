# 接续 SFT4375 奖励分片

SFT4375 是冻结的 Decider 教师。它对每个原始候选分别输出 1–5 分 logits，以温度 1 取评分期望。接手时已有 **122,988 / 192,076** 条完整记录。分片 0 保留 61,380 条，分片 1 保留 61,608 条，分别还需生成 34,658 和 34,430 条。每个分片都绑定固定候选顺序与源模型，续跑时保持 `--n-shards 2`，允许把任一分片移到新的物理 GPU。

## 1. 教师运行环境

使用独立的 Linux x86-64 Python 3.12 环境。原评分运行采用 PyTorch 2.8.0 的 CUDA 12.8 构建、Transformers 5.17.0、PEFT 0.21.0 和 Flash Linear Attention 0.5.2。Triton 3.7.1 按原环境显式覆盖 PyTorch 默认版本。用锁定的上游 `causal-conv1d` wheel 保持 CUDA 扩展一致。 [causal-conv1d v1.7.0](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.7.0)

```bash
python3.12 -m venv .venv-sft-teacher
source .venv-sft-teacher/bin/activate
python -m pip install 'torch==2.8.0' 'numpy==1.26.4' 'safetensors==0.8.0' \
  'transformers==5.17.0' 'peft==0.21.0' 'accelerate==1.15.0' \
  'flash-linear-attention==0.5.2' ninja
python -m pip install --no-deps 'triton==3.7.1'
wheel='causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
curl --fail --location --output "$wheel" \
  'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
printf '%s  %s\n' 'a1fcd5d022b67ddfc9e1c291f890004c1c081a03d66b532f6eebe31219168e0e' "$wheel" | sha256sum -c
python -m pip install "$wheel"
```

## 2. CPU 验证和续跑

从交接目录 `wmg_qwen3_8b` 执行。`ASSETS` 指向主流程已还原的 HF 资产。资产内应有 `models/decider_v8` 的模型快照、`models/sft4375` 的五个封存 adapter 文件、`models/decider_model_lock.json`，以及解压后的 `data/train/rating_reward_inputs.jsonl`。评分器读取模型发布锁和所有权重校验值，校验每个 adapter 张量，并验证保留记录与候选、历史和原分片配置的对应关系。接续使用独立可写副本。

```bash
ASSETS="$PWD/assets"       # 如下载到其他位置，填实际绝对路径
WORK="$PWD/work/sft4375"
mkdir -p "$WORK"
for shard in 0 1; do
  mkdir -p "$WORK/shard$shard/output"
  for file in run_config.json loading_info.json rewards.jsonl; do
    target="$WORK/shard$shard/output/$file"
    if [ ! -e "$target" ]; then
      cp "$ASSETS/sft_partial/shard$shard/output/$file" "$target"
    fi
  done
  python -B code/sft/score_sft4375.py --assets "$ASSETS" \
    --n-shards 2 --shard-index "$shard" --out "$WORK/shard$shard/output" --verify-resume
done
```

两个独立进程各只需一张能运行冻结 Decider 的空闲 GPU。用新服务器实际分配的卡号设置 `WMG_SFT_GPU0` 和 `WMG_SFT_GPU1`。可以在两个终端分别运行下面的 `shard=0` 和 `shard=1`，也可以在同一张卡上依次运行。

```bash
shard=0                    # 第二个分片改为 1
gpu="$WMG_SFT_GPU0"         # 分片 1 使用 WMG_SFT_GPU1，单卡串行可复用同一张卡
test -n "$gpu" || exit 1
CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -B code/sft/score_sft4375.py --assets "$ASSETS" \
    --n-shards 2 --shard-index "$shard" --out "$WORK/shard$shard/output" --resume
```

两个分片都应正常退出，分别写出 `output/COMPLETE.json`，每片计 96,038 条。每次启动会校验已写入的记录。此前中断时如有一个未写完的末行，恢复只处理该末行。历史 `run_config.json`、记录哈希和原始加载收据作为溯源保留。当前服务器的模型位置和实际版本由 `portable_runtime.json` 绑定，PEFT 只在加载时映射原目录名。SFT 运行时不会读取真实评分标签。

## 3. 合并四选一训练奖励

合并器根据固定的评级输入和四选一 Train 数据，为每个样本按原顺序生成四个连续奖励，再复用 RL4 actor 的逐题提示文本。其输出是主训练准备程序消费的 SFT4375 actor。

```bash
python -B code/sft/merge_sft4375.py --assets "$ASSETS" \
  --shards "$WORK/shard0/output" "$WORK/shard1/output" \
  --out "$ASSETS/data/train/actors/sft4375"
```

合并通过时，`COMPLETE.json` 的 `n_queries` 应为 48,019，`n_candidate_rewards` 应为 192,076。`actor_inputs.jsonl` 和 `reward_cache.jsonl` 的 SHA256 都在同一收据。交接前已在 CPU 核验两份保留日志的 **122,988 条**完整记录及抽样原生 token 编码，并用迁移后的加载器验证冻结 SFT4375 的 **372 个 adapter 张量**。续跑 GPU 前向由接手服务器执行。
