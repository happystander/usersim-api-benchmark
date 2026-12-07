# Qwen3-8B 奖励引导训练交接

这次实验从同一份后训练版 `Qwen/Qwen3-8B` 初始化三个学生。每组使用冻结教师为同一批候选预计算的奖励，在相同数据和更新预算下做全参数 GRPO。训练结束后由学生独立完成固定的三域四选一推荐题。

## 下载与入口

在接手服务器使用有私有数据仓库访问权限的 Hugging Face 账号登录。系统需安装 `zstd`。以下命令将固定资产解包到 `assets/`，同时下载并校验两个公共模型。下载和校验只在 CPU 上执行。

```bash
git clone --branch main git@github.com:happystander/usersim-api-benchmark.git
cd usersim-api-benchmark/wmg_qwen3_8b
python3 -m pip install huggingface_hub
hf auth login
HF_DATA_REVISION=$(python3 -c 'import json; print(json.load(open("RELEASE.json"))["hf_revision"])')
python3 -B code/fetch_assets.py --revision "$HF_DATA_REVISION" --out assets \
  --models qwen3_8b decider_v8
```

- [SFT4375 奖励续算与合并](RESUME_SFT4375.md)
- [8B 训练、恢复与固定评测](TRAIN_AND_EVAL.md)
- [固定 HF revision 和资产校验信息](RELEASE.json)

可以在只负责训练的节点传入 `--skip-eval-labels`，再在负责 CPU 评分的节点按同一 revision 取得标签。已有公共模型可以使用经过 SHA-256 验证的本地副本。

## 1. 接手时的状态

| 组别 | 奖励 | 交接状态 |
| --- | --- | --- |
| GRM | 冻结 `BBQGOD/DeepSeek-GRM-27B` 对同题四候选的原始 1–10 分 | 48,019 题的训练缓存已就绪 |
| SFT4375 | 冻结 Decider v8 SFT step4375，以温度 1 计算每候选五档概率的期望评分 | 两个分片分别保留 61,380 与 61,608 条，尚需补 69,088 条候选分数 |
| RL4 | 冻结 Decider v8 联合 Scheme B RL4 step10360，采用与 SFT4375 相同的期望评分公式 | 48,019 题的训练缓存已就绪 |

三个 8B 学生均未开始训练。SFT 奖励的源服务器作业已于 2026-12-07 17:33（北京时间）暂停。交接只使用原任务落盘的完整记录。继续时在接手服务器续算并合并，无需登录源服务器。

## 2. 数据和模型

固定数据来自 Amazon Reviews 2023 5-core 的 Books、Movies and TV 和 Google Local 2021 的纽约评分。每题有时间顺序的用户历史、一件真实后续交互物品和三件同域训练目录的候选。干扰项排除已见物品并限制首次出现时间，选项位置在域内与划分内近似均衡。用户在训练、验证、测试之间隔离。保留原始题目、候选排列、标签和短思考提示的字节，解压后逐文件校验。

| 域 | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Books | 8,256 | 1,032 | 2,985 |
| Movies | 2,612 | 326 | 3,510 |
| Google Local NY | 37,151 | 2,000 | 10,000 |
| 合计 | **48,019** | **3,358** | **16,495** |

| 资产 | 来源与用途 |
| --- | --- |
| Qwen3-8B | 官方 `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`，五个 safetensors 分片。三组全参训练共享同一份初始化和冻结参考 |
| Decider v8 | 官方 `Mapika/decider-2b@7789eb65d5cf519737608e218fa88819bddea0af`，按原模型锁校验。用于继续 SFT4375 的候选打分 |
| Decider 两个 adapter | SFT4375 和 RL4 step10360 权重随私有资产交付。RL4 原奖励已完成 |
| DeepSeek-GRM-27B | 官方 `BBQGOD/DeepSeek-GRM-27B@896978bf3f7bf4f818e6cb0981664a4ad1dc4b14`。学生直接读取封存奖励 |
| 原始数据来源 | UCSD Amazon Reviews 2023 与 Google Local Data 2021。用于复核原数据来源，运行本实验使用交付的固定划分 |

完整数据和教师 adapter 在 [私有 Hugging Face 数据仓库](https://huggingface.co/datasets/happystander/wmg-qwen3-8b-handoff-20261207)。代码和运行说明在 [GitHub 交接目录](https://github.com/happystander/usersim-api-benchmark/tree/main/wmg_qwen3_8b)。使用 `RELEASE.json` 锁定的 HF commit，所需文件、恢复路径、SHA-256 和用途见资产 manifest。测试标签与推理提示分开，训练与教师评分只使用 `data/train/` 下的输入和缓存。评测生成进程只读固定测试提示，CPU 评分才读取测试标签。

原料来源见 [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) · [Google Local Data 2021](https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/)。模型发布页见 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) · [Decider v8](https://huggingface.co/Mapika/decider-2b/tree/7789eb65d5cf519737608e218fa88819bddea0af) · [DeepSeek-GRM-27B](https://huggingface.co/BBQGOD/DeepSeek-GRM-27B/tree/896978bf3f7bf4f818e6cb0981664a4ad1dc4b14)。

## 3. 完成交接的顺序

1. 下载固定资产和两个公共模型，并在目标服务器通过 SHA-256 校验。
2. 从现有两份 SFT 奖励日志的末尾续算，完成固定的 192,076 个候选评分，再合并成学生可用缓存。
3. 在目标服务器用同机四张 80 GB 卡验证一次 8B 前向、采样、反向和 checkpoint。8 张 48 GB 卡是另一种待验证的布局。为三组选择同一布局和生成参数。
4. 生成三个生产配置，执行相同预算的全参数 GRPO。装有一套四卡时串行训练，有三套独立资源时可以并行。
5. 评测三个预定端点，分别记录三域与全量准确率、Macro-F1、无效回答数。评测使用固定的 16,495 道题。

### 共同超参数

| 参数 | 设置 |
| --- | --- |
| 训练集及步数 | 48,019 道唯一训练题，每轮补齐到 48,128 题次，2 epoch，共 752 次更新 |
| 采样 | 每题 6 个回答，温度 1，top-p 1，保留原生短思考，最多输入 8,192 / 生成 512 token |
| 优化器 | AdamW，恒定 LR `1e-6`，weight decay 0，梯度裁剪 1，seed 42 |
| GRPO | 组内奖励标准化，token 比率 clip `0.2`，初始学生参考 KL `0.001`，`num_iterations=1` |
| 批量 | 512 题每采样批、128 题每次更新，四卡微批 1、梯度累积 192，有效更新批量 768 个回答 |
| 并行 | BF16 开启梯度检查点，FSDP1 FULL_SHARD，vLLM 组内张量并行 |
| 保存 | step376、440、752 导出完整评测权重，step440 额外保存可恢复的 FSDP 与优化器状态 |

格式有效的回答按解析到的 A–D 查询对应缓存奖励，格式失败得 0。SFT4375 与 RL4 都使用 $\sum_{r=1}^5 r\,p(r\mid H,a)$。GRM 保存原始分值和已有回退记录。

## 4. 目标机环境

建议为学生训练与 Decider 奖励评分建立两个独立环境。原训练运行在 Python 3.10、PyTorch 2.8.0、Transformers 4.57.3、TRL 0.24.0、vLLM 0.11.0 和 Accelerate 1.11.0。Decider 原评分运行在 Python 3.12，Torch 2.8.0、Transformers 5.17.0、PEFT 0.21.0。具体依赖见 `requirements-student.txt` 和 `requirements-decider.txt`。在目标机器上根据本机驱动选择兼容的 Torch/vLLM CUDA wheel 并运行 GPU smoke。只要使用相同锁定实现和实验参数，目标目录与 GPU 编号可以变更。

三组模型权重与恢复状态按约 **600 GB** 预留。公共学生与 Decider 权重约 20 GB，输入文件要为解压后的 JSONL、奖励分片及测试输出留出额外空间。现有 GPU 训练环境移植后需先确认 FSDP、vLLM 采样、保存和恢复都可用。交接时已做 CPU 数据和代码检查，8B 全参训练的实际 GPU 吞吐仍待目标机验证。
