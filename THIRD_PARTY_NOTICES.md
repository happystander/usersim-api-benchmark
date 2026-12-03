# 来源与许可说明

本仓库包含本项目训练/评测代码及冻结的第三方依赖代码快照，不为上游代码或数据重新授予统一许可。

- Decider：`Mapika/decider-2b`，v8，revision `7789eb65d5cf519737608e218fa88819bddea0af`；原基模和模型文件hash见`training/ASSET_MANIFEST.json`与模型锁。原权重从其上游取得，不放Git。
- Backbone：Qwen3.5-2B-Base；具体实际模型身份以Decider模型锁为准。
- Amazon作者处理数据、SID及切分：`HappyPointer/SIDReasoner` revision `2575927501d3412100c02cd8921867ec1f60a4d4`，原Amazon.zip SHA `41ed9de461bcb01b406b2483ad2b43a128624eb26d790a1ee9c0108855782cc2`。本次HF是用户个人账号的私有复现存储，未声明取得额外公开再分发授权，不把代码许可套用为数据许可。
- 模型训练使用原本地LoRA及原数值源码；第三方代码已有头部及归属说明保留。
- API六域数据来源、固定镜像、再分发限制和引用见[DATA_SOURCES.md](DATA_SOURCES.md)。MIND/Tenrec真实数据不在Git或HF训练包中。

若要公开发布数据、改变使用范围或再分发第三方资产，应另行核对对应上游条件。本次交接不作额外权利授予。
