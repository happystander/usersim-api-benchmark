# 暂停后的恢复边界

2026-12-03用户要求暂停全部训练。本项目训练、推理、显卡观察、自动接续和回收进程均已停止，权重及数据保留。

这里是代码快照，不是启动批准。旧claim 2d45bfdfe342e8434ccd4993的连续持有状态已中断；不能复用旧时间戳、旧NVML准入或旧continuous-owned证明。新agent应先读../../docs/TRAINING_HANDOFF.md（仓库根目录的docs/TRAINING_HANDOFF.md），重新核空闲资源和任务身份。

V3 owned及production候选只有CPU测试/审查，未执行真实双GPU恢复诊断。历史候选针对旧allocation，暂停后不能原样放行生产；需适用的新资源计划、真实smoke4→6、2590 restore-only、完整进程树终态证明和新的root登记。原数学源码未修改。

同服务器的原配置和全部原始回执还在/data3/lyq/decider_component_ablations_20261201；Git不携带它们的执行日志。不要把本仓库相对路径复制品误认为已恢复好的原绝对路径运行目录。
