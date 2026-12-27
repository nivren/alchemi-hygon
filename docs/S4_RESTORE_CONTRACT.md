# S4 候选契约

来源为 UPSTREAM_LOCK 中 Framework 0.4.0 和 Ops 0.6.0。9ee1a1a 的实现和测试用于迁移，旧实测结论不沿用。默认保持上游，显式 torch_reference 或已登记 HIP 策略才调用下列实现。无静默 CPU 回退、降精度或自动 HIP 选择。输入同设备，Torch 与 HIP 使用当前流。除模型训练外只验 eager 前向，不保证跨设备位级相同。

- S4.1 以 dynamics/base.py 的 FusedStage、ON_ADMISSION、ON_GRADUATE 和 reprime_pending 为准。快照须独立，退出体系冻结，重排保留体系身份，换入后按新位置刷新力，观察者使用活动掩码。
- S4.2 dynamics/integrators 的 NVE、Langevin 和 NHC 保留原单位、步序、随机状态与链状态。原子字段 [N,3]，批次图字段按 [B] 或 [B,1]，链按体系独立。仅修改声明的状态与输出。按测试覆盖 FP32/64、异构体系、掩码及重启。
- S4.3 models/mace.py 本地可信文件绕过下载，保留远程名称解析和 train 语义。推理冻结参数，训练力损失须反传到参数。保持周期全表及上游模型单位。
- S4.4 行晶格 [B,3,3]，显式应力转晶胞力、对齐与 FIRE/FIRE2 按张量契约写回。检查非正交有限差分、活动掩码、零步长下限及原子与晶胞联合更新。无效体积显式失败。
- S4.5 ASE BFGS 与上游 L-BFGS 分开。全 Hessian 维度为 3N 或 3(N+3)，异构体系分开存储，状态随体系 ID 重排。坐标 Å、能量 eV、力 eV/Å。对照 ASE、重启和步长约束，显式 HIP 求解器须检查状态、残差、正交性。空批次与非法形状按各入口校验，不截断。无自动阈值策略。

具体 dtype、布局、别名、空输入与错误边界以各函数声明和对应测试为准。验收范围见 S4 报告。

设备边界补充：Torch 参考 BFGS 在 HIP 上调用 torch.linalg.eigh 前发出 RuntimeWarning，该库可能同步并调用主机 LAPACK。显式 hip.bfgs-ase-rocsolver-v1 和 hip.bfgs-ase-jacobi-streams-v1 均为 FP64、连续存储、仅前向。Jacobi 多尺寸分组由 Torch 适配层管理两个工作流，事件衔接调用方当前流，失败不切换求解器。设备验证仅限报告中的版本和样例。

重启边界：Langevin 单独保存 rng_step_offset，旧状态缺失时使用 step_count。NHC 参考路径验证链长、Yoshida 阶数和逐图自由度，默认 Warp 走上游序列化。温度重绑以 K 为输入，速度乘以温度比平方根，NHC 的 Q 和链速率同步变换。Batch、模型和 Hook 状态由调用者另行保存。
