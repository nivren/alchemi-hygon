# S3.1 可选依赖导入契约

来源为候选锁的 Framework v0.4.0、Ops v0.6.0。无 Warp、PhysicsNeMo 时可以导入数据类型、动力学基础类型、MACEWrapper、Hooks、训练与 Ops 命名空间。保留公开导出名和类身份。请求尚需专用组件的功能必须明确报缺失模块，不伪造算子、删除高级功能或改走其他设备。已安装组件的内部导入或初始化错误必须传播。

本阶段只隔离加载。保持 NVIDIA 默认依赖和执行语义，DCU 候选沿用 S1 显式依赖环境。测试无组件时的正负路径和安装后 wheel，实际存储调度、数值迁移和后端注册分别验收。

## S31-IMPORT-001 验收边界

- `nvalchemi.data`、`dynamics`、`models`、`training` 和三个 Hooks 入口保留上游导出列表。按名访问 TorchProfilerHook 仍要求 PhysicsNeMo，含它的星号导入也有此要求。分布式管理器同样必须由 PhysicsNeMo 提供。
- 无 Warp 时可以导入 `nvalchemiops.torch`。获取其 Warp 符号、构造 NeighborListHook 或执行 Warp 分段扩展时报告缺失组件。安装存在时沿用 Ops 的初始化检查。
- Batch 用 5 个体系、各 1/2/1/3/2 个原子，输入 positions 为浮点 [N,3]，atomic_numbers 为 long [N]。在指定设备上验证分组标签归一化、组内编号和位置张量形状。不涉及单位换算、PBC、梯度、积分或存储写入内核。
- [专项测试](../packages/framework/test/compatibility/test_optional_imports.py)与[验证结果](../reports/upstream-s31-2026-12.md)仅适用于候选锁及 LP-093。
