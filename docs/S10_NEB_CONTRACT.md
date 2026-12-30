# S10 · 最小能量路径与 NEB

## S10.0 路径初始化和能量统计

来源为 [Framework 0.4.0 锁定版本](UPSTREAM_LOCK.yaml) 的
`dynamics/mep/path_ops/torch_paths.py::path_energy_stats`、
`path_ops/paths.py::_path_energy_stats_kernel` 和
`hooks/path_energy_stats.py::PathEnergyStatsHook`。原始测试见
[test_path_ops.py](../packages/framework/test/dynamics/test_path_ops.py)。
保留公开配置、插值、路径验证和 Hook 生命周期。无 Warp 时允许导入
`dynamics.mep`，用户显式选择 `PathEnergyStatsHook(backend="torch_reference")`。
默认及 `warp` 仍调用上游实现。Warp 方程和默认力仅在 Warp 可用时加载，缺失时显式失败。
拒绝未登记的实现和未经准入的自动选择。

- 输入为同设备连续能量 [N]（FP32/64，模型能量单位，通常 eV），以及 int32
  路径指针 [P+1]，从 0 到 N，每段至少三个图像，P ≥ 1。能量须有限。
  无效偏移、空路径和非法布局报错。调用方提供三个独立、连续、不可与输入重叠的 [P] 缓冲区。
- 原位写入两端较低能量、仅内部图像的最高能量（均与输入同精度），以及达到最高值的
  第一个内部图像在全批中的零基 int32 索引。并列时固定取最小索引，端点不参与选峰。
  两个输入保持只读。图像的原子顺序、PBC 和晶胞一致性由 validate_paths 检查。
  能量归约与邻居、长度单位及坐标无关。能量差沿用输入单位。
- 仅 eager 前向，拒绝带梯度的参考输入或输出。CPU 和 HIP Torch 在输入设备当前流上
  操作，参数检查可同步。对照解析双阱、异长批次、并列峰值和上游 Warp。
  能量来自给定图像，峰值不代表已经找到鞍点。

决策见 [ADR 0014](../adr/0014-neb-path-energy.md)，验证范围见[双端验收](../reports/s100-neb.md)。

## 后续验收

S10.1 对照切线、投影力、弹簧力和攀爬图像，再接入单路径优化。
随后核对周期跨界、IDPP 与优化器联用、端点冻结、真实锂迁移和整路径补位。独立报告多卡范围。
