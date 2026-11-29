# HIP 邻居表 Verlet skin 契约

`NeighborListHook(..., backend="hip", skin=0.5)` 启用 Verlet 缓冲，单位与坐标相同。也可以设置
`model.model_config.neighbor_config.skin` 后通过 `model.make_neighbor_hooks(backend="hip")` 创建 Hook。
语义来源为锁定上游 framework `4dfe3723` 的 `NeighborListHook`，HIP 构图使用既有
`hip.neighbor.cell_list-v1` 及[当前晶胞快照契约](HIP_CURRENT_CELL_NEIGHBOR_CONTRACT.md)。

- 在原 HIP 周期 Batch、full-list、FP32/FP64 范围内支持 MATRIX 和 COO。首次按
  `cutoff + skin` 构图。若某体系中有原子的原始笛卡尔位移超过 `skin / 2`，或该体系的晶胞、
  PBC 或 `system_id` 变化，则更新该体系。Batch 布局变化使整批缓存失效。
- 在当前 Torch stream 上用设备内 Torch 张量保存候选邻居、周期镜像与缓存状态。待更新体系合成一次
  HIP 快照调用，全局边索引、有效邻居计数及 padding 规则保持一致。复用既有容量增长与错误契约，
  空邻居行合法。位置、晶胞、PBC 和 Batch 分段输入保持原样。拓扑与整数镜像无梯度。
- Hook 持有单一工作流的缓存并按步调用。MATRIX 的缓存行可以原地更新；COO 每次打包为独立边张量。
- 写入 Batch 的 `cutoff` 仍为模型相互作用半径，候选边仍由模型按原语义消费。调用方应和使用
  同样 skin 的上游配置对齐边数量及计时口径。
- `skin=0` 每次按当前晶胞构图。`compute_neighbors` 继续按传入 cutoff 一次性构图。
  低层 HIP executor 仍只负责单次快照。默认 Warp 语义保持，HIP 不进入 `auto`。

验收覆盖候选边和镜像、阈值内复用、局部重建、变胞和 PBC 失效、容量增长、批次替换及
MATRIX/COO 一致性。性能、编译和分布式需要各自验证。

## 2026-11-29 验收

- CPU framework 邻居与 FIRE2 skin 回归 32 项通过，3 项 HIP 用例转在 HCU4 执行。
  Ops registry 与无状态 runtime ABI 回归 27 项通过。
- DTK 26.04、HCU4（gfx936）的 framework 目标集 23 项通过，其中 15 项执行实际 HIP 构图。
  [新增 skin 用例](../packages/framework/test/compatibility/test_hip_neighbor_skin.py)覆盖
  FP32 MATRIX、FP64 COO、局部扩容、空缓存、换入和 Batch 布局变化。CPU 用例以 dense reference
  替代 HIP 快照调用，单独验证 Hook 的缓存及全局索引。
- HCU4 MPA-0 medium FP64/eager/e3nn smoke，两套周期硅体系共 5 原子，`r_max=6 Å`、`skin=0.5 Å`。
  在非默认 stream 上对照同 skin 的 Torch reference，首次构图、阈值内复用、超阈值局部重建、
  晶胞剪切四个快照的 8 条候选边及镜像一致。能量、力、应力最大绝对差分别为
  `1.78e-15 eV`、`1.66e-14 eV/Å`、`1.68e-17 eV/Å³`。
