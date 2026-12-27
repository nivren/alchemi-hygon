# S3.4 · HIP 批量邻居构图验收

本轮仅针对 sync/upstream-2026-12 的 Framework 0.4.0 与 Ops 0.6.0 组合。显式指定 backend="hip"、method="cell_list" 可执行带晶胞和 PBC 的批量全表构图。默认路径、auto 策略和上游锁定版本不变。详见[契约](../docs/S34_HIP_CONTRACT.md)。

## 复用与适配

- 从 develop 的 9ee1a1a 复用分箱计数、rocPRIM 前缀扫描、填充、协同查询、拓扑排序和写回。五对 cpp/cu 在工作树、wheel、sdist 中逐字节匹配旧基线。构建缓存仅在源内容变化时更新副本。
- 复用旧批量运行时，按当前晶胞重建元数据，限制索引和容量边界，按输入设备与当前流执行。显式容量不足报错，自动容量可重试。COO 由设备端 Torch 打包。HIP 注册项只允许离散拓扑，预解析选择也不能绕过此限制。
- 首轮测试发现旧 COO 断言要求 int64。按上游 torch/neighbors/neighbor_utils.py 和 S3.3 改为 int32。原生查询仅比较距离平方，连续向量由私有 Torch 路径按 _autograd.py 修正方向。原生分箱和查询均逐轴处理 PBC，移除了首次适配中多余的全周期限制。
- Framework 保留 0.4.0 的 ON_ADMISSION 缓存清理。skin 缓存按体系失效，局部重建后将原子索引与 padding 映回原批次，验证覆盖晶胞、体系 ID、PBC 变化和同形准入。

## 复验

DTK 26.10，海光 Torch 2.13，Python 3.12.13，OMP_NUM_THREADS=1。以 PYTORCH_ROCM_ARCH=gfx936、MAX_JOBS=2 在独立缓存预编译五个 JIT 扩展。使用 build -w -n 分别构建两包，在独立环境无依赖安装，通过 .pth 使用 S1 依赖。确认两包来自该环境、无 Warp 和 PhysicsNeMo。只读确认空闲后用 HIP_VISIBLE_DEVICES=4 限时运行，进程仅见 BW1000 64G 一张卡。

| 测试范围 | 通过 | 跳过 |
|---|---:|---:|
| 源码 CPU，Ops HIP 专项、Torch 物化和两组 Torch 邻居回归 | 109 | 37 |
| 源码 CPU，Framework HIP 专项、邻居分派、Hook 和模型邻居回归 | 49 | 17 |
| wheel 单卡环境，Ops test/torch/test_hip*.py 和 test_torch_batch_query_materialization.py | 122 | 0 |
| wheel 单卡环境，Framework test/compatibility/test_hip*.py | 27 | 0 |

单卡环境包含纯 CPU 测试，CPU 隐藏设备时跳过的 37 和 17 个用例均在可见单卡时运行。CPU Hook 替身仅检查缓存控制逻辑。原始日志位于主工作树 artifacts/upstream-sync-2026-12/ 下的 s34-build.log、s34-final-{ops,fw}.log 和 s34-verified-{ops,fw}.log。静态检查 F401、F811、F821 和 Ops 文件头检查通过。Framework 文件头检查仍报告上游 test/distributed/_core/test_compile_halo_static.py。

## 数值与限制

FP32、FP64 的初始、收缩、膨胀、剪切、跨界、多镜像及恢复快照中，Torch 对照独立镜像枚举，HIP 对照 Torch，有效边和镜像多重集合一致。覆盖默认及非默认流、空输入与容量溢出。边长 2、坐标 0.125 与 1.875 的跨界对各有一个邻居，按私有 Torch 几何表达式核对位移和距离。另测逐轴关闭周期后跨界边消失。无全局容差调整。

单卡 eager 结果不覆盖独立 HIP 几何算子、力损失反传、半表、无晶胞、compile、分布式或端到端物理精度。本轮没有性能比较。后续建议核对[迁移清单](upstream-s2-2026-12.md)中的几何候选与前反向边界。
