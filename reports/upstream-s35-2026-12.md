# S3.5 · 邻居几何、梯度与 S3 回归

适用范围为 sync/upstream-2026-12 的 Framework 0.4.0 与 Ops 0.6.0。旧 develop 的应用与性能结论不随迁移继承。

## 入口和设计

在 [S3.4](upstream-s34-2026-12.md) 的 HIP 批量全表上增加独立策略。Ops 调用示例如下，要求带晶胞、PBC 的海光张量。

```python
from nvalchemiops.dispatch import dispatch_neighbor_list

matrix, counts, shifts, distances, vectors = dispatch_neighbor_list(
    positions, cutoff, cell=cell, pbc=pbc, batch_ptr=batch_ptr,
    backend="hip", method="cell_list_torch_geometry",
    return_distances=True, return_vectors=True,
)
```

设 return_neighbor_list=True 可得 COO。注册标识为 hip.neighbor.cell_list_torch_geometry-v1，离散索引由 HIP 生成，连续量由同设备 Torch 计算。原 hip + cell_list 继续执行纯拓扑。默认路径、auto 和 Framework 的 Batch 写回字段不变。详见[契约](../docs/S35_GEOMETRY_CONTRACT.md)。

原生 batch_query_geometry_kernel 从 9ee1a1a 恢复，向量改为 r_j-r_i+S@cell，补充设备保护和重叠缓冲检查。它只做前向，未加入可微路径。Torch 距离采用 Ops 0.6.0 _NeighborDistanceVectorFn.backward 的安全分母，保留真实前向模长。固定拓扑下对坐标和晶胞反传。重合原子仍由构图层显式拒绝。

## 数值证据

- [梯度测试](../packages/ops/test/torch/test_neighbor_geometry_gradients.py)直接加载与锁定 SHA 一致的 torch/neighbors/_autograd.py，隔离 Warp 初始化。CPU Dense 和 Cell List 的 COO 结果及一阶梯度与上游重建一致。FP64 距离通过 gradcheck、gradgradcheck。
- 间距为 eps/4 时，旧导数为 1。修正后 CPU Cell List 和单卡混合路径均得到 0.25，沿轴二阶导数分别为 FP32 的 1e6 和 FP64 的 1e12。
- 两体系四原子，两个独立原子对的距离为 0.25 和 sqrt(10)/8。线性模型权重 1.5，每对能量为 w(d³+0.25‖v‖²)，全表求和除二。对力与 0.1 的平方误差求和，权重梯度的解析值为 3.2504101149029463。FP32/64、MATRIX/COO 对照该值和独立 Torch 表达式通过。验证的是一阶、选定二阶方向和参数混合导数，未计算完整 Hessian。
- [独立 HIP 前向](../packages/ops/test/torch/test_hip_batch_query_geometry.py)在非默认流检查跨界向量 −0.25/+0.25、斜晶胞镜像、padding、空表、别名和无效索引。opcheck 覆盖 schema 与 FakeTensor。

## 运行记录

DTK 26.10、海光 Torch 2.13、Python 3.12、OMP_NUM_THREADS=1。复用 S3.4 五组扩展缓存，另在 gfx936 上 JIT 构建几何扩展。两包以 build -w -n 构建，Ops 另用 build -s -n 构建源码包，12 个 cpp/cu 在工作树、wheel 和源码包中逐字节一致。独立环境安装 wheel，复用 S1 依赖，验证包路径和无 Warp、PhysicsNeMo。只读确认空闲后限时使用 HIP_VISIBLE_DEVICES=4，进程仅见一张 BW1000 64G。

| 范围 | 通过 | 跳过 | 日志 |
|---|---:|---:|---|
| CPU，Ops test/torch 全目录 | 130 | 47 | s35-final-ops.log |
| CPU，Framework compatibility、Torch 邻居 Hook 与模型邻居 | 67 | 18 | s35-final-fw.log |
| CPU，显式 Torch storage 下 Batch、GroupLayout、LevelStorage | 599 | 148 | s35-storage.log |
| wheel 单卡环境，Ops test_hip*、邻居梯度和 Torch 物化 | 149 | 0 | s35-verified-ops.log |
| wheel 单卡环境，Framework compatibility 的 test_hip*、邻居及存储分派 | 62 | 0 | s35-verified-fw.log |

日志位于主工作树 artifacts/upstream-sync-2026-12/。CPU 跳过项要求可见加速器或多卡。单卡环境含 CPU 测试，不能将通过数视作独立 HIP 用例数。S3 回归仅覆盖上表列出的测试，旧基线 check_cpu_reference.sh 还引用尚未迁移的 S4 测试。本轮采用候选环境分包运行。Ops 文件头及变更 Python 文件 F401、F811、F821 检查通过。Framework 文件头检查仍报告上游 test/distributed/_core/test_compile_halo_static.py。

没有验收完整 MLIP 训练、独立 HIP 后向、NVIDIA 运行结果、多卡、compile 或性能。下一阶段建议按[S2 清单](upstream-s2-2026-12.md)从阶段退出、快照与补位开始。
