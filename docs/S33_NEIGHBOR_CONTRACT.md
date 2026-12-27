# S33-NEIGHBOR-001 邻居参考契约

对照候选 Ops 0.6.0 torch/neighbors/__init__.py 的 neighbor_list、Framework 0.4.0 neighbors.compute_neighbors 和 hooks/neighbor_list.NeighborListHook。拓扑构造按体系隔离，输入为同设备 [N,3] FP32/64 笛卡尔坐标、同单位 cutoff、连续 batch_ptr、可选 [B,3,3] 晶胞和 [B,3] PBC。位移为 r_j-r_i+shift@cell。排除自身零镜像，保留非零镜像。半表按反向对及相反镜像计一次。

显式 torch_reference 通过注册表选 dense 或 cell_list。Dense 支持非周期全表与半表、周期全表，Cell List 另支持周期半表。索引离散，Cell List 连续向量和距离验至二阶。默认走上游。Framework MATRIX 为 [N,K] int32，填充值 N，计数 [N]，镜像 [N,K,3]。COO 写回 [E,2] 与 [E,3]，按体系维护段长。比较有效边及镜像集合，顺序按参考实现。空输入允许，超容量抛错或 Hook 扩容重算。Torch eager 当前流，动态形状可能同步。一次性构图写回 Batch，Hook 持有缓存，按 skin/2、晶胞和准入更新。prepared state、双截断、回调和编译路径待独立验收。
