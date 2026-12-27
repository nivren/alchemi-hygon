# S35-GEOMETRY-001 邻居几何与梯度

沿用 [S3.4](S34_HIP_CONTRACT.md) 的批次、容量、周期全表和错误语义。对照 Ops 0.6.0 torch/neighbors/_autograd.py 中 _reconstruct_matrix_geometry 和 _reconstruct_coo_geometry。显式 backend="hip"、method="cell_list_torch_geometry" 选 HIP 拓扑和设备内 Torch 几何。保留纯拓扑、默认和 auto 策略。

- 输入同设备 FP32/64 坐标 [N,3]、晶胞 [B,3,3]，与 cutoff 同长度单位。按需追加距离和向量，MATRIX [N,K] 和 [N,K,3]，COO [E] 和 [E,3]，padding 为零。空表保留形状。输入只读，输出新分配，使用当前流。
- 向量 r_j-r_i+S@cell。前向距离为真实模长，导数为向量除以 max(距离,eps)，FP32 eps=1e-6，FP64 eps=1e-12。固定离散拓扑，对坐标和晶胞验证一、二阶及力损失到参数的混合导数。沿用现有构图对重合原子的显式错误。无跨截断可微或跨设备位级确定性承诺。
- 独立 batch_query_geometry_kernel 只接受连续 MATRIX、int32 拓扑、正容量和独占输出缓冲，写入距离和向量，拒绝梯度输入、越界索引和输出别名。仅验证前向，不进入自动选择。
