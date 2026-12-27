# S34-NEIGHBOR-001 显式 HIP 批量构图

对照候选 Ops 0.6.0 torch/neighbors 的 Cell List、框架 0.4.0 的准入与写回。沿用 S33 的坐标、单位、填充值、镜像与有效边集合，显式 hip 仅接收海光 HIP Torch 设备上的 FP32/64 带晶胞的全表、连续分段批次。每次完整构图根据当前晶胞重新生成网格、半径和逆矩阵。输出 MATRIX 或 Torch 打包的 COO，前向离散拓扑，禁止通过注册表请求连续梯度、半表或未登记能力。空输入允许，容量不足明确报错或扩容重试。输入只读，工作区由调用方独占，使用当前流。以 Torch 和独立镜像枚举对照，含非默认流、变胞、容量、入场与缓存。分箱内部原子顺序允许不同，公开结果按规范排序。

- 坐标 [N,3]、晶胞 [B,3,3]、布尔周期标志 [B,3] 使用同一设备。cutoff 有限且为正，单位与坐标一致。连续批次可由 batch_ptr 或 batch_idx 指定。允许按轴开关 PBC。缺失晶胞或 PBC、half、target_indices 和未登记选项显式失败。
- MATRIX 为 int32 索引 [N,K]、计数 [N]、镜像 [N,K,3]，默认填 N 和零镜像。Ops COO 为 int32 边 [2,E]、指针 [N+1] 与镜像 [E,3]，见 Ops 0.6.0 torch/neighbors/neighbor_utils.py。Framework 写回 [E,2]，保留各体系段长。
- 镜像满足 r_j-r_i+shift@cell，自身零镜像除外。验证有效边及镜像的多重集合，内部排序不构成跨后端逐行顺序保证。公开 HIP 只提供拓扑，私有 Torch 几何对照不开放给注册表。
- Hook 使用 cutoff+skin，部分过期时压缩批次并将局部索引和 padding 映回全局。ON_ADMISSION 清空旧缓存。动态尺寸和错误检测可能发生主机同步。未承诺 compile、跨流并发复用工作区或位级数值确定性。
