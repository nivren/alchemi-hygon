# S32-STORAGE-001 后端注册与存储契约

基于候选锁 Framework 0.4.0 的 data/batch.py 和 data/level_storage.py，Ops 0.6.0 在本地扩展 nvalchemiops.backend。沿用 9ee1a1a 的实现注册、能力检查和选择记录。默认及 None 保持上游路径。显式 storage_backend("torch_reference") 在当前上下文内覆盖 Batch 和各层操作，退出恢复。未知请求、缺少实现、超出能力和未经准入的 auto 都报错。

系统字段 [B,...]、分段字段 [N,...] 支持 bool、int32、int64、float32、float64，源和目标字段形状与类型匹配。沿用上游 int32 分段指针和 bool 掩码。按源顺序追加，受全部层容量约束，组内全收或全拒，空段保留，空选择不写数据。复制后按原子偏移重定位邻居索引。defrag 原位稳定压紧并保留容量，trim 产生紧凑批次。允许输入和输出掩码共用。设备内 Torch 使用当前流，动态计数可同步。前向存储操作，单位和 PBC 原样携带，梯度、编译和性能另验。
