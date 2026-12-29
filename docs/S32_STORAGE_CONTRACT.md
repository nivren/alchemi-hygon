# S32-STORAGE-001 后端注册与存储契约

基于候选锁 Framework 0.4.0 的 data/batch.py 和 data/level_storage.py，Ops 0.6.0 在本地扩展 nvalchemiops.backend。沿用 9ee1a1a 的实现注册、能力检查和选择记录。S3.2 验证时默认及 None 保持上游路径。显式 storage_backend("torch_reference") 在当前上下文内覆盖 Batch 和各层操作，退出恢复。未知请求、缺少实现、超出能力和未经准入的 auto 都报错。

系统字段 [B,...]、分段字段 [N,...] 支持 bool、int32、int64、float32、float64，源和目标字段形状与类型匹配。沿用上游 int32 分段指针和 bool 掩码。按源顺序追加，受全部层容量约束，组内全收或全拒，空段保留，空选择不写数据。复制后按原子偏移重定位邻居索引。defrag 原位稳定压紧并保留容量，trim 产生紧凑批次。允许输入和输出掩码共用。设备内 Torch 使用当前流，动态计数可同步。前向存储操作，单位和 PBC 原样携带，梯度、编译和性能另验。

## S8.1 分发扩展

延续 S32-STORAGE-001。Framework 持有作用域和上游适配，Ops 持有注册与设备内 Torch 实现。storage-v1 新增 expand_segments(segment_ids, batch_ptr)，与六个写入和压紧入口一起由 storage_kernel 加载。两个包需成对更新。此阶段仍用显式 torch_reference，默认与 None 指向上游。上游 CPU 索引展开保留 Torch 算法，加速设备延迟加载 Warp。直接索引和连续切片沿用原有快速路径。

- 输入为同设备一维 int32/int64 有效段号 [K] 和已校验的 int32 非递减边界 [B+1]。返回新的一维 int64 元素行号 [M]，M 为所选长度总和。按选择顺序保留重复段，空段贡献零行。空选择输出同设备空张量，超过 int32 上限在展开前报 OverflowError。
- 只读、无别名、前向离散索引，当前流内确定性执行。动态长度允许主机同步。索引无物理单位，PBC 和邻居布局由调用方携带。
- 框架分发层区分上游内部处理与注册执行器所需的容量预筛选和压紧后邻居重定位，Batch 和 LevelStorage 只查询操作约定。后续 HIP 需在注册前明确这两项责任。S8.1 验证时显式 HIP、Triton 与 auto 均拒绝。
- 验证入口为 Framework test/compatibility/test_storage_dispatch.py。按设备记录选段、成组写入、压紧和邻居偏移。完整工作流、梯度、编译、自动准入及性能各自验收。

## S8.2–3 海光存储默认值与边界

海光 PyTorch 的 torch.version.__hcu_version__ 构建标记决定未指定存储时的发行版默认值。取值有效时项目源码及成对安装包选 torch_reference，其他构建沿用上游选择。该规则作用于进程首次导入存储模块，调用 current_storage_backend() 可查 implementation_id。无设备查询。显式 None 或 warp 请求上游路径，依赖错误向上传播。作用域可嵌套，异常退出也恢复。邻居、动力学及 Ops 的 None 选择由各自接口控制。

默认与显式 Torch 均按 S32 验收，含重复选择、空掩码、写满后再写、压紧重填与多层字段。动态 nonzero、repeat_interleave 和容量计数可能同步。参考测试见 test_storage_dispatch.py、上游 test_batch.py 和 test_level_storage.py。

## S8.5–6 性能与显式设备执行契约

对照七个入口，以相同指针、掩码与字段布局在当前流测量。按有效读写字节估算带宽，不包含索引元数据与分配器。记录冷调用、预热、主机同步墙钟中位数、显存峰值增量、启动和同步计数。补位循环另核对真实 Batch 调用占比。准入范围由基线及配对结果确定。

目标为显式 hip 的海光 gfx936 单卡 eager 前向。沿用七入口 ABI，稳定顺序、掩码别名、原位写回与尾部清零均按 Torch 对照。合法分段指针从零开始，源有效行数不超过实际容量，输入段号已归一化，选择可重复。动态输出长度在分配前检查，允许一次主机标量同步。字段为同设备、同类型同尾形状，支持非连续只读输入，拒绝跨设备与未登记类型。无物理量转换、梯度或图捕获承诺。使用调用方流及设备分配器，数据依赖的索引操作禁止主机搬运。未经应用证据准入的 auto 明确报错。

基线补位以分段写入与压紧为主。显式 hip.storage-v1 使用 HIP 分段复制、展开和边偏移。体系级三个入口显式组合设备内 Torch，元数据扫描用 Torch cumsum。使用 HIP 选择在 CPU、缺编译器或未验证架构上报错。默认继续使用 torch_reference.storage-v1。

### 有效输入与失败边界

本 ABI 供 Framework 执行完成容量检查后的调用。分段指针为 int32 同设备一维张量，存储容量、原子数、边数和写入偏移适用有符号 int32 范围。字段首维为容量，其余维度按一整行复制。允许只读切片，输出各元素必须可独立寻址。目标布局和源布局一致。写入前框架同时对全部层及整组候选做 fit 判断，空段占一个段号。直接调用时须提供非递减、有效、无重复占用的目标边界与容量已筛好的 mask。允许 copied 与 mask 完全重叠。分段追加的源与目的 payload、指针各自使用独立缓冲区。压紧原位更新，使用独立暂存区，未占用 payload 尾部清零，未占用指针补齐末值。追加保留原前缀，返回设备内一元素 int32 计数。平移索引保留边顺序，对 int32/64 字段施加目标与源原子起点差，压紧时由 Framework 按原子偏移读回重定位。

- `storage_backend("hip")` 与 `storage_backend("hip.storage-v1")` 仅在当前上下文生效。进入时检查注册契约，调用时按真实张量查构建和 gfx936。执行前需源码可读、HIP Torch、DTK 和 Ninja。可经 `NVALCHEMI_HIP_STORAGE_BUILD_DIR` 隔离缓存。源码和 wheel 随包携带两个翻译单元，首次用到原生算子才编译加载，体系级入口只依赖设备 Torch。不支持混合设备、requires_grad 字段、半精度、采样自动准入、图捕获或多卡协同。超出能力的请求直接报错。
- 算子使用当前设备和 PyTorch 调用方流。分段写入、压紧和偏移按原顺序并行决策，各段写入互斥区间。压紧通过辅助字段规避跨段读写冲突。动态索引展开在分配前同步主机检查 int32 输出上限。分段数据由原生 kernel 操作，整数前缀用设备 Torch。体系级容量、拷贝、压紧在 `hip.storage-v1` 内明确复用已测的同设备 Torch 实现。选择记录可经 `current_storage_backend().as_dict()` 获取。三类自定义内核登记原位写集合和 fake 实现，公开组合为 eager、前向离散存储。
- 框架原子坐标、晶胞、单位、PBC、边方向与 half/full 约定按字段传递。索引不参与物理量转换。确定性限稳定排列和合法互不重叠的写入。数值对照在相同输入下要求零容差。验收详见 [S8.5](../reports/s8-5-storage.md) 与 [S8.8](../reports/s8-m2.md)。
