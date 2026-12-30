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

## S10.1 单路径有效力和优化

锁定 Framework 的 `neb_ops/equations.py`、`neb_ops/kernels.py`、`hooks/neb_force.py`
和 `neb.py` 为来源。通过 `NEB(model=model, backend="torch_reference")` 选择 eager 路径统计、
改进切线力和默认 FIRE2。默认方法保留 Warp 路径。显式参考路径使用固定晶胞、
每组至少三个图像，拒绝编译和自定义力方程。模型后端由模型独立选择。

- 复用 validate_paths 和准备好的最小镜像几何。以相邻图像的逐原子笛卡尔位移
  [M−1,A,3]、物理力 [M,A,3]、能量 [M]、弹簧常数 [M−1] 及整型模式 [M] 为输入。
  M 为图像数，A 为每图像原子数。浮点同设备 FP32/64，长度、能量、力、弹簧常数
  分别沿用模型长度、能量、能量/长度、能量/长度²。前向只读，返回新力和每段长度。
- 相邻差均正取前向、均负取后向，极值点按上游能差加权。整图像 3A 维归一化，
  相消阈值为 FP32 1e−6 或 FP64 1e−12 乘加权长度和。退化时选较长段，等长选前向，
  两段均零时有效力置零。普通图像去除平行物理力并叠加弹簧张力差，
  攀爬图像反转平行分量并去除弹簧。端点沿用物理力，固定掩码由原 Hook 施加。
  邻居列表和排序独立于本算子，输入按图像连续排列并支持非连续步幅。
  模式 0 表示端点，内部模式 1 表示普通图像，2 表示攀爬图像。
  形状、模式、设备、精度、梯度和非有限输入违规时报错。
- 设备当前流上执行，输入检查可同步，不提供梯度、邻居构建或自动后端选择。
  解析验收覆盖不等弹簧、图像整体投影、退化、端点和双阱单路径优化。
  双端比较同一解析势的有效力、路径状态与能垒。

框架用上游 TorchNEBMethod 接口接入，复用统计、攀爬选择、固定原子及状态转换。
S10.4 起允许同形静态批次。模型和优化器可分别指定实现。本阶段按默认 FIRE2 验收。
[双端验收记录](../reports/s101-neb.md)列出计时和验证范围。

## S10.2 周期路径初始化和约束

沿用上游 `dynamics/mep/interpolate.py::interpolate_paths`、
`idpp.py::prepare_idpp_targets`、`IDPPModel` 与 NEB 的 `fixed_atom_indices`。
按图像保持原子顺序，固定正交晶胞，三轴周期。内部坐标允许越界，跨界距离取最小镜像，
端点保留原始坐标。IDPP 在路径副本上按图像存储全部无序原子对及端点距离的线性插值，
要求无重合原子。只把收敛的坐标复制到新路径，重新初始化速度、力、能量和优化器。
固定端点和指定原子在两阶段每次模型求值时保持初值，末态有效力和速度为零。
沿用单路径 eager 前向、同设备和单位约定。验收使用 FP64 双原子解析势，检查 IDPP
目标距离、跨界段长、收敛状态、攀爬图像和相对初态能垒。

## S10.3 单条锂空位迁移路径

复用锁定 Framework 的 MACEWrapper、NeighborListHook、定胞 LBFGS 和上述 NEB。
以 mp-1960 Li₂O 原胞的 2×2×2 超胞去掉一个 Li，按相同原子索引把近邻 Li
移到空位。两端同一固定晶胞，三轴周期。独立弛豫两个端点，最大原子力低于
0.01 eV/Å 后插值五个图像。IDPP 优化后只传递坐标。MACE-MPA-0 FP64
按每个图像重建周期邻居，用位置梯度求物理力，固定端点，优化内部图像。
每个阶段要求实际收敛，核对图像和元素顺序、端点、段长及内部峰值。
按内部最高能量分别减初态和终态能量，记录正反向模型能垒（eV）。
Framework 在 AFTER_COMPUTE 时允许模型输入坐标仍启用梯度。Torch NEB 适配层
在 no_grad 下构造段位移和投影力，保留调用方坐标梯度标志及模型内部求导。
Ops 前向接口继续拒绝带梯度的张量。
CPU 验证空位、周期最短位移和能量读数，单卡对照同输入上游 Warp。
以[锂空位探针](../probes/neb_lithium.py)的晶胞和原子顺序为准。两端能差应在
1e−4 eV 以内，弛豫后迁移 Li 位移在 1.8–2.4 Å，沿端点连线的投影严格递增。
IDPP、普通 NEB 和攀爬阶段力阈值依次为 0.005、0.05 和 0.02，IDPP 使用模型自身
单位，后两者为 eV/Å。峰值和攀爬图像均为零基索引 2。该对称性检查仅用于本输入。

## S10.4 同形多路径

锁定版本的 validate_paths、NEBForceHook、ClimbingImageSelectionHook 与分组 FIRE2
负责路径准入、端点与原子约束、攀爬和阶段切换。显式 torch_reference 支持静态批次。
本阶段验证 P 条完整路径，每条 M ≥ 3 个图像，每图 A 个原子，按组连续。组内元素顺序、
晶胞与周期标志一致。组间允许不同晶胞和 PBC。异形支持见 S10.5。整路径补位见 S10.6。compile 仍受限。
每条路径独立构造 M−1 个最小像位移，弹簧和返回段长按组连续排布，共 P(M−1) 项。
沿用 S10.1 的单路径 Ops 前向契约、单位、设备、精度、流和梯度限制。输出顺序与输入相同，
图像字段 forward_link_length 在各组末端补零。峰值取各组内部最高能量首个索引，
正反向能垒分别减去本组首末能量。以独立运行、重排及单组扰动检查路径隔离。

[验证报告](../reports/s104-neb.md) · [双路径探针](../probes/neb_multi.py) · [独立性回归](../packages/framework/test/compatibility/test_neb_multi_reference.py)

## S10.5 静态批次混合尺寸

沿用 S10.4 的入口、单位、精度、固定原子和梯度约定。以每组图像数 Mᵢ 和每图原子数
Aᵢ 描述输入。位置和力按组连续，共 Σ MᵢAᵢ 行，图像字段共 Σ Mᵢ 项，弹簧和有效段长
共 Σ(Mᵢ−1) 项。组间允许 Mᵢ、Aᵢ 各自变化。组内沿用 validate_paths 的元素顺序、
原子数、晶胞和周期约束。只对有效图像之间的原子对构造位移。每组终点的前向段长为零。
静态 FIRE2 按路径最大有效力判断状态。普通及立即攀爬按 0→1 退出，分阶段攀爬按
0→1→2 依次进入攀爬及退出。整组同步切换，已收敛路径的坐标和末态须与单跑一致。
验收覆盖混合、重排、限步及早收敛路径。动态补位由 S10.6 单独验收。

第 i 组由连续的图像区间 `[s,e)` 和原子区间 `[batch_ptr[s],batch_ptr[e])` 选取，段区间
`[s−i,e−i−1)`，组号从零开始。Eager 参考实现把每组图像和原子偏移取到主机用于切片，
引入主机同步。最小像几何、有效力和 FIRE2 更新在原设备当前流执行，梯度边界沿用 S10.1。
模型或分组若跨路径耦合，独立性结论需重新验证。本次限解析双阱、立即或分阶段攀爬及普通 NEB。

[设备验证与复跑](../reports/s105-neb.md) · [混合路径探针](../probes/neb_multi.py) · [源路径对照测试](../packages/framework/test/compatibility/test_neb_multi_reference.py)

## S10.6 整路径流式执行

显式 `torch_reference` 在 eager 下复用锁定上游的 NEB.run、SizeAwareSampler、
FusedStage.refill_check 和 HostMemory。每个数据集项含一条完整路径，采样器设
`by_group=True`，按路径计数、按全部图像合计原子数和边数。沿用 S10.5 的分组、
设备、流、精度、力和梯度约定。流式约束按节点传 neb_fixed_node_mask，缺省为 False。
每次检查只移出全组结束的路径，保持组内图像顺序和 system_id，按 group_id 唯一写入结果。
活动路径压紧后保留坐标、速度、FIRE2 状态、阶段和攀爬选择。补位路径从初始优化器
状态和未选峰状态开始，首次重新求力时保持起始坐标。剩余容量不足时整条等待，
单条超出总容量或部分图像单独退出时报错。全局步数用尽时返回活动批次。
验收限单卡解析势、改进切线和 FIRE2，compile、断点恢复及真实模型流式计算另验。

[双端验收](../reports/s106-neb.md) · [状态与独跑对照](../packages/framework/test/compatibility/test_neb_stream_reference.py) · [流式探针](../probes/neb_multi.py)
