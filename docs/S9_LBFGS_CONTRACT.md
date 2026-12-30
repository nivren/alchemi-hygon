# S9 · L-BFGS 功能与数值契约

S9.0 基线为本地 develop `3925299`。框架与 Ops 分别以 [上游锁](UPSTREAM_LOCK.yaml) 中的 0.4.0、0.6.0 为准。S9.0 交付小体系 CPU FP64 数学对照。下文的 Torch 和 DCU 行为是后续验收条件，进度见[状态记录](STATUS.md)。

## 入口与依赖

| 层级 | 来源、符号和责任 |
|---|---|
| Framework | [优化器](../packages/framework/nvalchemi/dynamics/optimizers/lbfgs.py) 中的 `LBFGS`、`LBFGSVariableCell`，负责状态分层、分组、Hook 兼容性和原位更新。定胞按体系或组维护历史。变胞按体系处理，拒绝分组。 |
| 桥接 | [Framework Ops](../packages/framework/nvalchemi/dynamics/_ops/lbfgs.py) 转交状态构造与 `lbfgs_step_coord`、`lbfgs_step_coord_cell`。优化器延迟导入桥接，定胞和变胞的构造与步进均走 Ops 分发。上游 Warp 绑定延迟加载。 |
| 绑定 | [Ops Torch](../packages/ops/nvalchemiops/torch/lbfgs.py) 定义 `lbfgs_prepare_state`、`lbfgs_prepare_cell_state` 和两种步进、校验及可写参数。上游绑定直接导入 Warp、流辅助函数和 Warp 状态。 |
| 算法 | [Ops 源码](../packages/ops/nvalchemiops/dynamics/optimizers/lbfgs.py) 的 `LBFGSState`、`LBFGSCellState`、归约、更新、步长、应用与变胞映射。依赖 Warp、分段归约、批索引和晶胞工具。分解见[计划](S9_AND_BEYOND_PLAN.md#底层计算拆分)。 |

保留上游默认调用语义。S9.1 经 Ops 注册表显式选择 `torch_reference`，状态和步进使用一致的后端。无 Warp 时显式 Torch 路径须能独立构造状态。缺依赖的上游路径、未知后端、未准入的 auto、HIP、Triton 及未支持的分组变胞请求须明确失败。禁止隐式拷回 CPU、变更精度或重置优化历史来继续计算。S9 限前向原位优化，梯度、高阶反传、JAX、编译与图捕获另行验收。

## 定胞输入与状态

记 N 为原子总数，B 为独立更新单元数，m 为正整数历史长度，默认 6，分配后固定。每个单元可对应一个体系，分组模式下可含多个图。Ops 使用同设备连续张量，浮点统一为 FP32 或 FP64，含归约和历史。坐标用 Å，力用 eV/Å，输入力为负能量梯度。无能量参数。

| 张量 | 形状和语义 |
|---|---|
| positions、forces | [N,3]，坐标可写，力只读。步后力仍对应步前坐标。 |
| batch_idx | [N] int32，非递减，取值在 [0,B)。空定胞段无坐标写入。 |
| x_base、force_base、direction | [N,3]，上一次评估点、对应力和未缩放方向。 |
| s_history、y_history | [N,m,3]，按原子保存历史位移和梯度差。 |
| ys、yy、alpha_hist、beta_hist | [B,m]，槽内积与双循环工作区。 |
| ss、gg、d0、dmax、dquad、alpha_step | [B]，范数平方、斜率、位移界和步长。 |
| iteration、end、n_loop、history_count | [B] int32，分别为迭代号、待写槽、循环控制和有效历史数。 |

初值 `iteration=-1`、`alpha_step=1`，其他字段为零。每次调用更新坐标和状态，保留外部存储别名。输入力、索引、不同可写缓冲区之间禁止重叠。调用前校验形状、精度、布局、设备和历史容量，非法输入明确报错。调用方组装批次时校验索引值，步进再次校验范围和排序。空定胞输入允许零位移，单独核对空段计数器。自备归约 `compute_reductions=False` 要求调用方已写入本步匹配的归约量。

同一设备使用调用方当前流，历史和中间量保留在设备。禁止逐体系主机同步。按体系隔离归约，浮点归约次序可变，计数和环槽以相同曲率判定为前提逐项精确比较。坐标沿连续轨迹更新，PBC 镜像由模型与邻居表处理。禁止步间包回坐标污染历史差值。优化器不读取邻居表，邻居半表、全表及截断由力模型确定。

## 每步对照规则

1. 调用方在移动前用当前位置的力判断收敛。一次步进消费一次力评估，各活动单元单独更新，无能量线搜索。原点和原力保存到基点缓冲区，下一次调用重新评估。
2. 首步迭代号为 0。以后取 `s=x-x_base`，`y=force_base-F`。先写入 `end` 槽，严格满足 `s·y > eps sqrt((s·s)(y·y))` 时提交并推进环指针。默认 eps 为 FP32 的 1e-6 或 FP64 的 1e-10。拒绝时指针停留，已满环仍须去掉被覆盖的最旧一对。有效对数至多 m，拒绝后至多 m−1。
3. 生产路径以力为输入进行双循环，从新到旧消去、以最新有效对的 `gamma=(s·y)/(y·y)` 缩放、从旧到新回代。方向为 `d=H F`，斜率 `d0=−F·d`。有历史时 `n_loop=history_count+1`。非下降时先清空计数与指针。首步、无有效对或重启时 `n_loop=-1`，用整个单元的 `F/||F||`，零力给零方向。
4. 每次从单位步长开始。定胞取所有原子方向范数的最大值 D。D 和 maxstep 均为正时 `alpha=min(1,maxstep/D)`，否则取 1。默认 maxstep 为 0.2 Å。整个单元统一更新 `x ← x_base + alpha d`。
5. 按来源 ID 维护基点、历史、计数和环指针。冻结或已退出单元不改变坐标和历史。重排、压紧、重启保留对应状态，新补位从空历史开始。校验异构批次、分组和阶段切换时，同时比对 ID 和每步状态。

## 变胞边界（S9.4–S9.5）

每个体系含至少一个原子。atom_ptr 为 int32 [B+1]，cell、stress 为 [B,3,3]，分别用 Å 和拉伸为正的 eV/Å³。框架行向量约定经反转坐标轴和反对角转置转到 Ops 列向量约定。调用方同步对齐晶胞和坐标，Ops 初始下三角校验绝对容差 FP32 为 1e-4、FP64 为 1e-8。参考晶胞固定，改变参考时重建历史。

每体系附加两个三维自由度，按下三角六分量打包 `kappa * cell @ inv(ref_cell)`，其中 `kappa=cell_force_scale * 原子数`。令 `Phi=cell @ inv(ref_cell)`，则原子坐标为 `inv(Phi) @ r`，共轭力为 `Phi.T @ F`，晶胞力为 `-V * stress @ inv(Phi).T / kappa`，按一阶与二阶位移联合限制笛卡尔步长，原位写回坐标和晶胞。成员变化时从新指针重建扩展索引。空体系、失配拓扑、非正或非有限缩放必须拒绝。用非对角晶胞验证应力符号、参考系、坐标往返及 FIRE2 切换。

## 测试与准入

| 来源 | 可复用范围与依赖 |
|---|---|
| [上游 Ops](../packages/ops/test/dynamics/test_lbfgs.py) | 递推、环覆盖、曲率、步长、符号、收敛、错误、变胞拓扑与应力约定。直接依赖 Warp，公共 conftest 也导入 Warp。 |
| [Torch 绑定](../packages/ops/test/dynamics/bindings/torch/test_lbfgs.py) | 可写 schema、精度、状态校验、Warp 对照和编译。S9.1–2 抽取无 Warp 的状态与数值断言，图捕获独立验收。 |
| [Framework](../packages/framework/test/dynamics/test_lbfgs.py) | 批弛豫、分组、补位、冻结和阶段掩码、对齐与重启。收集时依赖 Ops Torch。S9.3、S9.5 分别覆盖定胞和变胞。 |
| [独立 CPU FP64](../packages/ops/test/torch/test_lbfgs_oracle.py) | 用稠密逆 BFGS 更新逐步重建小体系方向，避开 Warp 和生产双循环。仅供测试。 |

S9.2 先核对每步方向、步长、位移、有效历史和环指针，再比较轨迹。小型良态定胞样例初始误差界为 FP64 方向与坐标 atol=1e-12、rtol=1e-11，FP32 为 2e-6、2e-5。阈值边界独立检查接受与拒绝。S9.3 单卡再验异构批次和连续补位，应用收敛另按[分层矩阵](S9_AND_BEYOND_PLAN.md#分层测试与应用矩阵)判断。

## S9.1 定胞状态构造接口

入口为 `nvalchemiops.lbfgs.lbfgs_prepare_state(num_dofs, num_systems, *, dtype=torch.float64, device=None, history_size=6, backend=None, selection=None)`。Framework 的 `dynamics._ops.lbfgs` 暴露相同入口。Framework 可传入已解析的选择，Ops 校验操作、精度和设备。默认与显式 Warp 调用沿用上游 Torch 绑定。无 Warp 时默认请求报告缺失依赖。显式 Torch 请求在本机默认 Torch 设备或指定设备分配，所有初始化操作使用同一设备的当前流。

S9.1 登记 `lbfgs_prepare_state`，实现 ID 为 `torch_reference.lbfgs-prepare-state-v1`，支持 `fixed_cell`、`batch` 和 `heterogeneous`。N、B 为非负整数，N 是三维向量行数。N>0 时 B 须大于零，B 可大于 N，空段合法。构造时不需要原子分段索引，后续步进提供。m 必须为正整数，三个计数都拒绝布尔值。各次分配、各体系和各历史槽独立，无输入写入。空批保留所有维度。请求设备不可用时在该设备上报错。该入口仅负责状态分配。定胞步进见下文 S9.2，变胞按 S9.4–5 验收。

### 注册与兼容性决定

分发路径为 Framework `_build_state(selection=...)` → Framework `dynamics._ops.lbfgs` → Ops `lbfgs.lbfgs_prepare_state` → `execute_selected` → [Torch 构造器](../packages/ops/nvalchemiops/lbfgs_reference.py)。已有选择直接传递。直接调用 Ops 时可以使用下面的显式入口。

```python
import torch
from nvalchemiops.lbfgs import lbfgs_prepare_state

state = lbfgs_prepare_state(
    7, 3, history_size=2, dtype=torch.float64, device="cpu", backend="torch_reference"
)
state.validate()
```

按 [ADR 0007](../adr/0007-declarative-executor-binding.md) 使用独立构造操作，专项注册限制了可调用的执行器入口。定胞和变胞步进的能力准入互相独立。后续算子逐项登记，步进须复用已选后端并验证实际状态。设备上的 FP32、FP64 分配均用 Torch 的当前流。Framework 构造分段表时会读取原子总数及段长合法性，可能产生主机同步。张量存储校验只读取元数据，接受同一底层存储的互不相交连续视图，拒绝重叠的非空可写范围。

`nvalchemiops.torch.lbfgs` 保留为上游 Warp 绑定。无 Warp 的状态类型在 `nvalchemiops.lbfgs` 中定义，19 个字段顺序与上游一致。Framework 私有构造器只在显式传入选择时启用上述定胞路径。公开优化器在 S9.3 传递定胞步进选择。变胞状态按 S9.4–5 验收。


### 选择与验收边界

- 调用者同时提供显式后端和预解析选择时，两者必须指向同一系列或同一实现。Ops 复核请求的操作、精度、设备类型和梯度等级。设备序号由分配请求指定，注册表只匹配设备类型。
- [状态布局测试](../packages/ops/test/torch/test_lbfgs_state.py)固定字段顺序、连续性、FP32/FP64、整数控制位、零长度、缓冲区独立性与非法请求。[注册表测试](../packages/ops/test/torch/test_backend_registry.py)检查惰性导入及精确登记清单。当前流测试在调用者提供的非默认流内分配并比对全部初值。
- [Framework 隔离测试](../packages/framework/test/compatibility/test_optional_imports.py)屏蔽 Warp 导入，传入已解析的选择并检查两层状态。每体系段长取原子数，按原子打包向量与历史，按体系保留标量与控制位。负数、非整数、超过 int32 范围的段长和显式变胞请求在构造前报错。

## S9.2 定胞原位步进

`nvalchemiops.lbfgs.lbfgs_step_coord(positions, forces, state, batch_idx, *, maxstep=0.2, curvature_eps=None, compute_reductions=True, backend=None, selection=None)` 复用上游 Torch 绑定的前四个位置参数，返回 `None`。操作 `lbfgs_step_coord` 独立登记为 `torch_reference.lbfgs-step-coord-v1`。构造与步进分别解析同一后端系列的选择。Framework 私有桥接可直接转交步进选择。默认和显式 Warp 使用原始绑定。

- 形状和单位按上表。要求连续、同设备、互不重叠的张量，力和索引只读。显式 Torch 仅支持前向，梯度输入在写入前报错。每批统一检查索引单调性和范围。两次调用之间由调用方保持原子顺序和体系归属。
- `compute_reductions=False` 使用调用方填好的逐体系力平方和 `gg`。整批无原子时只清零 `gg`。批内空段参与体系控制更新，零方向且步长系数为 1。方向、基点、曲率历史、内积与控制位原位更新。两轮工作区保存未除以 `ys` 的内积，未参与计算的槽为零。
- `maxstep` 为有限实数，非正值关闭限幅。`curvature_eps` 为非负有限实数或按精度取默认值。归约在张量所在设备的当前流完成，循环次数由历史容量决定。单步及多步对照采用上文规定的精度界限。

输入检查合并索引和环指针的合法性，在非空批次开始时读取一个布尔标量。DCU 因此每批有一次主机同步。多原子内积按体系在设备上累加，浮点加法顺序可能变化。当前仅验收 eager 前向。在调用前发现索引或环指针越界时原位缓冲区保持调用前的值。

[步进回归](../packages/ops/test/torch/test_lbfgs_step.py)以单体系稠密逆 BFGS 逐段核对位置、位移、方向、斜率、步长和各有效槽。用同一批次中接受、拒绝和零力重启的不同体系验证历史隔离。单卡证据见[状态记录](STATUS.md)。

## S9.3 定胞公开优化器和批次生命周期

`LBFGS(model, ..., backend="torch_reference")` 是显式、前向、原位的定胞入口。沿用公开构造参数和位置顺序，`backend=None` 及 `warp` 沿用上游。第一次接收批次时按坐标的实际设备与精度分别解析步进和同系列状态构造，补位与步进复用已解析的选择。显式 Torch 状态视图与 Ops 共享存储，即使环境能发现 Warp 也使用 Torch 类型。变胞的显式 Torch 选择由 S9.4–5 验收。

- 普通批次按图、`by_group=True` 按连续图组共享一个历史环和一套限幅系数。当前组内图作为整体激活或退出。框架使用 S9.2 的连续坐标和力约定，模型负责步前力和移动后的新力。冻结原子沿用 FreezeAtomsHook。
- 冻结体系须逐字段保持坐标及两层历史。压紧、重排和补位按更新单元搬移体系行及关联的整段原子历史。新体系迭代号从 −1 开始，首个有效步只用新力。按来源和体系 ID 对照留存者与新体系。采样器和状态按相同顺序更新。
- 恢复使用 Framework 的 `state_dict`、`load_state_dict`。调用者恢复模型、坐标、力、体系顺序、分段和相同优化器配置，先按原顺序初始化再加载。重排时给 `redistribute_state` 传入新行对应的原行号，同时对批次执行相同的整体系或整组置换。单卡以解析势的逐步轨迹和收敛为验收依据。

```python
from nvalchemi.dynamics import LBFGS

optimizer = LBFGS(model=model, backend="torch_reference", history_size=6, maxstep=0.2)
optimizer.run(batch, n_steps=20)
```

示例使用已提供的力模型与定胞 Batch。这里的 20 是步数预算。需要按力退出时配置 Framework 收敛钩子，见[公开入口测试](../packages/framework/test/compatibility/test_lbfgs_reference.py)。连续轨迹中同一体系的原子顺序固定。环指针和历史数组随体系一起保存，使用不同的设备或精度恢复时须按目标批次重新初始化并核对支持精度。独立变胞接口见 S9.4–5。

## S9.4 变胞状态与原位步进

沿用上文变胞单位、列向量和参考系。以锁定 Ops 的 `_lbfgs_cell_chart_kernel`、`_lbfgs_pack_kernel`、`_lbfgs_cell_trust_region_kernel` 和 `_lbfgs_unpack_cell_kernel` 为准。显式 `torch_reference` 在 CPU 或 CUDA/HIP 的当前 Torch 流上用同一 FP32/FP64 精度执行。两项操作各自解析，支持预解析选择，默认与显式 Warp 延迟调用上游 Torch 绑定。仅 eager 前向，拒绝梯度、auto 和未登记能力。邻居表与周期折回由调用方负责。

- `lbfgs_prepare_cell_state(atom_ptr, cell, *, cell_force_scale=1.0, dtype=torch.float64, device=None, alignment_atol=None, backend=None, selection=None)` 接收从零严格递增的 int32 [B+1] 指针和有限、可逆、对齐的晶胞。B≥1，P=N+2B 须能用 int32 索引。按上游字段顺序保存独立参考晶胞、逆、正有限 kappa、扩展索引与指针，以及 9 个工作区。体系 s 的扩展区间从 atom_ptr[s]+2s 起，原子后按 (00,10,20)、(11,21,22) 追加两行。用 `lbfgs_prepare_state(P,B,...)` 独立分配同精度历史。
- `lbfgs_step_coord_cell(positions, cell, forces, stress, state, cell_state, batch_idx, *, maxstep=0.2, curvature_eps=None, backend=None, selection=None)` 返回 None。位置和力为 [N,3]，晶胞和应力为 [B,3,3]，batch_idx 为 int32 [N]。全部张量同设备、连续、存储区间互斥。每次步进前检查历史、扩展拓扑与实际归属。力、应力、索引及前五项晶胞配置只读。原位更新坐标、晶胞、历史与工作区。对齐由调用方保证，输入晶胞须保持可逆。改变拓扑、参考或缩放须重建状态。通用历史与定胞共用。
- 对每体系的每个原子分别求一阶项 `Phi du + dPhi u` 和二阶项 `dPhi du`。取各自最大范数 a、b，选 [0,1] 内满足 `a α + b α² ≤ maxstep` 的最大系数。非正 maxstep 关闭限幅。控制量逐体系独立，浮点归约沿用 S9.2 约定。用独立 FP64 稠密逆、非对角晶胞和解析抵消例查验。[变胞对照](../packages/ops/test/torch/test_lbfgs_cell.py)逐步比较坐标、晶胞、缩放后的位移、步长系数、打包坐标和共轭力，并以实际保存的基点另建一份 FP64 稠密逆核对双循环。上述量沿用 S9.2 误差界。FP32 与独立 FP64 变形映射的连续基点相减时，差分会放大舍入误差。仅对这种对照下的未限幅方向和一、二阶最大范数使用 atol=3e-5、rtol=2e-5。FP64 各量取 atol=1e-12、rtol=1e-11。历史计数和环指针须完全一致。

### 分发与执行限制

注册表分别绑定 `torch_reference.lbfgs-prepare-cell-state-v1` 和 `torch_reference.lbfgs-step-coord-cell-v1`。两者的 Framework 私有桥接接受各自的选择，通用历史构造器增加 `variable_cell` 能力。定胞步进仍只接受 `fixed_cell`。默认、显式 Warp 和显式 Torch 的使用约定见 S9.1。公开 `LBFGSVariableCell` 的变胞选择、行列转换、阶段切换及补位见下文 S9.5。

构造时按批读取合法性和分配长度，步进按批读取一次合法性标量。矩阵逆用设备上三维叉积和行列式求解，非有限或奇异的参考晶胞报错。步前检查当前变形、体积、原子位置、力、应力、环游标及拓扑。调用方保持张量精度，变胞步进拒绝自动混合精度。手工改写只读参考、极度病态晶胞、更新后晶胞的物理合理性、图捕获及跨卡同步超出本次验收。

## S9.5 变胞公开优化器与 FIRE2 交接

`LBFGSVariableCell(model, *, backend="torch_reference", cell_force_scale=1.0, ...)` 使用 S9.4 的两项晶胞操作与共用历史分配器。按真实坐标设备和精度在首次分配时解析三个操作并在后续步进、补位时复用。保留默认及显式 Warp 的上游行为。变胞按图独立处理，每个体系至少一个原子，拒绝按组共享晶胞。接受 FP32/FP64 eager 前向。各量沿用上文单位。框架输入为 [N,3] 的坐标与力、[B,3,3] 的行晶胞与应力，位置和晶胞原位写回，力和应力由模型在新构型重新评估。用户应保持原子编号，不在历史间折回坐标。邻居和 PBC 由模型与已有 Hook 管理。

- 右手下三角行晶胞可以直接使用。周期体系还可配置每步执行的 `AlignCellHook`。入批预览对齐结果时保持原批次只读，真正执行时同步旋转位置、力、速度与应力。采用反对角转置 `J Hᵀ J`、向量反轴与 `J stress J` 调用 Ops。用非对角形变和解析应力验证行列约定。
- `FusedStage` 在入批时建立参考晶胞。FIRE2 可以在交接前改变当前晶胞。L-BFGS 首个有效更新保留参考，使用交接点的几何与力学输出，从空历史开始。阶段未激活时保存该段全部历史和晶胞字段。交接后的 FIRE2 状态保持冻结。按原子位移上限核对实际步幅。
- 变胞分段长度为原子数加二。按同一置换重排批次和状态。补位者用本体系的参考、缩放及新历史，留存者保留原历史。常规恢复假定同精度、同拓扑及同参数。验收范围为解析模型的前向调用与阶段组合。

### 组合调用示例

[阶段组合测试](../packages/framework/test/compatibility/test_lbfgs_variable_cell_reference.py)中的模型按当前几何返回能量、力和拉伸为正的应力。下例假定 `model` 已就绪，`batch` 含周期标记、晶胞和初速度，模型与批次位于同一设备。为便于逐步复核，两个阶段分别执行 3 步和 5 步。

```python
from nvalchemi.dynamics import FIRE2VariableCell, FusedStage, LBFGSVariableCell
from nvalchemi.dynamics.hooks.cell_align import AlignCellHook

device = batch.positions.device.type
warm = FIRE2VariableCell(
    model, dt=0.05, n_steps=3, backend="torch_reference", device_type=device
)
refine = LBFGSVariableCell(
    model, history_size=3, maxstep=0.09, n_steps=5,
    backend="torch_reference", device_type=device,
)
stage = FusedStage(
    [(0, warm), (1, refine)], hooks=[AlignCellHook()], device_type=device
)
result = stage.run(batch, n_steps=8)
```

外层 `AlignCellHook()` 在 L-BFGS 入批预览时绑定晶胞工具的执行器。即使初批已对齐，后续需要旋转的新体系也复用该选择。若需按最大力和应力退出，在精修阶段设置 `convergence_hook`，并为 `run` 提供足够的步数预算。

## S9.6 真实晶体对照约定

独立弛豫从原始晶体和空历史直接启动 `LBFGS` 或 `LBFGSVariableCell`。[独立探针](../probes/lbfgs_direct.py)按每次更新后同一构型的力和应力验收。定胞要求最大原子力范数 < 0.01 eV/Å，变胞另要求最大绝对应力分量 ≤ 0.1 GPa。入批时仅评估力的轮次跳过退出判定。补位后检查新体系迭代号为 −1，每个来源独立计数、只退出一次。[离线核验](../probes/check_lbfgs_direct.py)按来源核对输入和模型摘要、首个有效结果、阈值和退出步。探针在相同部署下额外保存 Batch、采样器、待补力标志和优化器状态，恢复范围见[独立实测](../reports/s96-direct.md)。

### 既有阶段交接集成实验

同一批 CIF 和 MACE-MPA-0 权重按 SHA256 核对，两端 FP64，普通 e3nn 为控制组，gxn75 cuEq 和海光 FastEq 为加速组。核对实际激活的层，每步重建邻居。FIRE2 预弛豫 10 步后使用变胞 L-BFGS。按来源索引统计实际更新，补位首轮仅评估力时排除该体系。仅在同一构型上最大原子力范数 ≤ 0.01 eV/Å 且最大绝对应力分量 ≤ 0.1 GPa 时计为收敛。分开记录收敛、预算退出和数值失败，每个 ID 只能退出一次。保存末态位置、晶胞、能量、力和应力。重启检查用同一批次和历史恢复后与连续轨迹对照。跨设备先比同构型单点，再按 ID 核对退出原因、末态和有效工作量。

每个来源按 CIF 清单位置匹配并携带原文件摘要。跨设备比较首次有效入批的同构型输出，FP64 的能量、力、应力绝对容差分别为 2e-7 eV、2e-7 eV/Å 和 2e-9 eV/Å³，相对容差 2e-8。长轨迹末态按体系比较物理退出和能量差，迭代次数单列。解析势轨迹门槛继续沿用 S9.5。性能评估分开记录进程首轮、同进程重建状态后的复跑、包含结果核对的循环墙钟及同步步进耗时。重启分支含额外模型调用，单独记录。
