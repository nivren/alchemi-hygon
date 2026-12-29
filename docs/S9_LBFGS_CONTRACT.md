# S9 · L-BFGS 功能与数值契约

S9.0 基线为本地 develop `3925299`。框架与 Ops 分别以 [上游锁](UPSTREAM_LOCK.yaml) 中的 0.4.0、0.6.0 为准。S9.0 交付小体系 CPU FP64 数学对照。下文的 Torch 和 DCU 行为是后续验收条件，进度见[状态记录](STATUS.md)。

## 入口与依赖

| 层级 | 来源、符号和责任 |
|---|---|
| Framework | [优化器](../packages/framework/nvalchemi/dynamics/optimizers/lbfgs.py) 中的 `LBFGS`、`LBFGSVariableCell`，负责状态分层、分组、Hook 兼容性和原位更新。定胞按体系或组维护历史。变胞按体系处理，拒绝分组。 |
| 桥接 | [Framework Ops](../packages/framework/nvalchemi/dynamics/_ops/lbfgs.py) 转交状态构造与 `lbfgs_step_coord`、`lbfgs_step_coord_cell`。优化器延迟导入桥接，桥接顶层依赖 Ops Torch。 |
| 绑定 | [Ops Torch](../packages/ops/nvalchemiops/torch/lbfgs.py) 定义 `lbfgs_prepare_state`、`lbfgs_prepare_cell_state` 和两种步进、校验及可写参数。当前直接导入 Warp、流辅助函数和 Warp 状态。 |
| 算法 | [Ops 源码](../packages/ops/nvalchemiops/dynamics/optimizers/lbfgs.py) 的 `LBFGSState`、`LBFGSCellState`、归约、更新、步长、应用与变胞映射。依赖 Warp、分段归约、批索引和晶胞工具。分解见[计划](S9_AND_BEYOND_PLAN.md#底层计算拆分)。 |

保留上游默认调用语义。S9.1 经 Ops 注册表显式选择 `torch_reference`，状态和步进使用一致的后端。无 Warp 时显式 Torch 路径须能独立构造状态。缺依赖的上游路径、未知后端、未准入的 auto、HIP、Triton 及未支持的变胞请求须明确失败。禁止隐式拷回 CPU、变更精度或重置优化历史来继续计算。S9 限前向原位优化，梯度、高阶反传、JAX、编译与图捕获另行验收。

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

初值 `iteration=-1`、`alpha_step=1`，其他字段为零。每次调用更新坐标和状态，保留外部存储别名。输入力、索引、不同可写缓冲区之间禁止重叠。调用前校验形状、精度、布局、设备和历史容量，非法输入明确报错。索引值在组装批次时校验。空定胞输入允许零位移，单独核对空段计数器。自备归约 `compute_reductions=False` 要求调用方已写入本步匹配的归约量。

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
