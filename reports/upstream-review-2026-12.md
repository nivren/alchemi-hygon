# 海光移植跟随 Framework v0.4.0 和 Ops v0.6.0 的建议

2026-12-27，候选静态审查。建议立项做双包隔离升级，现有产品继续沿用原锁。优先打通批量变胞弛豫，等应用回归通过后再决定切换。若海光 Torch 依赖或物理回归无法通过，只回移有独立测试的修复。

## 来源与同步成本

| 包 | 现锁 | 官方候选 | 基线独有 / 候选独有提交 | 上游变化 / 与本地重叠文件 | 同路径 Python 三方合并有冲突 / 双改 |
|---|---|---|---:|---:|---:|
| Framework | 0.2.0 4dfe3723 | [v0.4.0](https://github.com/NVIDIA/nvalchemi-toolkit/tree/613b499f97694a0db988fddcaa790568f5415187) | 24 / 90 | 572 / 46 | 25 / 43 |
| Ops | 0.4.1 26dbceb6 | [v0.6.0](https://github.com/NVIDIA/nvalchemi-toolkit-ops/tree/a0900f6fafebefb32731a461fae12dec71905288) | 4 / 55 | 367 / 9 | 2 / 7 |

[冻结输入](../docs/UPSTREAM_CANDIDATES_2026_12.yaml)和[逐文件、接口和依赖差异](upstream-delta-2026-12.md)记录完整 SHA。后者统计 1265 / 380 项 AST 接口与导出差异，另有 129 / 87 项签名相同但实现变化。数量包含新增、字段、注解和测试等不同口径，不能解释为破坏性 API 数。三方试算对三棵树均存在且双方相对旧锁内容有变的 .py 文件执行 git merge-file -p 本地 旧锁 新版，按发生冲突的文件计数，排除了增删、改名和非 Python 文件。旧锁是移植差异的参照点，实际 Git 公共祖先更早。文本能合并仍需语义审查。

两仓库均分叉。Framework 旧侧含 4dfe372 的域分解修复、3f7e3d7 的重建能量守恒、c2a8eaa 的跨周期迁移和 d943abe 的应力归约。逐条核查行为是否已由新版等效实现。Ops 从公共祖先 200452c7 到旧锁的 13 个变化文件中，包内只改了 __init__.py 版本，剩余为文档、工具等。不要按独有提交数盲目重放历史。

## 必须先解决的依赖

- [Framework 元数据](https://github.com/NVIDIA/nvalchemi-toolkit/blob/v0.4.0/pyproject.toml)要求 Ops >=0.6.0,<0.7.0、Torch >=2.8、PhysicsNeMo >=2.2.0。两 tag 匹配，旧 Ops 不满足。两包的 Python 范围均容纳本机 3.12。
- [Ops 元数据](https://github.com/NVIDIA/nvalchemi-toolkit-ops/blob/v0.6.0/pyproject.toml)默认要求 warp-lang >=1.16.0，torch 可选依赖要求 Torch >=2.10。本机 2.9.0+das.opt1.dtk2604 满足 Framework 的 Torch 下限，低于 Ops 的 torch extra 下限。不能由此推断每条算子均需 2.10。先在独立环境验证海光发行版及 DTK 对应关系，或在 2.9 上逐项证明选定 DCU 子集可用并单列安装配置。禁止让解析器覆盖现有海光 Torch。
- Ops 顶层直接 wp.init()，Framework 的 dynamics/base.py 与 data/level_storage.py 顶层导入 Warp。先恢复可选导入与独立 Torch 存储，保留 NVIDIA 默认路径。检查默认和 DCU 安装配置的依赖、导入、wheel 内容及未安装可选组件的显式错误。当前 reference 环境缺 click 和 PhysicsNeMo 的历史问题一并复核。

## 按源码决策

| 位置 | 新版和当前差异 | 处理及验收 |
|---|---|---|
| [FusedStage](https://github.com/NVIDIA/nvalchemi-toolkit/blob/v0.4.0/nvalchemi/dynamics/base.py#L5288) | 新版每步向已注册的 ON_CONVERGE 观察者传掩码，包括全假。当前仅有收敛事件才调用，保留一次 any 判断。新版迁移还检查 reprime_pending | 旧调用者保持事件语义，逐个审计快照、计数和 sink。新版行为单列兼容模式，测试未收敛、连续迁移、需重算输出的阶段及补位，避免重复落盘 |
| [邻居 Hook](https://github.com/NVIDIA/nvalchemi-toolkit/blob/v0.4.0/nvalchemi/hooks/neighbor_list.py#L243) | 新版 ON_ADMISSION 重置旧成员的容量与位置参照，本地 HIP 按体系缓存 | 优先接入成员变化通知，保留显式 BackendSelection 和局部重建。检查同形换入、重排、晶胞剪切、PBC、边与镜像、容量、跨步能量漂移。实测后才考虑 auto |
| [MACE](https://github.com/NVIDIA/nvalchemi-toolkit/blob/v0.4.0/nvalchemi/models/mace.py) | 新增 train 参数，默认冻结权重，声明输出与导数能力 | 推理与训练入口分别测试。保留位置和应变梯度，训练用 train=True 验证力损失反向到参数。切换前重测推理时间，避免重复开发上游已有优化 |
| [Langevin](https://github.com/NVIDIA/nvalchemi-toolkit/blob/v0.4.0/nvalchemi/dynamics/integrators/nvt_langevin.py) | 本地 random_seed + step_count，新版设备 step_offset 与 checkpoint 的 rng_step_offset 联动 | Framework、Ops 和状态版本一起适配。旧状态缺字段按旧步数恢复，验证续算噪声序列。图回放另验 |
| [NHC](https://github.com/NVIDIA/nvalchemi-toolkit/blob/v0.4.0/nvalchemi/dynamics/integrators/nvt_nose_hoover.py#L278) | 构造保存 yoshida_order，两个链更新调用未显式传递，本地传 nloops | 保留 UBF-001 等修复，复验 3/5 阶、异构补位、冻结体系私有状态和扩展能量 |
| [晶胞力](https://github.com/NVIDIA/nvalchemi-toolkit-ops/blob/v0.6.0/nvalchemiops/dynamics/utils/cell_filter.py#L754) | 旧修复提交 6967a46 不是 tag 祖先，但候选已有 -V H⁻ᵀ S 及转置仿射变换 | UBF-009/011 数学核心可对齐。保留本地投影、梯度和限步测试，非正交有限差分通过后再退重复补丁 |
| 优化与多卡 | 新增 LBFGS、LBFGSVariableCell、NEB，Ops torch/fire2.py 有 reduce_partials 和 reduce_max_norm | 独立保留本地 ASE 全 Hessian BFGS、HIP Jacobi、按 ID 重启。L-BFGS 独立验收。单大体系先验证归属、halo、全局力与应力归约，不能据接口宣布多卡可用 |

一个具体的版本限制是 Ops 的 [batch_cluster_tile.py](https://github.com/NVIDIA/nvalchemi-toolkit-ops/blob/v0.6.0/nvalchemiops/torch/neighbors/batch_cluster_tile.py#L4431) 明确拒绝低于 2.10 的 fullgraph 精确 COO 路径。先在 eager 验证本地 MATRIX 与设备内 Torch 打包 COO，按功能登记限制。Ops sdist 只列 Python 源文件，也要从干净安装检查本地 HIP 源文件是否随包交付。

## 建议执行顺序和回退

1. **冻结回归起点**。以 b77bd4b 的 packages 为参照，保留旧锁和可安装的旧 wheel。新建个人同步分支、独立 worktree、独立虚拟环境与扩展缓存。先跑旧版与候选依赖检查和最小导入。保留原始失败日志。另按 UBF-001～016、LP 索引及后加的 BFGS、skin、掩码建立保留、已等效、待移植表。
2. **完整引入两个 tag 的历史**。在隔离工作树使用空的目标前缀分别以非 squash subtree 接入完整 tag，原子树的迁出、原样引入、适配分开提交。先对照 tag 树哈希、许可证和测试，保留旧基线完整历史。以旧锁到本地的差异逐模块移植，不用公共祖先直接替代旧锁。保留新增上游功能与测试，暂未接入的路径登记延期及失败行为。只有候选分支变更锁和 UPSTREAM 记录。
3. **先 Ops 后 Framework**。第一批恢复注册表、执行器、无 Warp 导入、Batch/LevelStorage、邻居与连续几何。第二批恢复 MACE、FIRE2、晶胞工具、BFGS、Hooks 和补位。第三批验证 NVE/NVT、重启。每批先 CPU 对照再做可用单卡限时验证。优先人工审查 level_storage.py、dynamics/base.py、cell_filter.py，试算分别有 15、14、12 个冲突区块。
4. **切换条件**。旧回归与新增上游相关测试逐项对照，解释每项差异。用相同 checkpoint、CIF、精度和容差复跑九例，至少覆盖三结构双精度类型 FIRE2 力与应力联合收敛、11 体系 ASE 对照、补位 ID、配对重启。重新测 1029/2030 原子完整步和峰值显存，分离冷启动与稳态，回归须定位。依赖、数值或关键性能问题未解决就继续使用旧分支与旧 wheel。提交证据并确认后才提升基线。
5. **长期维护**。按正式 tag 成对跟踪，先读 Framework 依赖范围再选 Ops。每轮冻结 SHA、生成差异、核对补丁、隔离验收。科学正确性修复可独立回移，功能与默认行为升级集中在版本分支。分布式、训练和 NEB 单设应用验收，不用候选导入成功替代。

## 重现静态差异

独立 bare 缓存按 [同步流程](../docs/UPSTREAM_SYNC.md)建立，保留旧锁和 Ops 6967a46 修复对象。以下命令不写产品版本锁。运行时使用与本次相同的工具、UPSTREAM.md 和 UBF 索引。

```bash
git -C artifacts/upstream-delta-cache/framework.git fetch --no-tags https://github.com/NVIDIA/nvalchemi-toolkit.git refs/tags/v0.4.0:refs/tags/v0.4.0
git -C artifacts/upstream-delta-cache/ops.git fetch --no-tags https://github.com/NVIDIA/nvalchemi-toolkit-ops.git refs/tags/v0.6.0:refs/tags/v0.6.0
.venv/bin/python scripts/upstream_delta.py --framework-repo artifacts/upstream-delta-cache/framework.git --ops-repo artifacts/upstream-delta-cache/ops.git --candidate docs/UPSTREAM_CANDIDATES_2026_12.yaml --output artifacts/upstream-delta-2026-12-check.md
```

没有运行新 tag 的源码、安装新依赖或验证新版本 HCU。旧基线的 CPU/HCU 结果见[优化复验](optimization-2026-12-27.md)。
