# 当前开发状态

## S10.6 · 整路径退出、压紧与补位

显式 `torch_reference` 可用 `NEB.run(sampler=..., sinks=...)` 流式处理完整路径。
采样器设 `by_group=True`。三条混合尺寸路径共 34 个原子，每批最多两条。
容量 21 时，最后一条 21 原子的路径等待前两条退出。容量 31 时，首条退出后即补入，
活动路径延续 FIRE2 和攀爬状态。三种模式下 15 张图像各输出一次。
普通、立即攀爬和分阶段攀爬在海光与 H100 干净上游均为 260、141、140 步。
两端补位顺序一致，逐次坐标最大绝对差 5.00e−16。
验收限单卡 FP64 解析势、eager、改进切线和 FIRE2。下一项 S10.7 核对优化器与断点恢复。
[整路径契约](S10_NEB_CONTRACT.md) · [补位轨迹与上游对照](../reports/s106-neb.md)

## S10.5 · 不同图像数和原子数的多路径 NEB

显式 `torch_reference` 的静态批次支持路径间混合尺寸。解析双阱在 FP64 下合批运行
3×1、5×2、7×3 三条路径（图像数 × 每图原子数）。先普通后攀爬时，三条路径
分别在第 2、118、137 步收敛。先完成的路径保持冻结。海光和 H100 干净上游的逐次状态、
选峰、收敛步数一致，坐标轨迹最大绝对差 5.00e−16。限单卡 eager、改进切线和 FIRE2。
[分组契约](S10_NEB_CONTRACT.md) · [验收与复跑](../reports/s105-neb.md)

## S10.4 · 同形多路径 NEB

显式 `torch_reference` 按组构造最小像位移和弹簧。FP64 两条五图像双原子路径
在海光单卡和 H100 上游 Warp 上均完成普通、立即攀爬、先普通后攀爬三种 FIRE2 流程，
分别 137、131、159 步。按来源还原后与单独运行一致，峰值分别为组内索引 2、1。
此阶段的验证限定同形输入。异形路径验收见上节。
已更正 S10.3 备选路径的周期像诊断。旧探针移动半个超胞使两颗 Li 占据同一周期位置，
海光和干净上游均出现约 1.266 eV 偏差。按完整超胞平移后，两端弛豫结果一致。
[组内连接契约](S10_NEB_CONTRACT.md) · [轨迹、耗时和周期像复核](../reports/s104-neb.md)

## S10.3 · Li₂O 锂空位迁移

海光单卡显式 Torch 参考后端与 H100 上游 Warp，使用相同 FP64 MACE-MPA-0
权重，在 23 原子、五图像的定胞算例上各完成三轮。两端 L-BFGS 各 5 步，
IDPP 47 步，普通及攀爬 NEB 合计 37 步。正反向模型能垒均为 0.297764 eV。
已修复模型求力期间坐标带梯度导致 Torch NEB 投影失败的问题。
验收限本例选定的周期像、单卡和单路径。下一步验证整路径分组与批量补位。
[算例约定](S10_NEB_CONTRACT.md) · [双端能量和计时](../reports/s103-neb.md)

## S10.2 · 周期跨界、IDPP 和固定原子

单路径 FP64 解析案例在海光 Torch 和 H100 上游 Warp 均用 112 步完成 IDPP，
再用 93 步完成攀爬优化。每次模型求值时固定原子及端点都保持初值。
两端算得能垒 1.0000000000000353（解析值 1），逐帧坐标最大分量差 2.22e−16。
该算例用于验证几何和约束。下一步用实际晶体和 MACE 验证锂离子迁移。
[验收范围](S10_NEB_CONTRACT.md) · [复跑与上游对照](../reports/s102-neb.md)

## S10.1 · 单路径 NEB 和攀爬图像

显式使用 `NEB(model=model, backend="torch_reference")` 可以在无 Warp 环境中
用改进切线和 FIRE2 优化单条路径。海光单卡与 H100 上游 Warp 在五图像解析双阱
上均用 116 步收敛，能垒 1.000000000012，解析值 1，末态有效力最大分量差 3.33e−16。
普通、立即攀爬、先普通后攀爬通过单卡测试。当前范围为 eager 单路径。
下一步验证周期晶胞中跨界迁移的完整轨迹、IDPP 与优化器联用，再接真实锂离子迁移。
[接口和限制](S10_NEB_CONTRACT.md) · [双端验收](../reports/s101-neb.md)

## S10.0 · 路径插值与能量统计

无 Warp 环境可以导入 NEB、校验和插值路径。显式使用
`PathEnergyStatsHook(backend="torch_reference")` 对给定图像做分组能量统计。
双阱 5 个图像的内部峰值位于索引 2，相对端点能量差为 1。异长批次 1024 条路径的
FP32/64 端点参考能量、内部最高能量和图像索引与上游 Warp 均精确一致。
默认 NEB 力仍依赖 Warp。真实锂迁移能垒待验。
[接口约定](S10_NEB_CONTRACT.md) · [单卡与上游对照](../reports/s100-neb.md)

## S9.6 · 真实晶体与 gxn75 对照

海光与 gxn75 均从 CIF 直接启动 L-BFGS。定胞 32 × 92 原子全部达到力阈值，变胞三例及含锂 64 例全部达到力和应力联合阈值。定胞 FP32 两端最大末态能量差 7.73 meV/原子。海光在补位后跨进程恢复，48 次补位顺序与连续运行一致，3 个体系的更新次数有差异。显存记录覆盖一次 341 步的实际批次，长时间稳定性仍待验证。见[独立弛豫与重启记录](../reports/s96-direct.md)。

定胞 FP32 同参数重复各两次，四轮均 32/32 达标。同卡两次最大末态能差分别为 3.482、1.698 meV/原子，四组跨端对照为 1.359–3.567 meV/原子。固定输入重放 32 步，L-BFGS 每步最大坐标分量差 1.91e-6 Å。仅对初始力加入同端实测微扰，海光受控轨迹在第 32 步分离 0.01868 Å。模型同输入求力的数值波动与后续反馈放大均已复现，跨端初始力差和部分末态分歧仍需定位。见[定胞重复与差异定位](../reports/s96-replay.md)。

[实机报告](../reports/s96-gxn75.md)和[公共探针](../probes/lbfgs_mace_parity.py)记录 FP64 MACE-MPA-0 变胞阶段组合。每个晶体先做 10 步 FIRE2，再切换到 L-BFGS。海光 FastEq 和 gxn75 cuEq 各处理 64 个含锂晶体，容量 16，逐 ID 检查 48 次入批补位与空历史。更新上限 500 时两端各 64/64 满足力和应力联合阈值。三晶体另测活跃批次历史恢复后的一步重放。详见[组合工作流记录](S9_LBFGS_CONTRACT.md#s96-真实晶体对照约定)。

## S9.5 · 变胞 L-BFGS 公开入口与 FIRE2 交接

代码基线 `b6acf07`。显式 `LBFGSVariableCell(backend="torch_reference")` 通过 Ops 注册表选择通用历史构造、变胞状态构造和联合步进。首次入批确定执行器，后续补位复用选择。默认和显式 `warp` 保留上游绑定。[调用示例和状态约定](S9_LBFGS_CONTRACT.md)涵盖行晶胞转换、预览对齐、参考晶胞和按体系保存的历史。

- CPU 运行 `scripts/check_cpu_reference.sh`，Ops 通过 522 项、跳过 58 项，Framework 兼容性与 LJ 通过 361 项、跳过 80 项，生命周期选集通过 52 项、跳过 18 项。[变胞专项](../packages/framework/test/compatibility/test_lbfgs_variable_cell_reference.py)在 CPU 环境通过 18 项，另 6 项需单卡。CPU 核对能量独立求导得到的六个晶胞共轭力、初批和后续到达体系的对齐、混合阶段掩码、状态恢复、异构重排与采样器补位。文档示例以同一解析模型在 CPU 跑完 8 步，两体系均到达状态 2。
- 物理 4 号卡在巡检时利用率为 0，显存占用 2 MiB，未见 KFD 进程。项目环境 Torch 2.13.0、HIP 7.2、无 Warp，限制一张可见卡。专项共 24 项通过，其中单卡 6 项，退出码 0。FP32、FP64 各覆盖非默认流交接、解析势联合收敛和非默认流跨设备逐步对照。
- 两个非正交晶胞分别含 2 和 3 个原子。FIRE2 预弛豫 3 步后，L-BFGS 保留入批参考晶胞，取交接时的位置、晶胞、力和应力，历史从零开始。再执行 5 步，历史容量为 3。组合工作流与同设备分段重放的坐标、晶胞、力和应力逐步最大差均为 0。跨设备阶段状态、迭代、环指针和历史计数逐步一致。下表为 CPU 与单卡 8 步内最大绝对差。

| 精度 | 坐标 Å | 晶胞 Å | 力 eV/Å | 应力 eV/Å³ |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 4.17e-7 | 7.15e-7 | 4.17e-7 | 2.68e-7 |
| FP64 | 1.33e-15 | 2.22e-15 | 1.33e-15 | 7.77e-16 |

- 另以解析能量 `E = (∑ᵢ ‖xᵢ‖² + ‖H‖²_F)/2 − 4 log |det H|` 运行 50 步预算。CPU 与单卡两种精度均在第 20 步达到联合阈值。单卡 FP32、FP64 的最大原子力分别为 3.377e-5、3.375e-5 eV/Å，最大应力分量均约为 2.602e-5 eV/Å³。两体系晶胞均在绝对容差 3e-4 Å 内逼近 `2I`。
- 复测前先核对空闲设备。下例使用物理 4 号卡。

```bash
source scripts/activate_hygon_env.sh project
HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 145 .venv/bin/python - <<'PY'
import torch, pytest, importlib.util
from nvalchemi.data.storage_backend import current_storage_backend
assert torch.cuda.device_count() == 1 and torch.version.hip
print(torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0), 'Warp:', importlib.util.find_spec("warp"), flush=True)
assert current_storage_backend().family == "torch_reference"
rc = pytest.main(["-s", "-q", "--tb=short", "packages/framework/test/compatibility/test_lbfgs_variable_cell_reference.py"])
torch.cuda.synchronize()
raise SystemExit(rc)
PY
```

[gxn75 上游 Warp 实机对照](../reports/s95-gxn75.md)通过。两端 FP32、FP64 的 8 步轨迹在容差内一致，均在第 20 步满足联合收敛条件。FP64 下 2 和 256 个体系的 8 步耗时中位数分别为 H100 的 3.36 和 3.39 倍。证据限于解析势。MACE 真实晶体的长步收敛、单步恢复、持续补位和逐体系退出原因见 [S9.6 对照报告](../reports/s96-gxn75.md)。

## S9.4 · 变胞 L-BFGS 底层状态与步进

代码基线 `74c06b4`。显式 `torch_reference` 通过 Ops 注册表调用 [晶胞状态构造和步进](../packages/ops/nvalchemiops/lbfgs_cell_reference.py)，Framework 私有桥接已验证预解析选择。按体系保存参考晶胞，打包原子和晶胞，转换力和应力，共用定胞历史，按笛卡尔一、二阶位移共同限幅。入口、单位、布局、允许的写入和同步见[契约](S9_LBFGS_CONTRACT.md#s94-变胞状态与原位步进)。

- CPU 运行 `scripts/check_cpu_reference.sh` 退出码 0。Ops 通过 522 项、跳过 58 项，Framework 兼容性与 LJ 通过 343 项、跳过 74 项，生命周期选集通过 52 项、跳过 18 项。变胞专项 CPU 通过 51 项。含能量虚功有限差分核对六个共轭力、零力往返、一阶位移精确抵消时的二阶限幅、无效拓扑和存储冲突在写入前拒绝、可替换执行器、无 Warp 桥接。
- [七步逐体系对照](../packages/ops/test/torch/test_lbfgs_cell.py)使用两个非正交参考晶胞及非单位初始形变，原子数 [1,3]，缩放 1.3，历史容量 2，单步上限 0.05 Å。对同一次力和应力评估，NumPy FP64 独立求解变形、重建稠密逆 BFGS 并二分求限幅系数。每一步对照坐标、晶胞、方向、打包量、限幅、历史计数与环指针。下表为所有体系所有步的最大绝对误差，历史计数及环指针完全一致。

| 设备 | 精度 | 坐标 Å | 晶胞 Å | 步长系数 | 同一打包基点的方向差 |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | FP32 | 4.46e-7 | 9.81e-7 | 1.42e-7 | 3.67e-7 |
| DCU | FP32 | 5.60e-7 | 9.79e-7 | 1.01e-7 | 2.96e-7 |
| CPU | FP64 | 1.12e-15 | 1.78e-15 | 4.06e-16 | 1.34e-15 |
| DCU | FP64 | 8.89e-16 | 1.78e-15 | 3.41e-16 | 8.89e-16 |

- 首次 FP32 对照的未限幅方向超出定胞初始容差。分别从 FP64 几何和实际保存的打包基点构造稠密逆，单卡方向差从 2.46e-5 降至 2.96e-7。对独立变形映射下的 FP32 原始方向和一、二阶位移上界单设绝对容差 3e-5。坐标、晶胞、实际打包步长及同基点方向保持原界。单卡 FP32 和 FP64 实际打包步长最大差分别为 4.09e-7 和 4.45e-16。
- 项目环境 DTK 26.10，Torch 2.13.0，HIP 7.2，BW1000 64G gfx936，未安装 Warp。首次只读巡检物理 4 号卡为空闲，无 KFD 进程。复测前利用率为 0，显存 2 MiB，仅项目 CPU 测试进程在 KFD 列表中，显存用量 0 MiB。限定物理 4 映射到逻辑 0。专项文件共 53 项通过，含两项 DCU 非默认流测试，其余使用 CPU。按步读回，无预热、无性能计时。复测命令如下，返回后显式同步，退出码 0。

```bash
source scripts/activate_hygon_env.sh project
HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 110 .venv/bin/python - <<'PY'
import torch, pytest
assert torch.cuda.device_count() == 1 and torch.version.hip
rc = pytest.main(["-s", "-q", "--tb=short", "packages/ops/test/torch/test_lbfgs_cell.py"])
torch.cuda.synchronize()
raise SystemExit(rc)
PY
```

S9.4 覆盖显式 Torch 的变胞底层前向路径。上游 Warp 运行对照仍待补。Framework 公开入口与阶段交接见上文 S9.5。真实晶体长步收敛按 S9.6 验收。

## S9.3 · 定胞 L-BFGS 公开优化器与批次生命周期

代码基线 `53926d6`。[定胞公开入口](../packages/framework/nvalchemi/dynamics/optimizers/lbfgs.py)通过 `LBFGS(model, backend="torch_reference")` 使用 Ops 注册表。首次分配时按实际数据解析构造与步进，补位沿用构造选择。按体系或连续组分段，`redistribute_state` 随体系行一起重排原子历史。定胞默认及显式 Warp 遵循上游绑定。详见[调用与重启约定](S9_LBFGS_CONTRACT.md#s93-定胞公开优化器和批次生命周期)。

- CPU 在项目环境隐藏设备后运行 `scripts/check_cpu_reference.sh`，退出码 0。Ops、Framework 兼容性与 LJ、生命周期分别通过 471、343、52 项，跳过 56、73、18 项。之后将连续补位增加为跨设备用例，单独复跑[公开入口回归](../packages/framework/test/compatibility/test_lbfgs_reference.py)，CPU 15 项通过，5 项单卡用例在下述运行中通过。
- CPU 覆盖按组与拼接轨迹、原子冻结、已退出行的坐标及两层状态逐字段冻结、恢复后按来源置换及续跑、阶段交接、采样器与历史隔离。退出后核对留存者全部 19 个字段，补位者的迭代号为 −1、有效历史数为 0。首个有效步与该体系单独运行对齐。阶段切换分别执行 3 步和 2 步，与两个独立优化器依次运行的结果对照。
- 定胞、解析势 `E=Σ(x²+2y²+3z²)/2`，原子数为 1、4、2 的三个体系同批，历史容量 3，单步上限 0.2 Å。收敛钩子以最大原子力范数 1e-4 eV/Å 为阈值，预算 60 步。CPU 和单卡各两种精度均在 11 步内全部退出，晶胞逐项相等。下表另列独立 7 步 CPU 对 DCU 逐步对照的最大绝对误差，非默认流上核对环指针、迭代号、有效对数及循环控制值，整数逐项一致。

| 精度 | CPU 末态最大力 eV/Å | DCU 末态最大力 eV/Å | 坐标误差 Å | 力误差 eV/Å | 方向误差 |
|---|---:|---:|---:|---:|---:|
| FP32 | 7.78477e-5 | 7.78498e-5 | 5.96e-8 | 2.38e-7 | 3.58e-7 |
| FP64 | 7.78512e-5 | 7.78512e-5 | 2.22e-16 | 4.44e-16 | 7.77e-16 |

- 另用 FP64 和原生采样器连续补位，6 个体系每批至多 2 个体系、7 个原子。按每体系 4 步预算退出。核对来源索引恰好覆盖 0–5，体系 ID 无重复。CPU 和 DCU 写出的末态逐一对照每个来源的独立 CPU 运行，坐标取 atol=1e-12、rtol=1e-11。
- DTK 26.10，Torch 2.13.0，HIP 7.2，BW1000 64G、gfx936。两次均在启动前只读检查物理 4 号卡。首次利用率和显存占用为 0，无 KFD 任务。复测时利用率 0、显存 2 MiB，KFD 列表中的项目 CPU 回归进程占用设备内存 0 MiB。限定物理 4 映射到逻辑 0。首轮选中 6 项通过，加入补位后复测 8 项通过，含 CPU 3 项和单卡 5 项。使用下列命令复现，实际运行由同一项目 Python 调用 `pytest.main`，检查单卡可见并在返回后执行 `torch.cuda.synchronize()`，退出码 0。数值验证按步读回，无预热及性能计时。

```bash
source scripts/activate_hygon_env.sh project
HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 110 .venv/bin/python -m pytest -s -q --tb=short packages/framework/test/compatibility/test_lbfgs_reference.py -k 'batched_relaxation or single_card_trajectory or repeated_admission'
```

S9 M1 的验收范围为上述定胞前向路径。环境缺少 Warp，上游实机对照仍待补。真实晶体长程弛豫及性能按 S9.6–7 验收。下一步 S9.4 处理变胞自由度、应力与晶胞力转换、信赖域和非正交晶胞往返。

## S9.2 · 定胞 L-BFGS 坐标步进

代码基线 `8045e5c`。显式选择 `torch_reference` 后，[Ops 步进](../packages/ops/nvalchemiops/lbfgs_reference.py)在原设备更新基点、曲率环、方向、限幅和坐标。状态与步进分别登记，Framework 的私有桥接传递预解析的步进选择。[算子契约](S9_LBFGS_CONTRACT.md)记录默认 Warp、张量校验及外部归约的行为。S9.3 将接入公开优化器、分组和冻结、退出与补位，并验收单卡批量弛豫。

- 在项目环境隐藏设备后执行 `scripts/check_cpu_reference.sh`，退出码 0。Ops、Framework 兼容性和 LJ、生命周期分别通过 471、328、52 项，跳过 56、69、18 项。[步进测试](../packages/ops/test/torch/test_lbfgs_step.py)中 19 项在 CPU 通过，2 项在设备上复测。覆盖解析二次型、零力和非下降重启、阈值等号、满环拒绝、空批、并存的不同历史决策、外部归约、非法输入与后端冲突。[隔离导入测试](../packages/framework/test/compatibility/test_optional_imports.py)屏蔽 Warp，验证已解析选择经私有桥接更新坐标。
- 以各体系独立的 [NumPy FP64 稠密逆 BFGS](../packages/ops/test/torch/test_lbfgs_oracle.py) 对照异构批次 `[1,0,4,2]`。CPU 两种精度分别用历史容量 1、2、6 跑 5、7、15 步。逐步核对位移、方向、步长、斜率、有效历史对和环指针。计数与槽位精确匹配。下表报告逐步最大绝对误差，CPU 行取三个容量中的最大值。

| 设备 | 精度 | 位置 Å | 未缩放方向 | 步长系数 |
|---|---|---:|---:|---:|
| CPU | FP32 | 5.90e-8 | 3.07e-7 | 5.69e-9 |
| CPU | FP64 | 1.12e-16 | 8.89e-16 | 1.39e-17 |
| DCU | FP32 | 5.68e-8 | 3.07e-7 | 6.01e-9 |
| DCU | FP64 | 6.94e-18 | 4.45e-16 | 6.94e-18 |

- DTK 26.10、Torch 2.13.0、HIP 7.2，BW1000 64G gfx936。启动前 hy-smi 查询物理 4 号卡利用率和显存占用均为零，无 KFD 进程。设置 `HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，仅逻辑 0 可见，限时 90 秒。项目 Python 先检查设备数，再以 `pytest.main` 运行下列用例，结束后执行 `torch.cuda.synchronize()`。非默认流上状态和步进各两种精度，4 项通过，退出码 0。步进容量 2、7 步，逐步读回作对照，无预热及计时。

```bash
source scripts/activate_hygon_env.sh project
HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 90 .venv/bin/python -m pytest -q -s --tb=short packages/ops/test/torch/test_lbfgs_step.py packages/ops/test/torch/test_lbfgs_state.py -k current_stream
```

当前环境缺少 Warp，默认入口的依赖错误已检查。上游 Warp 实机对照、变胞、真实晶体收敛和性能待验。Torch 前向参考每批读取一次索引和历史合法性标量，DCU 有一次主机同步。

## S9.1 · 定胞 L-BFGS 状态构造

从 S9.0 的数学样例推进到[定胞状态构造](S9_LBFGS_CONTRACT.md)。显式 `torch_reference` 或已解析的 `BackendSelection` 经注册表与通用执行器分配 19 个张量。Framework 私有 `_build_state` 接受已解析的选择，沿用两层 Batch。默认及显式 Warp 路径保留上游依赖，原始 `nvalchemiops.torch.lbfgs` 绑定仍需 Warp。S9.2 将用独立 FP64 对照验收定胞坐标步进。完整优化器仍为 planned。

- 代码基线 `3d3e9b4`。隐藏设备后执行 `scripts/check_cpu_reference.sh`。Ops、Framework 兼容性和 LJ、生命周期三组分别通过 452、328、52 项，跳过 54、69、18 项。定向回归覆盖[状态](../packages/ops/test/torch/test_lbfgs_state.py)、[登记清单](../packages/ops/test/torch/test_backend_registry.py)、[隔离导入和分段存储](../packages/framework/test/compatibility/test_optional_imports.py)。Ops 状态与注册表定向组通过 57 项，另有两个设备专用用例在 CPU 环境跳过，随后单卡通过。
- 项目环境无 Warp，空闲物理 4 号卡映射为逻辑 0。用 `HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 timeout 75 .venv/bin/python -m pytest -q packages/ops/test/torch/test_lbfgs_state.py -k current_stream` 复测。FP32、FP64 两例通过，逐字段检查形状、精度、连续性、存储独立性和初值，初值容差均为零。调用方非默认流上另核对 Framework 异构分段 [1,4,2]、含空段 [0,3,0] 和空批 []，两种精度共 6 组，所有状态视图与 Batch 字段共享对应张量。
- 以上范围仅为定胞状态初始化与选择边界。安装 Warp 的上游路径、真实步进、收敛和性能待验。未改变上游版本锁。

## S9.0 · 定胞 L-BFGS 契约和 CPU 对照

S8 与[计划稿](S9_AND_BEYOND_PLAN.md)已合入 develop，Gitee 和 GitHub 的 develop 均在合入后核对到 `3925299`。合入前的 CPU 回归中，Ops、Framework 兼容性与 LJ、生命周期三组分别通过 406、327、52 项，跳过 52、69、18 项。合并树与测试分支树一致。

[算子契约](S9_LBFGS_CONTRACT.md)记录上游依赖、状态布局、环形历史、步长、退出和补位规则。[CPU FP64 样例](../packages/ops/test/torch/test_lbfgs_oracle.py)用 NumPy 稠密矩阵独立计算小体系，覆盖首步归一化、逐原子限幅、两对历史、拒绝覆盖、曲率等号、零力重启、空输入和错误。项目环境隐藏设备后执行以下命令，7 项通过。

```bash
source scripts/activate_hygon_env.sh project
HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q packages/ops/test/torch/test_lbfgs_oracle.py
```

耦合二次势从原点起步，关闭位移上限，历史长度 2。三步依次达到 (1, 0, 0)、(1.5, −0.5, 0)、(4/3, −1/3, 0)，与解析极小点的最大坐标绝对误差为 5.55e-17。双原子首步最大位移为 0.2 Å。

项目环境中优化器模块可导入。无 Warp 时桥接和 Ops Torch 导入失败。上游 Ops 数值与 Torch 绑定测试收集在 dynamics/conftest.py 导入 Warp 处阻塞，Framework 测试收集在 Ops Torch 顶层导入 Warp 处阻塞。当前产品 L-BFGS 保持 planned，尚无 Torch 步进、Warp 对照或 DCU 验证结果。下一个验收点为 S9.1 的无 Warp 状态构造、显式 Torch 登记和非法请求测试。

## 2026-12-29 · S8.5、S8.6、S8.8 / M2

存储源码基线 fd4a531。单卡 gfx936 显式 `storage_backend("hip")` 已登记，分段写入、压紧、邻居重定位、展开使用原生内核，体系级三入口复用设备 Torch。海光无作用域默认 Torch。两包独立构建、无 Warp 成对安装通过，63 组逐元素对照通过，128 体系连续补位由 50.00 降至 35.14 ms。MACE 变胞核对中存储只占极小比例。auto 保持拒绝。[M2 准入与边界](../reports/s8-m2.md) · [七入口实测](../reports/s8-5-storage.md)

## 2026-12-29 · S8 M1

海光默认存储已切到 Torch，显式 None 保持上游。CPU 和 HCU4 单卡默认入口、32 个定胞、四组变胞、两例 FIRE2→ASE、11 种宽度重启及 S7 双臂 64 晶体验收通过。历史探针和能量漂移 Hook 已迁移。详见[证据与限制](../reports/s8-m1.md)。

## 2026-12-29 · S8.1 存储分发

显式 torch_reference 的七个入口已登记，分段索引经 Ops 分发，框架集中处理容量和邻居重定位策略。CPU 常规门通过，HCU4 单卡存储 23 项和 Batch 索引选测 23 项通过。默认仍沿用上游，Warp 实机、多卡、原生 HIP 存储与完整应用待验。[验证报告](../reports/s8-1-storage.md)

## 2026-12-29 · S8.0 兼容性复查

[开发计划](S8_PLAN.md)与[差异清单](../reports/s8-0-compatibility.md)已建立。c3ed24b 的无 Warp CPU 默认 defrag 复现导入失败，显式 Torch 通过。海光环境默认选择安排在 S8.3，应用验收见 S8.4。

## 2026-12-28 · S7 复核与收口

旧版 `9ee1a1a` 现由独立工作树与重新创建的环境运行，原备份仅归档。Bash、Zsh 均通过 project → legacy → project 切换和两套冻结清单核对。BW1000 复跑 64 晶体配对，80 步来源 ID 和活动数一致，每个结构仅入场一次，全部在 10 步上限退出。范围和误差见[复核记录](../reports/upstream-s7-2026-12.md)。按约定跳过 S7.3。

## 2026-12-28 · S7.1–S7.2 收口与本地 `develop` 基线切换

Framework `0.4.0` 与 Ops `0.6.0` 适配分支 `sync/upstream-2026-12` 已完成独立 `+dcu` wheel 构建（Ops `0.6.0+dcu`、Framework `0.4.0+dcu`）及 Torch 2.13 / DTK 26.10 离线 80 包解析，CPU 与 BW1000 单卡各 6 项参考探针通过。复现 `expandable_segments:True` 下跨流分配触发 `hipErrorOutOfMemory` 的条件，新增显式 `nvalchemi.dynamics.hip_caller_stream()` 上下文策略。在独立安装的 `+dcu` 环境完成 64 个含 Li 晶体（573 原子、FP64 e3nn、HIP 邻居、变胞 FIRE2 10 步）配对验证：应用默认 `expandable_segments=true` 配合 `hip_caller_stream()` 退出 0，相对关闭可扩展段对照的能量/力/应力/MIC 最大差均在 `3e-14` / `2.31e-15 Å` 以内，`peak_reserved` 由 `3432.00 MiB` 降至 `2504.00 MiB`。按约定跳过 S7.3 并合入本地 `develop`，项目默认 `.venv` 与 `scripts/activate_hygon_env.sh project` 同步切换至 DTK 26.10 / Torch 2.13（旧环境备份为 `.venv.bak-dtk2604`），未自动推送远端。未覆盖完整长步收敛、多卡或放行 `auto`，详见[验收文档](S7_DCU.md)与[验证报告](../reports/upstream-s7-2026-12.md)。

## 2026-12-28 · S6 候选集成评审

BW1000 单卡、FP64、32 个晶体。相对 9ee1a1a 的三步任务中位耗时增加 1.77%–2.16%，逐帧数值通过，FIRE 重复出现长尾。恢复旧调度导入，修正求逆显存错误误报。下游应用默认分配器测试失败，关闭 expandable_segments 后两版均返回 32 条记录，全部达到五步上限。候选尚未集成，详见[评审与回退](../reports/upstream-s6-2026-12.md)。

## 2026-12-28 · S5 单卡候选验收

Framework 0.4.0 与 Ops 0.6.0 的公开示例 01–09 在 CPU、BW1000 两组安装包环境通过。修复融合 BFGS 与保守力模型的输入梯度作用域，恢复 LJ 参考路径和注册表回归。CPU 入口 768 项通过、129 项跳过。FP64 三结构短任务相对 9ee1a1a 的中位耗时变化为 FIRE −4.26%、FIRE2 −4.43%、NHC +0.64%。首次模型加载约增加 0.24–0.28 秒。未授权自动集成或放行 auto。详见[报告](../reports/upstream-s5-2026-12.md)与[样本](../reports/upstream-s5-samples-2026-12.json)。

## 2026-12-28 · S4 候选分支

S4.1–4.5 已完成限定验收。显式 Torch 路径覆盖阶段补位与快照、NVE、Langevin、NHC、变胞 FIRE/FIRE2 和 ASE 全 Hessian BFGS。BW1000 单卡验证离线 MACE-MPA-0 水分子力损失反传及显式 HIP BFGS。Torch 参考特征分解可能同步到主机，调用前已提示。默认 Warp、L-BFGS、多卡与性能尚未验收。以[报告](../reports/upstream-s4-2026-12.md)为准，下列 S4.1 记录为过程中间结果。

## 2026-12-28 · S4.1 已退出体系的坐标和速度

新增 `packages/framework/test/dynamics/test_single_loop.py::TestFusedStage::test_graduated_kinematics_stay_frozen`，env213 CPU、显式 Torch reference 存储下通过。两个单原子体系以非零速度和力开始，DemoDynamics 执行一步后，已退出体系的坐标和速度逐元素完全不变，活跃体系两者均更新。未覆盖其他积分器、补位或 DCU。日志见主工作树 artifacts/upstream-sync-2026-12/s41-kinematics.log。

## 2026-12-28 · S4.1 已退出体系的模型输出

原测试 `packages/framework/test/dynamics/test_single_loop.py::TestFusedStageSubstageHooks::test_shared_compute_preserves_graduated_model_outputs`
在 env213 CPU、显式 storage_backend("torch_reference") 下通过。三个单原子体系分别处于阶段 0、阶段 1 和退出状态。执行一次 FusedStage.step 后，已退出体系的力各分量保持 −13，能量保持 −11。沿用上游实现。仅验证共享模型计算的输出保护，未覆盖坐标、速度、补位或 DCU。日志见主工作树 artifacts/upstream-sync-2026-12/s41-frozen.log。

## 2026-12-28 · S4.1 首项检查

候选 Framework 0.4.0 已保留 FusedStage.step 无新退出时返回 None 的语义。原测试
`packages/framework/test/dynamics/test_single_loop.py::TestFusedStage::test_counter_and_hook_graduation_reported_in_exit_converged`
在 env213 CPU、显式 storage_backend("torch_reference") 下通过。第一步无人退出，第二步计数器与收敛 Hook 分别触发两个体系退出。沿用上游实现，未移入旧补丁。日志位于主工作树 artifacts/upstream-sync-2026-12/s41-exit.log。未验证 DCU、冻结体系或补位。

## 2026-12-28 · S3.5 隔离分支

Ops 显式 hip + cell_list_torch_geometry 支持 HIP 构图、设备内 Torch 距离与向量。单卡 FP32/64 周期全表 MATRIX 和 COO 测试覆盖一、二阶导数和小模型力损失反传。独立 HIP 几何内核仅前向，未注册。默认选择不变。见[报告](../reports/upstream-s35-2026-12.md)。

## 2026-12-28 · S3.4 隔离分支

显式 hip 的 Cell List 批量全表已接入 compute_neighbors 和 NeighborListHook，支持带晶胞及 PBC 掩码的 MATRIX、COO 和按体系缓存。仅验证单卡 eager 拓扑，auto、几何梯度和性能均未放行。见[验收报告](../reports/upstream-s34-2026-12.md)。

## 2026-12-28 · S3.3 隔离分支

显式 torch_reference 已接通 compute_neighbors 和 NeighborListHook 的 dense、cell_list 策略。周期半表使用 cell_list。Ops 0.6.0 的位移方向与旧版相反。下游消费向量的力和能量代码接入时需重新核对符号。单卡验证范围见[报告](../reports/upstream-s33-2026-12.md)。

## 2026-12-28 · S3.2 隔离分支

Ops 已恢复后端注册和执行器加载，Framework 通过显式 storage_backend("torch_reference") 使用 Torch 存储。S3.1 的三个分组失败用例在该上下文下均通过 CPU 与 HCU4 回归。默认请求仍走上游 Warp。邻居构图和动力学执行器待迁移。见[验收报告](../reports/upstream-s32-2026-12.md)。

## 2026-12-27 · S3.1 隔离分支

无 Warp 和 PhysicsNeMo 时已可导入 Batch、Dynamics 公开类型、MACEWrapper 和训练策略。
候选 wheel 在 CPU 通过 4 项专项测试，在 HCU4 通过 Batch 构造和分组。分组写入相关的
3 项上游 CPU 测试仍在 buffer_kernels 加载时失败。尚未恢复完整存储、动力学与模型执行。
见[范围及原始日志索引](../reports/upstream-s31-2026-12.md)。

## 2026-12-27 · S2 隔离分支

当前 packages 已原样导入 Framework v0.4.0、Ops v0.6.0，状态为 Candidate。
原有 DCU 后端与本地测试仍由 9ee1a1a 保存，待分批恢复。无 Warp 环境下公开 Batch、Dynamics
和 MACEWrapper 导入受阻。Framework 上游文件头检查有一处原生失败。
见[核验报告](../reports/upstream-s2-2026-12.md)和[逐文件迁移表](../reports/upstream-s2-files.tsv)。

## 以下为原 develop 和 S1 记录

更新：2026-12-27。此页汇总当前基线、已验证范围与限制；完整应用场景见
[实现状态与应用能力矩阵](IMPLEMENTATION_STATUS_MATRIX.md)，逐特性条件见
[特性契约](FEATURE_COMPATIBILITY.yaml)，原始日期的结果见[验证报告索引](../reports/README.md)。

## 当前基线

2026-12-27 本地 develop 已快进到 9ee1a1a。独立 sync/upstream-2026-12 分支完成
[候选环境 S1](../reports/upstream-s1-2026-12.md)。两包构建和指定隔离模块通过，
原样 Batch、Dynamics 和 MACEWrapper 导入受 Warp 阻塞。生产环境和上游锁保持原样。

- 本地 `develop` 已纳入 ASE-compatible BFGS 的四个原始提交，集成记录为 `42f3f19`；
  此集成当时未推送。具体 refs 状态应通过 Git 实时检查。
- 正式源码位于 `packages/framework` 和 `packages/ops`；版本及上游来源见
  [UPSTREAM_LOCK.yaml](UPSTREAM_LOCK.yaml)。`external/` 为只读上游参考，不是安装源。
- 项目环境入口与外部模型、结构文件说明见[环境指南](DEVELOPMENT_ENVIRONMENT.md)。
  面向具体材料的应用入口另属下游 `alchemi-app`。

## 当前能力摘要

| 功能 | 已有窄范围 | 主要限制 |
| --- | --- | --- |
| 邻居与几何 | Torch reference 支持周期/非周期、full/half、MATRIX/COO、Batch 与连续几何梯度；显式 HIP 支持 periodic Batch/full-list、FP32/64、当前胞重建和 [Hook 正 skin 缓存](HIP_NEIGHBOR_SKIN_CONTRACT.md) | COO 用设备内 Torch 打包，不进入 auto；无全非周期/half、旧 plan 变胞复用或完整 DomainParallel；正 skin 的生产性能未验证 |
| 真实模型与固定胞 dynamics | MACE/MPA-0 单点、NVE/FIRE/FIRE2 短流程、Langevin 与 NHC reference 有指定 CPU/HCU 证据 | 各模型、dtype 和输入需单独验证；长真实势轨迹、完整 checkpoint 及生产吞吐尚未普遍验收 |
| 变胞弛豫 | stress/cell-force、晶胞工具和 FIRE/FIRE2 工作流有窄验证；HIP 邻居 FIRE2 的三种 Li/Na 结构在指定条件下联合收敛 | 不代表任意材料全目录收敛或 NPT/NPH；个别样本预算退出、精度敏感性需参见报告 |
| ASE-compatible BFGS | 固定胞/UnitCellFilter 3N+9、异构 Batch、按 ID 状态及配对重启；显式 HIP Jacobi 在指定构建通过数值门 | 指定 FP64/eager/gfx936 构建；广义力阈值不同于物理原子力；其他设备、compile、梯度、多卡和生产规模未验收 |
| 分布式、长程与训练 | 保留上游接口、部分通信与梯度基础证据 | 单大体系 DomainParallel、NPT/NPH、长程和真实 MLIP 完整训练流程尚无完整 DCU 应用验收 |

支持范围按操作、设备、dtype、输入和梯度分别判定。Torch reference 在 HCU 运行不等于
优化内核或生产性能通过。具体边界见[后端能力矩阵](BACKEND_CAPABILITY_MATRIX.md)。

## 最近集成与验证

2026-12-27 个人分支产品代码 b77bd4b 完成收敛掩码与 HIP skin 缓存复验。
CPU 基线 669 通过、5 跳过，HCU4 可见的定向套件 128 通过（包括 CPU 和 mock）。
[微测和限制](../reports/optimization-2026-12-27.md)。已快进合入本地 develop。
Framework v0.4.0 / Ops v0.6.0 已完成[静态审查](../reports/upstream-review-2026-12.md)，产品锁不变。

2026-11-06 本地 `develop` 集成 BFGS 四个提交；使用 `e3605c1` 源码的独立候选复验：
CPU reference 669 passed / 5 skipped；HCU4 六项基础 smoke、BFGS Ops 18、Framework 24、
原 rocSOLVER 39 和11体系十步 ASE 比较通过，重启逐位一致。CPU 跳过含三项缺 Warp
对照、两项 HCU 参数；后两项已在 HCU 门通过。

本轮未重新运行历史真实模型完整 CSP、wheel/sdist 或性能套件；其范围和结果仍以原报告为准。
详见[本地集成报告](../reports/partner-reference-stage1-integration-2026-11-06.md)、
[BFGS 最终审阅](../reports/g2-ase-bfgs-delivery-review.md)和
[HIP FIRE2 三样本补测](../reports/g2-hip-fire2-convergence-2026-10-09.md)。

示例验证：`examples/01_batch_neighbors.py` 已对默认小体系和分子晶体/锂化合物 CIF
运行；CPU Torch reference、HCU4 Torch reference 与显式 HIP 的邻居集合/shift 均与 ASE
对照一致，见[项目示例](../examples/README.md)。这只验证指定输入的一次邻居计算，
不扩大后端能力范围。

`examples/02_mace_variable_cell.py` 与 `examples/03_mace_single_point.py` 分别展示
变胞弛豫和单点计算，使用 MACE-MPA-0 与周期 CIF 的指定 CPU/HCU 运行证据，详见
[项目示例](../examples/README.md)。示例的收敛与数值结果限于记录的模型和输入。
`examples/04_mace_nve.py` 的周期结构短轨迹已与 ASE 独立积分逐帧对照，
限于记录的 CPU/HCU 输入和极短运行；长期能量守恒与热平衡尚未验收。
`examples/05_mace_bfgs.py` 展示 ASE-compatible BFGS 变胞弛豫；指定 CPU 短步与
HCU 显式 HIP 小样本的独立 ASE 末态对照见[项目示例](../examples/README.md)。
`examples/06_fire2_bfgs.py` 将 FIRE2 与 BFGS 顺序衔接；指定 CPU/HCU 单结构的
交接与末态核验见同一示例说明，不扩大自动阶段迁移或完整流水线的验收范围。

## 当前下一步

首轮六个示例已纳入本地 `develop`；纯 Git 导出目录复用项目环境的 CPU 短流程全部通过。
`07_mace_nvt.py` 已补充 NHC 固定胞 NVT 的 CPU/HCU 短流程和独立 ASE 逐帧对照，
不代表真实材料热平衡或长期统计验收。候选 wheel 已在 dcu2 新建 reference 环境安装验证；
默认依赖检查仍缺 click 和 nvidia-physicsnemo，范围与清单见[交付检查](../reports/reference-delivery-check-2026-11-07.md)。
`08_batch_relax_refill.py` 已补充三个锂钠结构的 CPU/HCU 异构批量变胞 BFGS 与
自动补位，指定末态与独立 ASE 对照通过。含 46 原子分子晶体的 HCU 混合批次也已
完成 92 个全局步，CPU 末态能量/力范数重算通过；对应 CPU 完整运行仍记为超时。
`09_bfgs_restart.py` 已补充单结构变胞 BFGS 保存状态与续算，指定 CPU/HCU
独立进程续算与连续短运行对照通过；九例已覆盖本轮计划的入门范围。候选 wheel 的指定 reference 环境安装检查已完成，
完整流水线重启、通用默认安装与新机器部署不在此次验收范围内。

本轮参考版本整理已收口，固定参考提交为 `e7fda9d5404d7c042ff7ad370e5f024f43d8a428`，
包含已合入的开发成果、九个示例和交付检查报告；本次收尾仅修正文档中的任务状态。
使用入口为根 README、[项目示例](../examples/README.md)和
[环境指南](DEVELOPMENT_ENVIRONMENT.md)。已知安装差异继续保留在环境说明和交付检查中，
不作为本轮追加开发任务，也不要求重新制作源码归档。

后续工作按[开发计划](PARALLEL_DEVELOPMENT_PLAN.md)的暂停边界另行确认。
NPT/NPH、DomainParallel、生产 Triton/HIP dynamics 等仍需单独规划与验收。

## 验证和设备约定

- CPU 基线：`scripts/check_cpu_reference.sh`；framework 与 ops 测试分进程运行。
- 本机单卡 HCU 历史约定使用 `HIP_VISIBLE_DEVICES=4`；每次运行前仍需确认资源和设备可见性。
- 分别记录代码版本、模型/输入、设备、dtype、命令、退出码、数值结果与未验证范围。
- 性能区分冷启动/JIT、预热、设备执行和端到端，不能从单一窄输入推断普遍收益。

## 文档权威关系

- 架构和后端边界：[PROJECT_HANDOFF.md](PROJECT_HANDOFF.md)。
- 应用总览：[IMPLEMENTATION_STATUS_MATRIX.md](IMPLEMENTATION_STATUS_MATRIX.md)。
- 操作能力与契约：[BACKEND_CAPABILITY_MATRIX.md](BACKEND_CAPABILITY_MATRIX.md)、
  [FEATURE_COMPATIBILITY.yaml](FEATURE_COMPATIBILITY.yaml)。
- 任务和上游追踪：[PARALLEL_DEVELOPMENT_PLAN.md](PARALLEL_DEVELOPMENT_PLAN.md)、
  [UPSTREAM_LOCK.yaml](UPSTREAM_LOCK.yaml)、[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md)。
- 完整历史：[整理前状态快照](history/STATUS-snapshot-2026-11-06.md)及
  [更早状态历史](history/STATUS.md)；历史记录中的分支、授权和支持状态只表示当时。
