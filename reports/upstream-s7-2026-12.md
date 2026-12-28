# S7 DCU 验证与集成

## S7.1 独立安装

2026-12-28，在 2f3d882 上按[安装步骤](../docs/S7_DCU.md)新增构建入口。正常构建与 DCU 构建的 Ops 241、Framework 334 个包文件逐个比对，目录一致，包内仅版本字符串不同，LICENSE 均保留。构建脚本遇到版本或依赖行变化会停止，需要再次审查上游。

在本机新建 CPython 3.12.13 环境。离线解析使用已有 wheelhouse、third-party-wheels 和补齐的 click、matscipy、numpy、plotext 本地 wheel。全依赖安装和 uv pip check 退出 0，共 80 个包。两个 +dcu 包都从新环境导入，未安装 Warp 和 PhysicsNeMo。CPU 与 BW1000 单卡各六个参考探针退出 0，HIP Torch 2.13、DTK 26.10。日志在主工作树 artifacts/upstream-sync-2026-12/s7。未验证新宿主机、默认 NVIDIA 执行、JAX、完整训练及多卡。

## S7.2 分配器隔离

应用使用 S6 相同的 alchemi-app 隔离副本，不写回相邻仓库。32 个晶体、batch 8、FP64 e3nn、HIP 邻居的默认配置再次失败。求逆前显式同步成功，设备剩余 67,838,672,896 字节，Torch 已分配 79,395,840 字节。提前在默认流执行矩阵求逆仍然失败。设置 TORCH_SHOW_CPP_STACKTRACES=1 与 TORCH_DISABLE_ADDR2LINE=1 后，错误栈从 getrfBatched 经 getCurrentCUDABlasHandle 到 HIPCachingAllocator.cpp:414 的 ExpandableSegment。

在独立进程设置与应用相同的 expandable_segments:True，按顺序保持以下四次分配的引用。前三次成功，第四次报告 hipErrorOutOfMemory，此时 mem_get_info 显示剩余 68,121,788,416 字节。单独在一条流上对 1、8、32 个单位晶胞执行 inv、det、inv_ex 均通过。证据指向可扩展段的跨流分配，未确认驱动内部的地址空间限制。以下为失败复现，仅用于相同环境的诊断。

```python
import torch

torch.cuda.memory._set_allocator_settings("expandable_segments:True")
live = []
for stream in (torch.cuda.default_stream(), torch.cuda.Stream()):
    with torch.cuda.stream(stream):
        for size in (128, 2**22):
            print(torch.cuda.mem_get_info())
            live.append(torch.empty(size, dtype=torch.uint8, device="cuda"))
            torch.cuda.synchronize()
```

新增 hip_caller_stream()，显式复用进入 Dynamics 上下文时目标设备的当前流。已绑定的流优先，作用域外仍创建独立流；分配器策略由应用决定。没有更换求逆公式或回退设备。最终 wheel 用另一新环境重新解析 80 包并通过 uv pip check 与 `python -I scripts/check_dcu_install.py`，CPU 与 HCU4（BW1000 64G）各六个参考探针均退出 0。CPU 兼容性定向测试 41 项通过（含 hip_caller_stream 嵌套、异常清理、预绑定流、CPU/非 HIP 无操作及 FusedStage 传播 4 项），同步脚本测试 27 项通过，下游 tests/test_pipeline.py 9 项通过，两包许可证文件头检查通过。首次对照运行在冷编译时达到 200 秒超时，退出 124，不计入结果。改用每环境独立缓存，在无可见设备的进程预编译五个 HIP 扩展。

### 64 晶体配对复现

使用同一 `alchemi-app` 隔离副本（`apps/relaxation` 下 `.py` 文件排序清单 SHA256 与 S6 一致，为 `5a9a5b6f96905915951f5ce1cc857ba6f09e6f5aa6ed8bbc552055ca04d4b985`），在单卡 BW1000 64G（`gfx936:sramecc+:xnack-`、DTK 26.10、Torch 2.13.0 / HIP 7.2.26365）上从新安装的 `+dcu` 环境执行 `probes/upstream_s7_relaxation.py`。输入为 [固定清单](../probes/upstream_s7_li64.txt) 的 64 个含 Li 周期晶体（单结构 4–28 原子，总计 573 原子），两端输入文件逐一核对 SHA256 一致。模型为本地 MACE-MPA-0 medium FP64 e3nn（`sha256=75428afe...`），显式 HIP 邻居（`hip.neighbor.cell_list-v1`、`skin=0.0`），`batch_size=8`，单阶段变胞 FIRE2（`dt=0.02`、`fmax=0.01`、`stress_gpa=0.1`、`max_steps=10`）。

| 模式 | 分配器与流配置 | 退出码 / 完成数 | 总耗时 s | 弛豫耗时 s | 峰值 allocated MiB | 峰值 reserved MiB |
|---|---|---|---:|---:|---:|---:|
| 对照（control） | `expandable_segments=false`，独立流 | 0 / 64 (573 原子) | 36.51 | 25.93 | 2271.32 | 3432.00 |
| 验证（paired） | `expandable_segments=true` + `hip_caller_stream()` | 0 / 64 (573 原子) | 34.50 | 25.96 | 2266.11 | 2504.00 |

- 两端均无失败（`failure=None`），80 步 `status_history` 完全一致；全部 64 条记录的 `source_index`、`natoms`、`steps`（均为 10）、`status`（均为 `max_steps`）和 `exit_reason`（均为 2）逐条一致。
- 数值对照全部通过 S6 容差（`rtol=2e-8`、`atol=2e-9`、MIC `<= 2e-9 Å`）：最大绝对差为能量 `2.84e-14 eV`、体积 `0`、最大力 `2.81e-14 eV/Å`、最大绝对应力 `1.83e-15 eV/Å³`。64 个终态 CIF 中有 58 个字节哈希不同，ASE 回读后元素顺序、PBC 与晶胞一致，`find_mic` 最大位移差为 `2.31e-15 Å`。
- 原始输出保存在主工作树 `artifacts/upstream-sync-2026-12/s7/{control,paired}`。

### 合并演练、范围与边界

- 按约定跳过 S7.3（上游已弃用 `FIREVariableCell` / FIRE 旧路径，不再单独优化 FIRE GC 长尾），保留现有 FIRE 与 `FIRE2` 回归门。
- 在临时 detached 工作树从 `9ee1a1a` 对候选分支执行 `git merge --no-ff --signoff`，合并后树哈希与候选树完全一致；随后执行 `git revert -s -m 1 HEAD`，回退后树哈希恢复为原稳定基线 `5fccc8a38bfcfd10465f28ab96340dce9417f606`，临时工作树已清理，未移动 `develop` 引用。
- 本次 64 晶体配对均以 10 步上限退出，仅验证短轨迹补位、显式 `hip_caller_stream()` 下的默认分配器可用性与数值一致，不代表完整物理收敛、BFGS/多阶段重启、FastEq、长作业、多卡或第三方库自建流场景。
- `hip_caller_stream()` 为显式上下文策略，不改变未选择该策略或 CPU/NVIDIA 路径，不放行 `auto`。演练后已在本地以 `75a0aa1` 合入 `develop`，第一父提交 `9ee1a1a` 为旧版回退点。

## 合入后复核

以本地合并点 `75a0aa1` 为起点。旧环境归档内的激活脚本和命令仍引用主目录 .venv，已改用独立的 `artifacts/legacy-9ee1a1a` 工作树。按旧锁重新离线安装 77 个包并通过 uv pip check。原备份未改动。

- Bash、Zsh 各执行 `scripts/check_hygon_switch.sh`，退出 0。两次往返均核对 Python、Torch、源码目录、hipcc、ROCM_HOME 和头文件及链接库路径。冻结结果排除本地项目包，去除注释并排序后与项目及旧版锁文件逐行相同。
- 从 legacy 环境启动 `HIP_VISIBLE_DEVICES=4 bash scripts/check_hcu_reference_smoke.sh`，入口切回项目环境，BW1000 六个参考探针全部通过。
- 11 项 CPU 反例通过，覆盖模型或配置不匹配、活动数异常、重复入场、漏步和错序等情况。
- 按[配对步骤](../docs/S7_DCU.md)在 BW1000 单卡复跑，日志与输入摘要在主工作树 `artifacts/upstream-sync-2026-12/s7/close-{control,paired}` 及同名日志。两组退出 0，64 个晶体共 573 个原子。模型 SHA256、输入哈希、后端和约定配置一致。逐步比较 80 个来源 ID 列表及活动数，8 批结构均在第 10 步退出，7 次补位无遗漏或重复。新增的 ID 读取会同步至主机，本轮只验证正确性。
- 本次最大绝对差为能量 4.27e-14 eV 以内、最大力 1.10e-14 eV/Å 以内、最大绝对应力 6.62e-16 eV/Å³ 以内、MIC 位移 2.67e-15 Å 以内，体积差为零。与前次独立测量分开记录，不代表收敛或多卡验收。
