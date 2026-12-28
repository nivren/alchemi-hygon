# S7 DCU 安装和应用验收

S7.1 在临时目录从当前源码构建两个 +dcu wheel，保留正常构建和导入名。DCU Framework 精确依赖配套 Ops，二者约束 Torch >=2.10。只去掉强制安装 Warp、PhysicsNeMo 的要求，保留源码和显式 CUDA extras，不自动启用任何设备后端。验收要求新 Python 环境走完整依赖解析、检查安装元数据、从仓库外导入、执行 CPU 和可用单卡参考探针。该发行组合限海光 Torch 环境，不承诺 NVIDIA 路径。

S7.2 复现 S6 分配器失败，固定 FP64、HIP 邻居与 FIRE2，检查输入 ID、步数和结束状态，按周期几何及 S6 容差复核结果。不得全局更改调用者分配器或吞掉运行时错误。S7.3 不在本轮范围。

## 本机离线安装

目标为 x86_64 Linux、CPython 3.12、DTK 26.10。依赖已安装的 DTK、OpenMPI、uv、ninja 及海光 Torch、Triton wheel。先核对 [锁文件](../configs/hygon-dcu-213-lock.txt) 的两个 file URL。其他 76 个包须预先放入离线 wheel 目录，可重复指定 -f。锁包含本轮测试依赖。构建使用独立的 Python 3.12 环境，装有 build 1.3.0 和 hatchling 1.27.0。独立验收时不要覆盖开发用的 .venv。

以下使用 zsh，在仓库根目录运行。BUILD_PY 指向构建环境解释器，OUT 指向新建目录，WHEELS 指向本机第三方 wheel 目录。Bash 请改用 env.sh。

```bash
source /opt/dtk-26.10/env.zsh
export LD_LIBRARY_PATH=/opt/openmpi/5.0.11/lib:$LD_LIBRARY_PATH
export ROCM_HOME=/opt/dtk-26.10 PYTORCH_ROCM_ARCH=gfx936 MAX_JOBS=2
export OMP_NUM_THREADS=1 TORCHDYNAMO_DISABLE=1
unset PYTHONPATH
"$BUILD_PY" scripts/build_dcu_wheels.py "$OUT/dist"
uv venv --python 3.12 "$OUT/env"
P="$OUT/env/bin/python"
uv pip install --python "$P" --no-index -f "$WHEELS" \
  -r configs/hygon-dcu-213-lock.txt "$OUT"/dist/*.whl
uv pip check --python "$P"
HIP_VISIBLE_DEVICES='' "$P" -I scripts/check_dcu_install.py
HIP_VISIBLE_DEVICES='' "$P" -I probes/reference_smoke.py --device cpu
# 仅在已分配单张卡后执行
HIP_VISIBLE_DEVICES="${CARD:?}" timeout 150 "$P" -I probes/reference_smoke.py --device cuda
```

安装时同时提供两个本地产物。保持显式 torch_reference 存储和算子选择，独立的 NVIDIA 安装仍用 packages 下各自默认构建。不要混用两组 wheel。HIP 扩展首用仍依赖本机工具链，参考探针不负责预热这些扩展。

## S7.2 流约定

在 HIP Torch 上，进入 hip_caller_stream() 后新进入的 Dynamics 和 FusedStage 上下文使用其目标设备的当前流。FusedStage 子阶段随父阶段，退出或抛错均清理引用。策略按 Python 上下文嵌套恢复，已进入的上下文保持原流。CPU、NVIDIA 及未选择该策略的行为保持原样。不修改分配器、不跨设备复制、不变更 dtype、梯度或数值公式。调用方在流间传递数据时仍负责同步。该选择可能减少并行重叠，不适用于依赖独立流并发的任务。

### 调用方式

在下游已创建 cfg、已选择 HIP 设备的入口使用以下作用域。保留 runtime.expandable_segments=true。调用方需要在运行前确保实际使用 DCU 安装包。

```python
from nvalchemi.data import storage_backend
from nvalchemi.dynamics import hip_caller_stream
from apps.relaxation.pipeline import run_relaxation

with storage_backend("torch_reference"), hip_caller_stream():
    summary = run_relaxation(cfg, device=device)
```

### 配对复现

APP 指向与评审一致的 alchemi-app 根目录，M 指向 MACE-MPA-0 medium，L 指向 Li-MP CIF 目录。使用两个独立进程，确保父环境未预设分配器选项。对照端保留独立流并关闭可扩展段。验证端使用上面的作用域和应用默认分配器。两者输入按[同一份清单](../probes/upstream_s7_li64.txt)复制，输出目录必须为新路径。

```bash
export ALCHEMI_INPUT_WORKERS=1
# 缓存仅用于本次环境。先在无可见设备时编译，再开始计时受限的单卡探针。
for key in BATCH_CELL_KEY_COUNT BATCH_CELL_QUERY BATCH_QUERY_MATERIALIZE CELL_FILL CELL_SCAN
do
  export "NVALCHEMI_HIP_${key}_BUILD_DIR=$OUT/jit/$key"
done
HIP_VISIBLE_DEVICES='' timeout 440 "$P" -I - <<'PY'
from importlib import import_module
for name in ("batch_cell_key_count", "cell_scan", "cell_fill",
             "batch_cell_query", "batch_query_materialize"):
    import_module("nvalchemiops._hip_" + name)._load_jit_extension()
PY
export HIP_VISIBLE_DEVICES="${CARD:?}"
timeout 205 "$P" -I probes/upstream_s7_relaxation.py --app "$APP" \
  --checkpoint "$M" --data-root "$L" --output "$OUT/control" --control
timeout 205 "$P" -I probes/upstream_s7_relaxation.py --app "$APP" \
  --checkpoint "$M" --data-root "$L" --output "$OUT/paired" \
  --compare "$OUT/control/summary.json"
```

该策略只约束当前作用域内的 Dynamics。若其他库另建流，仍可能触发相同的分配器问题。需要独立流时，应在应用配置中显式选择 runtime.expandable_segments=false 并重新验证显存与业务负载。


配对检查要求使用同版探针重跑两组。记录模型与输入 SHA256、后端、设备、Torch/HIP 版本及去除路径和分配器差异的配置。固定清单预期每 10 步退出一批，共 8 批。每步检查 8 个结构的来源 ID 与活动数，检查 64 个 ID 恰好各入场一次，最后复核终态。记录 ID 需要额外读取设备张量，本轮耗时不作为性能结论。
