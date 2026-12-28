# S7 DCU 安装和应用验收

S7.1 在临时目录从当前源码构建两个 +dcu wheel，保留正常构建和导入名。DCU Framework 精确依赖配套 Ops，二者约束 Torch >=2.10。只去掉强制安装 Warp、PhysicsNeMo 的要求，保留源码和显式 CUDA extras，不自动启用任何设备后端。验收要求新 Python 环境走完整依赖解析、检查安装元数据、从仓库外导入、执行 CPU 和可用单卡参考探针。该发行组合限海光 Torch 环境，不承诺 NVIDIA 路径。

S7.2 复现 S6 分配器失败，固定 FP64、HIP 邻居与 FIRE2，检查输入 ID、步数和结束状态，按周期几何及 S6 容差复核结果。不得全局更改调用者分配器或吞掉运行时错误。S7.3 不在本轮范围。

## 本机离线安装

目标为 x86_64 Linux、CPython 3.12、DTK 26.10。依赖已安装的 DTK、OpenMPI、uv、ninja 及海光 Torch、Triton wheel。先核对 [锁文件](../configs/hygon-dcu-213-lock.txt) 的两个 file URL。其他 76 个包须预先放入离线 wheel 目录，可重复指定 -f。锁包含本轮测试依赖。构建使用独立的 Python 3.12 环境，装有 build 1.3.0 和 hatchling 1.27.0。不要复用稳定分支的 .venv。

以下使用 zsh，在候选根目录运行。BUILD_PY 指向构建环境解释器，OUT 指向新建目录，WHEELS 指向本机第三方 wheel 目录。Bash 请改用 env.sh。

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
