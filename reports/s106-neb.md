# S10.6 · 整路径补位与状态对照

显式 `NEB(backend="torch_reference", ...)` 的 build_engine 原来在收到 sampler 时
直接抛出 `torch_reference requires eager static-batch NEB`。CPU 用分组采样器复现。
[策略入口](../packages/framework/nvalchemi/dynamics/mep/neb.py)现允许 eager 流式调用，
保留 compile 检查。分组封装、状态搬移、重新求力和写出均复用上游逻辑。
[契约](../docs/S10_NEB_CONTRACT.md) · [功能记录](../docs/FEATURE_COMPATIBILITY.yaml)

## 容量与状态

[双端探针](../probes/neb_multi.py)复用 [S10.5 的双阱、晶胞、约束和路径](s105-neb.md)。
A、B、C 各占 3×1、5×2、7×3 个原子，路径编号为 0、1、2，图像编号连续为 0–14。
采样器按组装入，最多两组，同一尺寸桶，按输入顺序，每步检查一次。每条路径的首尾和旁观原子固定。
FP64，弹簧常数 1，力阈值 1e−5，分阶段的普通阶段阈值 0.04。每轮上限 300 个全局步。
下表记录模型输入变化，首次求值从 0 计数。步数取全局引擎计数。

| 模式 | 原子容量 | 活动组及首次出现的模型输入序号 | 两端步数 |
|---|---:|---|---:|
| 普通 | 21 | AB (0) → B (2) → C (118) | 260 |
| 立即攀爬 | 31 | AB (0) → BC (2) → C (117) | 141 |
| 先普通后攀爬 | 31 | AB (0) → BC (3) → C (119) | 140 |

容量 21 时，A 退出后剩余 11 个原子空位，C 整条等待。B 退出后 C 占满整批。
容量 31 时，B 从第二组移到第一组，C 完整进入第二组。每种模式下 HostMemory 均收到
三组，全部图像恰好一次，末态有效力最大范数低于 1e−5。记录的模型输入在阶段钩子更新之前。

[回归测试](../packages/framework/test/compatibility/test_neb_stream_reference.py)另沿公共 run 入口对照逐条独跑。按组提取每次求力前的
坐标，核对图像数、总原子预算、图像次序及完整轨迹。末态对照能量、两种力、速度、段长、
模式、状态和约束。强制在第 6 步检查立即攀爬批次的补位，逐字段核对 B 的状态和 C 的全新
FIRE2 状态，检查选峰初始化标志与补位首步。单独用人为状态覆盖部分图像退出报错、
整批替换及尾批清空。总容量 20 在采样器初始化时拒绝 C。

## 上游数值与计时

启动前分别核对利用率、显存和占卡进程。海光物理卡 4，BW1000 64G，Torch 2.13 HIP 7.2，
实际导入本工作树 Framework 和 Ops。H100 80GB 物理卡 4，Torch 2.13.0+cu130。
远端两份 clean-main 工作树干净，Framework cae2dc05d6、Ops 88700b5d85。
应用 d935c4453c 有既存修改。探针在两端断言导入位置和可见卡数。
海光选显式 Torch 参考路径，H100 使用上游默认 Warp。
[专项回归](../packages/framework/test/compatibility/test_neb_stream_reference.py)连同既有 NEB、
路径与 IDPP 用例，在隐藏设备的 CPU 环境下 83 通过、38 跳过，海光单卡可见时
121 通过（含 CPU 参数），用时 124.65 秒。CPU 门禁三组分别通过 522、407、52 项，
跳过 58、103、18 项，最后一组另有 491 项未选中。原始记录在
`artifacts/s106-{cpu2,hcu,gate}.log`。

三组的每次模型输入 group_id、system_id、status、force_mode 及最终约束完全一致。
下表为双端最大绝对差，坐标轨迹含首次求力和补位帧。能垒按每条路径内部最高能量减首尾能量，
单位沿用解析势。攀爬后 A、B 正反均为 1，C 为 0.51349375 / 0.52390000。
普通模式 C 为 0.50463192 / 0.51503817。

| 模式 | 坐标轨迹 | 末态有效力 | 末态物理力 | 能量 | 正反能垒 |
|---|---:|---:|---:|---:|---:|
| 普通 | 5.00e−16 | 1.29e−15 | 1.11e−15 | 8.88e−16 | 0 |
| 立即攀爬 | 2.22e−16 | 3.33e−16 | 4.44e−16 | 0 | 0 |
| 先普通后攀爬 | 2.22e−16 | 3.33e−16 | 2.62e−17 | 0 | 0 |

固定工作量为立即攀爬 12 步、容量 31。A 已输出，B 和 C 仍活动。每轮重建数据、策略、
采样器与引擎，含一次退出和补位，计至同步返回，结果读取和检查在计时外。
先跑上述带轨迹记录的三组，再关闭记录预热一轮，重复五轮。首次普通模式带跟踪的
执行耗时海光 7755.73 ms、H100 1150.31 ms，其中包含首次调用开销。

| 设备 | 预热 ms | 五次耗时 ms | 中位 ms |
|---|---:|---|---:|
| 海光 | 154.06 | 153.91、153.39、153.64、153.34、152.18 | 153.39 |
| H100 | 59.85 | 59.04、59.49、59.07、59.63、59.39 | 59.39 |

海光 / H100 中位耗时比 2.58。范围限此小型单卡解析势和带主机调度的 eager 工作流。
真实模型批量路径与断点恢复分别由 S10.8 和 S10.7 验收。

## 复跑

按 [S10.5 的设备检查](s105-neb.md)选择空闲单卡，核对两库提交和工作树。使用同一脚本，
远端通过标准输入执行，单次限时包含启动和预热。专项回归前再次检查海光卡。

```bash
source scripts/activate_hygon_env.sh project
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIP_VISIBLE_DEVICES="${HCU_ID:?}" PYTHONDONTWRITEBYTECODE=1
mkdir -p artifacts
timeout -k 3 210 python -u probes/neb_multi.py --stream > artifacts/s106-hy.log 2>&1
ssh -o BatchMode=yes -o ConnectTimeout=8 -p 34322 gxn75 "cd ~/codes/alchemi-app || exit 1
CUDA_VISIBLE_DEVICES=${GPU_UUID:?} PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 3 275 .venv/bin/python -u - --upstream --stream" < probes/neb_multi.py > artifacts/s106-nv.log 2>&1
timeout -k 3 240 python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb*reference.py packages/framework/test/dynamics/test_{paths,idpp}.py > artifacts/s106-hcu.log 2>&1
export HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb*reference.py packages/framework/test/dynamics/test_{paths,idpp}.py
bash scripts/check_cpu_reference.sh
```

在项目环境中对照两端原始记录。

```python
import json
import numpy as np
from pathlib import Path

def read(device):
    result = {}
    for line in Path(f"artifacts/s106-{device}.log").read_text().splitlines():
        if line.startswith("state "):
            _, mode, _, row = line.split(" ", 3)
            result[mode] = json.loads(row)
    return result

hy, nv = read("hy"), read("nv")
assert hy.keys() == nv.keys() and len(nv)==3
for mode, state in hy.items():
    print(mode, state["steps"],state["barriers"])
    assert state.keys() == nv[mode].keys()
    for key, value in state.items():
        reference = nv[mode][key]
        if key in ("history","steps","force_mode","status","group_id","system_id","neb_fixed_node_mask"):
            assert value == reference, key
        else:
            if key == "frames":
                assert len(value) == len(reference)
                delta = max(np.max(np.abs(np.array(a)-b)) for a,b in zip(value,reference))
            else:
                delta = np.max(np.abs(np.array(value)-reference))
            print(key, delta)
            assert delta < 1e-10
    last = None
    for i, codes in enumerate(state["history"]):
        ids = tuple(dict.fromkeys(codes[0]))
        if ids != last:
            print(i,ids)
            last = ids
```
