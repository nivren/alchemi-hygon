# S10.5 · 混合尺寸路径的独立收敛与冻结

海光显式 `torch_reference` 与 H100 干净上游 Warp 对同一个 FP64 静态批次运行
三种 FIRE2。普通 NEB、立即攀爬和先普通后攀爬分别用 143、139、137 步。
逐次力评估的图像状态、普通与攀爬模式、坐标轨迹都已对照。验收限解析势与单卡。

## 路径边界

原适配层用整批统一的图像数和原子数做 reshape，新用例在 CPU 首次合批时复现
`torch_reference requires equal image and atom counts`。
[力适配层](../packages/framework/nvalchemi/dynamics/mep/neb_ops/reference.py)从 group_ptr 取图像边界，
再从 batch_ptr 取对应的原子边界。组号 i 从零开始，图像范围 [s,e) 的弹簧区间为
[s−i,e−i−1)。只在本组内作差，用组号选择准备好的最小像几何，按组调用单路径 Ops，
按原顺序写回有效力和段长。弹簧与切线继续使用已有投影算子。两级偏移量在 eager
切片前同步到主机，坐标、能量、力和优化器计算留在输入设备。该实现每条路径调用一次
参考投影，适配大批量的调度成本仍待量化。

分组 FIRE2 和收敛钩子沿用上游。组内原子数、元素顺序、周期边界和晶胞一致性
仍由 validate_paths 检查。显式参考实现接受混合尺寸的静态批次，采样补位和 compile 仍受限。

## 用例和检查

[双端共用探针](../probes/neb_multi.py)增加 `--mixed`。每幅图像的首个原子受
(x²−1)²+y²+z² 势作用，其他原子在 z 为 1 或 2 处受非零力并固定，势为坐标模方。
晶胞均为三轴周期正交盒，端点固定，弹簧常数 1，力阈值 1e−5，分阶段普通阈值 0.04。
每条路径单独组装时维持相同坐标、晶胞、原子顺序与固定原子集合。
A 初态恰在鞍点。B 有非零初始扰动，在 C 持续迭代时也会提前收敛，可观察移动后的冻结。

| 源路径 | 图像数 × 每图原子数 | 晶胞边长 | 起末 x | 内峰局部索引 | 攀爬后正向 / 反向能垒 |
|---|---:|---:|---|---:|---|
| A | 3 × 1 | 10 | −1、1 | 1 | 1 / 1 |
| B | 5 × 2 | 8 | −1、1 | 2 | 1 / 1 |
| C | 7 × 3 | 11 | −0.55、1.3 | 2 | 0.51349375 / 0.52390000 |

共 15 个图像、34 个原子、12 段。图像边界 [0,3,8,15]，原子边界 [0,3,13,34]。
能垒沿用解析势单位。普通模式 C 的离散正反能垒为 0.50463192 和 0.51503817。
峰值取内部图像，攀爬后对照解析鞍点 x=0。

- [段长与力](../packages/framework/test/compatibility/test_neb_forces_reference.py)分别改变第二组的图像数、每图原子数和两者。单位段长、非均匀弹簧给出第一组内部力 2 和第二组 4 或 4、8。保留不同晶胞的跨周期测试。
- [独立性测试](../packages/framework/test/compatibility/test_neb_multi_reference.py)先逐组运行，合批后与独立轨迹按源编号对应。另检查 C/B/A 逆序及只扰动 C 的内部图像。检查组内全部图像同步切换，固定原子和端点逐帧不动，终点段长补零，所有内部连接为正。收敛后逐帧核对冻结坐标，末态核对速度、物理力、有效力、能量、模式、段长、掩码和状态。
- 分阶段三组分别在单跑第 2、118、137 步收敛。第 27 次模型输入（从 0 计数）三条路径的状态同时为 `[2,1,0]`，即 A 已完成、B 已进入攀爬阶段、C 仍在普通阶段。选峰钩子在模型求值后执行，B、C 在第 28、31 次输入时首次显示攀爬模式。第 10 步截断时状态为 `[2,0,0]`。这里的上限针对整批，保持原有计数语义。

## 海光与上游

计时前检查卡号、利用率、显存与进程。海光物理卡 4，BW1000 64G，DTK 26.10，
Torch 2.13 HIP 7.2，实际导入工作树的 Framework 和 Ops。H100 80GB 物理卡 4，
Torch 2.13.0+cu130，gxn75 上游 Framework cae2dc0、Ops 88700b5 两库干净，
应用 d935c44 有既存改动。两卡启动前利用率、显存占用为 0，所选卡无占卡计算任务。海光进程表中有本项目的 CPU 门禁进程，卡号为空、显存占用为零。
导入路径由脚本断言，远端仅从标准输入读入脚本。FP64 单卡，解析求力，双端默认 FIRE2。

三种模式各取独立首步及最大 250 步的收敛运行，加分阶段 10 步截断，共七组。
逐项断言图像和原子偏移、计算步数、峰位、状态、力模式、固定掩码、每次模型调用前的
状态和模式完全一致。绝对容差 1e−9、相对容差 0。观测到的最大绝对差如下。

| 物理量 | 最大差 |
|---|---:|
| 全部求值轨迹坐标 | 5.00e−16 |
| 末态坐标 | 3.89e−16 |
| 有效力 | 1.29e−15 |
| 物理力 | 1.11e−15 |
| 能量 | 8.88e−16 |
| 速度 | 9.66e−16 |
| 段长 | 2.22e−16 |
| 双向能垒 | 0 |

### 单卡同步计时

| 流程 | 双端步数 | 海光 ms | H100 ms | 海光 / H100 |
|---|---:|---:|---:|---:|
| 普通 | 143 | 1477.63 | 448.50 | 3.29 |
| 立即攀爬 | 139 | 1504.01 | 456.77 | 3.29 |
| 普通后攀爬 | 137 | 1883.81 | 619.22 | 3.04 |
| 立即攀爬固定 10 步中位数 | 10 | 126.04 | 40.97 | 3.08 |

每次重新组装批次和引擎，计时前后同步。首次普通一步海光 6773.06 ms、H100 345.59 ms，
包含设备首次执行和可能的按需编译，未单列缓存或编译时间。每种模式先执行一步再运行至收敛，
前三行各一轮，包含模型求值前复制坐标、模式和状态。最后一行关闭轨迹记录，先跑一次再取五轮中位数。计时覆盖图像和引擎构造、每步力计算和优化器更新。
数值序列化位于计时区间外。微型解析势端到端时间只代表这一固定输入。真实 MACE、持续补位、
多卡、重启、其他优化器以及大批量吞吐待后续验收。

## 回归

同一组验证在单跑、原序、逆序和扰动输入下重复。CPU 专项 78 通过、
33 跳过。海光物理卡 4 限时单卡 111 通过（含 CPU 参数及原单路径、同形测试），
用时 106.00 s，退出码 0。CPU 门禁 Ops 522 通过、58 跳过，Framework 兼容性和 LJ
402 通过、98 跳过，生命周期 52 通过、18 跳过、491 项筛除。日志在本地
`artifacts/s105-{cpu,hcu,gate}.log`。

## 复跑

先用 `/opt/hyhal/bin/hy-smi -u --showmemuse --showpids` 查海光利用率、显存和 KFD 进程。
远端用 `nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv`
和 `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv` 核对空闲卡。
每次选一张空闲卡，分别设置 HCU_ID 和 GPU_UUID。远端限时含解释器启动。以下命令对照前先按 UUID 核查，专项回归前再次确认海光卡空闲。

```bash
source scripts/activate_hygon_env.sh project
export HIP_VISIBLE_DEVICES="${HCU_ID:?}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p artifacts
timeout -k 3 175 python -u probes/neb_multi.py --mixed > artifacts/s105-hy.log 2>&1
ssh -p 34322 gxn75 "cd ~/codes/alchemi-app || exit 1
CUDA_VISIBLE_DEVICES='${GPU_UUID:?}' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 3 275 .venv/bin/python -u - --upstream --mixed" < probes/neb_multi.py > artifacts/s105-nv.log 2>&1
timeout -k 3 230 python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb*reference.py packages/framework/test/dynamics/test_{paths,idpp}.py
export HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES=''
python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb*reference.py packages/framework/test/dynamics/test_{paths,idpp}.py
bash scripts/check_cpu_reference.sh
```

在项目环境下对照原始日志。

```python
import json
from pathlib import Path
import torch

def read(host):
    result = {}
    for line in Path(f"artifacts/s105-{host}.log").read_text().splitlines():
        if line.startswith("state "):
            _, mode, limit, data = line.split(" ", 3)
            result[mode, int(limit)] = json.loads(data)
    return result

h, n = read("hy"), read("nv")
assert h.keys() == n.keys() and len(h) == 7
errors = {}
for case, a in h.items():
    b = n[case]
    assert a.keys() == b.keys()
    for key in ("image_ptr", "atom_ptr", "peaks", "status", "history", "force_mode",
                "steps", "neb_fixed_node_mask"):
        assert a[key] == b[key], (case, key)
    for key in ("positions", "energy", "forces", "physical_forces", "velocities",
                "forward_link_length", "frames", "barriers"):
        x, y = (torch.tensor(row[key], dtype=torch.float64) for row in (a,b))
        torch.testing.assert_close(x, y, atol=1e-9, rtol=0)
        errors[key] = max(errors.get(key, 0), (x-y).abs().max().item())
    if case[1] != 1:
        print(case,a["steps"],a["peaks"],a["barriers"])
        for idx in (0,3,8):
            codes=[row[0][idx] for row in a['history']]
            print(idx,[(i,v) for i,v in enumerate(codes) if not i or v!=codes[i-1]])
print(errors)
```
