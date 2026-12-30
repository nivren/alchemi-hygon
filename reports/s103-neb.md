# S10.3 · Li₂O 空位迁移的 MACE 攀爬图像 NEB

海光 Torch 参考后端和 H100 上游 Warp 在同一条路径上均得到 **0.297764 eV**
的正反向迁移能垒。两端各跑三轮，每轮调用 MACE 50 次。数值对应固定晶胞、
指定空位浓度、五图像和 MPA-0 势。鞍点的振动模、超胞和图像数收敛、DFT 对照待验。

## 输入与步骤

[探针](../probes/neb_lithium.py)内置本地 `mp-1960_Li2O.cif` 的六个晶格参数和三个
分数坐标。用 ASE 生成 2×2×2 超胞，去掉第一个 Li，剩下 Li₁₅O₈。选择 (1,0,0)
副本的第二个 Li 作为迁移原子，两端都将其放到数组首位，末态只移动该 Li 至空位。
初始跳距约 2.327 Å，三轴周期，固定晶胞，其余原子参与弛豫。

1. 两端分别运行 L-BFGS，历史长度 6、最大步长 0.1 Å、最多 100 步。
   两端各 5 步，最大力约 0.0011173 eV/Å，阈值 0.01 eV/Å。
2. 周期插值得到五个图像。IDPP 配 FIRE2，47 步后最大有效力 0.0046635，
   阈值 0.005。复制坐标到干净的路径，重新建立优化器状态。
3. MACE 邻居表每次计算前重建，skin 为 0。两轮路径优化分别限制 250 步，
   弹簧常数 1。普通 NEB 达到 0.05 eV/Å 后固定选峰并攀爬，最终阈值
   0.02 eV/Å。合计 37 步，最大有效力 0.0191463 eV/Å。检查两阶段收敛状态
   分别全为 1、2，端点坐标保持初值，端点能量与独立弛豫相符。

MACE 用能量对坐标求导。首次接入时，AFTER_COMPUTE 内坐标仍带梯度，
参考适配层据此生成了带梯度的段位移，触发 Ops 的前向限制。[修复](../packages/framework/nvalchemi/dynamics/mep/neb_ops/reference.py)
将最小镜像位移和力投影限制在 `torch.no_grad()`。解析双阱用 autograd 求力，
修复前 CPU 复现报错，修复后 CPU 和海光均通过两阶段攀爬及退出梯度状态检查。
[回归测试](../packages/framework/test/compatibility/test_neb_lithium_reference.py)

## 末态与双端差异

| 图像索引 | Li 沿端点连线的相对进度 | 海光总能量 eV | 相对初态 eV |
|---:|---:|---:|---:|
| 0 | 0 | −109.163635002 | 0 |
| 1 | 0.246019 | −109.018294000 | 0.145341002 |
| 2 | 0.500000 | −108.865871243 | 0.297763759 |
| 3 | 0.753981 | −109.018294000 | 0.145341002 |
| 4 | 1 | −109.163635002 | 0 |

首轮海光正向 0.297763758533847 eV，反向 0.297763758533876 eV。
上游分别为 0.297763758533876、0.297763758533904 eV。操作模式均为
`[0,1,2,1,0]`，峰值索引 2。四个全图像段长约为 0.530102、0.523227、
0.523227、0.530102 Å。按首次运行输出 `state` 检查相同形状和索引后逐分量取最大绝对差。

| 末态量 | 海光与上游最大差 |
|---|---:|
| 五图像能量 | 4.26e−14 eV |
| 正反向能垒 | 2.84e−14 eV |
| 全路径坐标 | 3.33e−15 Å |
| 有效力 | 2.17e−14 eV/Å |
| 段长 | 1.33e−15 Å |

早期探索记录了另一组坐标的弛豫差异。[双端复核](s104-neb.md#s103-周期等价端点复核)
查出复现探针使用了半个超胞的位移，导致两颗 Li 周期重合。换用整数超胞平移后，
海光和上游的等价端点弛豫一致。本节的完整能垒结果覆盖固定输入的近邻跳迁。

## 单卡计时

海光空闲物理卡 4，BW1000 64G，DTK 26.10、Torch 2.13 HIP，实际导入工作树
Framework 和 Ops，显式 `torch_reference`。gxn75 空闲物理卡 0，H100 80GB，
Torch 2.13.0+cu130，应用 d935c44 有原有改动。实际导入 clean-main 的 Framework
cae2dc0 和 Ops 88700b5，两库工作树干净。两端均为普通 e3nn、FP64、单卡 eager，
核对本地 MACE-MPA-0 medium 权重 SHA256
`75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638`。

| 完整单路径流程 | 海光 s | H100 s | 海光 / H100 |
|---|---:|---:|---:|
| 首轮 | 30.682 | 5.596 | 5.48 |
| 预热后第 1 轮 | 3.420 | 1.437 | |
| 预热后第 2 轮 | 3.417 | 1.504 | |
| 两次预热后耗时中位数 | 3.419 | 1.471 | 2.32 |

计时前后都做设备同步。从构造输入开始，覆盖端点弛豫、插值、IDPP、MACE NEB 和结果检查，
每轮新建路径和优化器。进程导入、权重校验和打印在计时区间外。模型加载与搬运另计，
海光 1.834 s，H100 2.351 s。首轮含首次执行及按需编译，可能命中磁盘缓存。
未单独计量 JIT 或调优，未启用 FastEq 和 cuEq。共享主机上该小算例的计时只适用于上述配置。

## 复跑和回归

探针要求两端预置同一份 `~/.cache/mace/mace-mpa-0-medium.model`。先查海光利用率、
进程及远端显存、利用率和计算进程，将对应空闲卡号及 UUID 赋给下列变量。
远端从应用环境读入标准输入脚本，整个测试进程限时 278 秒，另留 3 秒强制退出余量。
本轮确认远端 H100 利用率 0%、显存 0 MiB 且无计算进程。海光利用率和显存占比均为 0，
无 KFD 进程。两端均按探针中的目录和权重校验通过后执行。

```bash
source scripts/activate_hygon_env.sh project
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES="${HCU_ID:?select_idle_card}"
mkdir -p artifacts
timeout -k 3 207 python -u probes/neb_lithium.py > artifacts/s103-hy.log 2>&1
ssh -p 34322 gxn75 "cd ~/codes/alchemi-app || exit 1
CUDA_VISIBLE_DEVICES='${GPU_UUID:?select_idle_GPU}' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 3 278 .venv/bin/python -u - --upstream" < probes/neb_lithium.py > artifacts/s103-nv.log 2>&1
timeout -k 3 128 python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb*reference.py packages/framework/test/dynamics/test_{paths,idpp}.py
bash scripts/check_cpu_reference.sh
```

本地忽略目录的两份运行日志包含每轮的 `run` 行和首轮完整末态 `state` JSON。
海光专项含 CPU 参数 96 通过。CPU 门禁三组分别为 Ops 522 通过、58 跳过，
Framework 兼容性和 LJ 393 通过、92 跳过，生命周期 52 通过、18 跳过。

从项目根目录用以下代码复核首次运行的状态、工作量及最大分量差。

```python
import json
from pathlib import Path
import torch

def state(host):
    lines = Path(f"artifacts/s103-{host}.log").read_text().splitlines()
    return json.loads(next(line[6:] for line in lines if line.startswith("state ")))

local, upstream = state("hy"), state("nv")
for key in ("calls", "peak", "modes"):
    assert local[key] == upstream[key]
for stage in ("idpp", "neb"):
    for key in ("steps", "status"):
        assert local[stage][key] == upstream[stage][key]
for key in ("energy", "positions", "forces", "links", "forward", "reverse"):
    x, y = [torch.tensor(r[key], dtype=torch.float64) for r in (local, upstream)]
    torch.testing.assert_close(x, y, atol=1e-9, rtol=0)
    print(key, (x - y).abs().max().item())
```
