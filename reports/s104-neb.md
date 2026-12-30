# S10.4 · 同形批量 NEB 与攀爬图像

两条独立路径共十个图像。修正前 CPU 单路径可运行，合批触发单路径限制。
[适配层](../packages/framework/nvalchemi/dynamics/mep/neb_ops/reference.py)按组和图像重排坐标，
只在组内相邻图像间作差。每个原子位移按所属组取最小像，组内弹簧、模式、能量和力
传给现有单路径 Ops。沿用上游批量模型调用、能量分组、选峰、约束和 FIRE2 状态机。
显式 torch_reference 仅放开静态同形批次，逐路径调用 Ops 会增加调度和输入检查成本。

## 输入和验收

[探针](../probes/neb_multi.py)使用 FP64，两个晶胞边长 8 和 9，三轴周期。
每幅图像一个运动原子和一个固定原子，势能为 (x²−1)²+y²+z² 加固定原子坐标模方。
固定原子受力沿 z 为 −2，用于检查约束，端点固定。A 的 x 为
[−1, −0.5, 0.08, 0.5, 1]，B 为 [−0.55, −0.06, 0.39, 0.84, 1.3]。
两组索引 2 的 y 均为 0.12。弹簧系数 1，最大力阈值 1e−5，分阶段的普通阈值 0.04。

[隔离测试](../packages/framework/test/compatibility/test_neb_multi_reference.py)按源路径编号
重排 A+B 和 B+A，另将 B 的内部图像 1 沿 y 移动 0.08 检验 A。对照单跑的每次模型输入
以及末态能量、有效力、坐标、段长、模式和状态，绝对容差 1e−10。检查端点、固定原子和速度，
各组四条有效段，末图段长字段为零。另用两组跨界三图像、不同晶胞和非均匀弹簧解析检验
段长 [1,2,2,2] 与投影力。异长、不同原子数、compile 和采样补位均有拒绝测试。

## 双端结果

海光 BW1000 64G 物理卡 4，DTK 26.10、Torch 2.13.0 HIP 7.2，实际导入工作树两包。
gxn75 物理卡 4，H100 80GB，Torch 2.13.0+cu130，实际导入干净上游 Framework
cae2dc0 和 Ops 88700b5。应用 d935c44 有既存改动。运行前两卡利用率和显存占用均为零，
无占卡计算进程。各自单卡运行，远端全程限时五分钟。海光显式 Torch 对照上游默认 Warp。

| 流程 | 双端步数 | A、B 正向能垒 | A、B 反向能垒 | 海光 ms | H100 ms | 海光 / H100 |
|---|---:|---|---|---:|---:|---:|
| 普通 | 137 | 1.000000、0.498236 | 1.000000、0.508642 | 1226.41 | 436.04 | 2.81 |
| 立即攀爬 | 131 | 1.000000、0.513494 | 1.000000、0.523900 | 1206.18 | 417.36 | 2.89 |
| 先普通后攀爬 | 159 | 1.000000、0.513494 | 1.000000、0.523900 | 1961.60 | 708.47 | 2.77 |
| 立即攀爬固定十步，中位数 | 10 | — | — | 107.62 | 38.73 | 2.78 |

能垒按解析势单位，内部峰值组内零基索引分别为 2 和 1。两种攀爬均达到解析鞍点
能垒，普通模式取离散路径峰值。首步及收敛两次独立运行共六组输出，逐项检查形状，
峰值、步数、图像模式及退出状态一致。所有模型输入坐标、末态有效力、能量和段长最大绝对差
依次为 2.22e−16、5.10e−16、2.22e−16、2.22e−16，正反向能垒差为零。

计时前后设备同步，包含新建批次、引擎和优化。前三行每种模式先跑一步，再跑一次到收敛，
包含模型求值前克隆坐标的开销。普通模式首次一步海光 6179.84 ms、H100 310.18 ms，
含延迟初始化，JIT 和缓存成本未分拆。固定十步关闭轨迹记录，先预热一轮，再取五轮中位数。
共享主机上的微型解析算例只用于工作量相同的对照。异形路径、动态补位、批量 MACE、
多卡和专项优化留待后续验收。

## S10.3 周期等价端点复核

用[锂迁移探针](../probes/neb_lithium.py)的 `--check-images` 在海光单卡检查
S10.3 的 Li₂O 晶胞和相同 SHA256 的 FP64 MACE-MPA-0 medium 权重。先在原始输入上
单独插值，保留末图坐标表示，只比较三个内部图像。每次从原始末态克隆出完整体系，
再各做两次独立 L-BFGS，最大力阈值 0.01 eV/Å。该诊断只运行到端点优化。

- 正式路径 replica 的末端迁移 Li 分别平移 0、−a、a、−b、−c 和 −a−b−c，
  a、b、c 为超胞基矢。内部图像坐标最大差 1.78e−15 Å，12 次端点弛豫均为 5 步，
  能量约 −109.163635 eV，最大原子位移约 0.1972 Å。
- 重建初始原胞中第二个 Li 的跳迁，首原子超胞分数坐标为 (1/8,1/8,1/8)。
  末端 (3/8,3/8,3/8) 两次均 5 步，约 −109.163635 eV。改写为等价的
  (−1/8,−1/8,−1/8) 后分别 42、43 步，能量 −107.897828 和 −107.897763 eV，
  最大原子位移约 1.92 Å。相差约 **1.266 eV**，重现历史异常的量级。
- 后一跳的未弛豫端点差在最小像选择边界。CPU FP64 两种表示给出相反 z 方向，
  各自等效位移长度 4.030230 Å，海光内部坐标最大差 6.045344 Å。
  这条路径与正式算例的 2.32685 Å 近邻跳迁不同。只做端点弛豫即可复现能量差，
  模型、邻居构造及优化器各自的影响尚待定位。诊断限海光，保留 S10.3 的周期像限制。

在诊断脚本中交换首原子和索引 12 的 Li 后，从完整初态复制末态，再只移动首个 Li。
早期诊断草稿交换了已移动的末态原子，产生重复占位。本节采用修正后的记录。

## 回归

海光单卡专项 102 项通过，包含 CPU 参数和原单路径回归。CPU 门禁 Ops 522 通过、
58 跳过，Framework 兼容性及 LJ 396 通过、95 跳过，生命周期 52 通过、18 跳过，
491 项被筛除。原始门禁和专项日志位于本地 artifacts/s104-gate.log、s104-hcu.log，
周期诊断见 s104-equiv.log。

## 复跑

先在本机执行 `/opt/hyhal/bin/hy-smi -u --showmemuse --showpids`，
远端用 `nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv` 和
`nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv`。
每轮选空闲单卡，设置 HCU_ID 或 GPU_UUID。两端使用同一份脚本。

```bash
source scripts/activate_hygon_env.sh project
export HIP_VISIBLE_DEVICES="${HCU_ID:?}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p artifacts
timeout -k 3 180 python -u probes/neb_multi.py > artifacts/s104-hy.log 2>&1
ssh -p 34322 gxn75 "cd ~/codes/alchemi-app || exit 1
CUDA_VISIBLE_DEVICES='${GPU_UUID:?}' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 3 275 .venv/bin/python -u - --upstream" < probes/neb_multi.py > artifacts/s104-nv.log 2>&1
timeout -k 3 155 python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb*reference.py packages/framework/test/dynamics/test_{paths,idpp}.py
timeout -k 3 200 python -u probes/neb_lithium.py --check-images
bash scripts/check_cpu_reference.sh
```

对照本地忽略目录内的两份原始日志。

```python
import json
import torch

def read(host):
    with open(f"artifacts/s104-{host}.log") as log:
        return {tuple(line.split(" ", 3)[1:3]): json.loads(line.split(" ", 3)[3])
                for line in log if line.startswith("state ")}

local, upstream = read("hy"), read("nv")
assert len(local) == 6 and local.keys() == upstream.keys()
for case, a in local.items():
    b = upstream[case]
    for key in ("steps", "peaks", "force_mode", "status"):
        assert a[key] == b[key]
    for key in ("positions", "forces", "energy", "forward_link_length", "frames", "barriers"):
        x, y = (torch.tensor(row[key], dtype=torch.float64) for row in (a, b))
        torch.testing.assert_close(x, y, atol=1e-9, rtol=0)
        print(case, key, (x-y).abs().max().item())
```
