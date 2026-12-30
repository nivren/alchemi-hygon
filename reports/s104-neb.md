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

**更正：旧探针把两个不同的构型当成了同一构型。** 本节替代早前仅在海光上测得的
周期像差异结论。实际迁移能垒和 S10.4 双路径测试均使用独立输入。

### 错误输入与上游复现

旧版 [锂迁移探针](../probes/neb_lithium.py) 在 `origin` 中将首个 Li 从超胞分数坐标
(3/8, 3/8, 3/8) 移至 (−1/8, −1/8, −1/8)。2×2×2 超胞中平移了半个基矢和，
每个分量都差 1/2。按周期折回是 (7/8, 7/8, 7/8)，该位置已有索引 20 的 Li。
设超胞基矢为 a、b、c，计算 ‖r₀−r₂₀+a+b+c‖ 得 8.88×10⁻¹⁶ Å。
首颗 Li 的正确等价像之一为 (−5/8, −5/8, −5/8)。

在双端使用同一份诊断脚本，记录模型前三次求值的坐标、带整数周期偏移的有向邻居、能量和力。
海光用显式 torch_reference，远端使用干净上游默认 Warp，版本和设备见上节。
两端均使用 S10.3 相同 SHA256 的 FP64 MACE-MPA-0 medium、普通 e3nn、零 skin，
逐次重建 6 Å 邻居。L-BFGS 历史 6，最大步长 0.1 Å，最大力阈值 0.01 eV/Å。
两个输入分别独立弛豫两次。

| 备选路径末态 | 海光步数 | 上游步数 | 海光终能量 eV | 上游终能量 eV |
|---|---|---|---|---|
| 原空位 | 5、5 | 5、5 | −109.163635、−109.163635 | −109.163635、−109.163635 |
| 旧探针重叠构型 | 36、42 | 42、30 | −107.897762、−107.897854 | −107.897840、−107.897822 |

异常在优化器更新之前已经出现。两个后端均将重叠的 Li 对及其反向边送入模型，
首轮能量约 1.13×10¹⁷ eV，最大力约 1.27×10³² eV/Å。两端均能复现约 1.266 eV
的末态能差。这组能差不能用作周期等价性、端点收敛或迁移能垒的验收依据。
旧输入插值误差 6.045344 Å 也源于比较了不同末态。上述诊断重建了旧探针输入，
更早探索日志未保存全部初始坐标，无法逐坐标追溯。

### 修正后的等价性检查

`periodic_endpoint` 先求解位移在超胞基底下的系数，要求各分量距整数不超过 1e−12。
[CPU 回归](../packages/framework/test/compatibility/test_neb_lithium_reference.py)检查
整基矢平移、整对角平移、半对角拒绝和其余原子坐标。正式路径 replica 和备选路径
origin 各自比较同一末态的整数平移。插值直接使用未弛豫输入，单独对原始末态执行弛豫。

在双端的附加诊断中，replica 检查 0、−a，origin 检查 0、−a−b−c、−a、−b、−c。
每种表示独立重复两次。首轮按 (源原子、目标原子、三个周期偏移) 比对，双端各次
均与逐原子枚举 [−4,4]³ 的 2296 条非自身有向邻居一致。同一输入跨端首轮力分量
最大绝对差 8.53e−15 eV/Å 以内。备选路径不同合法周期表示间，各端首轮力分量差
均小于 6.4e−15 eV/Å。此处比较仅覆盖插值和端点弛豫，完整 NEB 证据见 [S10.3](s103-neb.md)。

修正后的 `--check-images` 完整复跑含 replica 六种表示及 origin 五种表示，
每种重复两次。两端各 22 次弛豫全部在第 5 步收敛，末态能量均为 −109.163635 eV。
按路径、平移和重复次序配对，末态能量最大绝对差 4.27e−14 eV 以内，
最大原子力标量差 1.45e−14 eV/Å 以内。内部三个图像对各自未平移输入的
坐标最大绝对差为 1.78e−15 Å。原始输出为 `artifacts/s104-corrected-{hy,nv}.log`。
端点和插值的结果支持这两组输入的周期等价性。正式路径完整 IDPP 和攀爬图像的
验证仍以原坐标为准。

## 回归

本次修正后锂迁移专项 CPU 3 项通过，1 项加速卡参数跳过，Ruff 与 git diff --check 通过。
以下是 S10.4 交付时的门禁记录。

海光单卡专项 102 项通过，包含 CPU 参数和原单路径回归。CPU 门禁 Ops 522 通过、
58 跳过，Framework 兼容性及 LJ 396 通过、95 跳过，生命周期 52 通过、18 跳过，
491 项被筛除。原始门禁和专项日志位于本地 artifacts/s104-gate.log、s104-hcu.log，
本次双端追踪分别见 s104-img-{hy,nv}.log 和 s104-valid-{hy,nv}.log。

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
timeout -k 3 210 python -u probes/neb_lithium.py --check-images > artifacts/s104-corrected-hy.log 2>&1
ssh -p 34322 gxn75 "cd ~/codes/alchemi-app || exit 1
CUDA_VISIBLE_DEVICES='${GPU_UUID:?}' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 3 270 .venv/bin/python -u - --upstream --check-images" < probes/neb_lithium.py > artifacts/s104-corrected-nv.log 2>&1
bash scripts/check_cpu_reference.sh
```

以下代码对照 S10.4 双路径日志。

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
