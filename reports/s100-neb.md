# S10.0 路径插值和分组能量统计

单卡显式 Torch 统计与上游 Warp 对 1,024 条给定路径的三个输出逐元素一致。
本次范围到图像能量统计为止。NEB 默认力、投影力驱动的轨迹及真实材料能垒均待验。
[算子约定](../docs/S10_NEB_CONTRACT.md) · [可重跑探针](../probes/neb_path_stats.py)

## 数据和方法

在分支的 S9.6 源码基础上工作。海光 BW1000 项目环境从工作树的 Framework 和 Ops 导入，
DTK 26.10，Torch 2.13，单张物理卡 4，使用 `torch_reference`。
上游 H100 由应用虚拟环境加载 Framework `cae2dc0` 和 Ops `88700b5`，
Torch 2.13 + CUDA 13，使用默认 Warp。运行前检查两个上游工作树干净，
探针校验两包导入路径。应用工作树有原改动。双端运行前只读检查显存、利用率与进程，
各自限制一张空闲卡。远端只通过标准输入运行同一探针。

- 解析势 V(x) = (x² − 1)²，在 [−1,1] 插值 5 个图像。CPU 和海光 FP64 的
  第 2 号图像达到内部峰值，相对端点差为 1。原位修改能量后，旧值访问报错，
  再次求值选到第 1 号图像。此项检验缓存刷新和索引约定。
- 双端共用长度 5、3、4、38 的四条路径，按相同顺序重复 256 次，共 12,800 个图像。
  包含高于内部峰的端点、负值、异长路径、跨 32 位置的并列峰。
  先按 Python 列表独立计算每段端点最小值、内部最大值和首次达到峰值的全局索引。
  FP32 和 FP64 各自三个输出与解析值最大绝对差均为 0，索引逐项一致。
- 只计 `path_energy_stats` 调用。预分配输出，先同步计时首次调用并验证结果，
  再预热 10 次，连续 5 组各 100 次，每组前后同步，报告每次调用的毫秒数。
  首次调用含按需初始化，模型、输入构造和输出核验在计时区外。FP64 接续 FP32，
  复用同一进程。参考实现含指针和有限值检查，可能同步。JIT 未单独拆分。

| 精度 | 海光首调用 ms | H100 首调用 ms | 海光预热后中位数 ms | H100 预热后中位数 ms | 海光 / H100 |
|---|---:|---:|---:|---:|---:|
| FP32 | 231.316 | 460.214 | 0.59322 | 0.08869 | 6.69 |
| FP64 | 0.889 | 0.211 | 0.56983 | 0.08765 | 6.50 |

这些数字仅适用于当前路径统计调用。端到端优化还涉及模型评估、弹簧、切线、力投影和优化器。

## 回归

- 无 Warp 项目环境运行 `bash scripts/check_cpu_reference.sh`，Ops 522 通过、58 跳过，
  Framework 兼容性和 LJ 373 通过、83 跳过，生命周期 52 通过、18 跳过。退出码 0。
- 单卡海光限时 125 秒，67 通过，退出码 0。包含设备上 FP32/64 归约、FP64 双阱、
  插值与路径校验、周期最小镜像和 IDPP 用例。IDPP 只覆盖上游目标构造与模型测试。
- 无 Warp 环境运行上游默认 `test_path_ops.py` 有四例 CPU 正向或全图编译需要 Warp。
  为复验原路径，仅在独立 CPU 测试进程加入本地缓存的 Warp 1.14 和 PhysicsNeMo 2.2.1
  （Gloo 子进程依赖）。原测七文件 261 通过、99 跳过、14 条警告，退出码 0。设备用例在
  CPU 模式下跳过。此验证仅覆盖 Warp 在 CPU 的原有行为。

## 复跑

海光仓库根目录激活项目环境，在确认物理 4 号卡空闲后运行：

```bash
source scripts/activate_hygon_env.sh project
export HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout -k 3 125 python -m pytest -q packages/framework/test/compatibility/test_neb_paths_reference.py packages/framework/test/dynamics/test_{paths,idpp}.py
timeout -k 3 150 python -u probes/neb_path_stats.py
```

远端先用 `ssh -p 34322 gxn75 "nvidia-smi"` 核实空闲卡、显存和进程，核对 `~/codes/nvalchemi-toolkit-clean-main`、
`~/codes/nvalchemi-toolkit-ops-clean-main` 的 HEAD 和工作树。将空闲卡 UUID 填入 GPU_UUID 后从本地根目录执行：

```bash
ssh -p 34322 gxn75 "cd ~/codes/alchemi-app && CUDA_VISIBLE_DEVICES=$GPU_UUID PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 timeout -k 3 270 .venv/bin/python -u - --upstream" < probes/neb_path_stats.py
```

CPU 原测在独立终端加载 Warp 与 PhysicsNeMo 后令 `HIP_VISIBLE_DEVICES=""`，
使用下列命令。海光项目默认环境可直接执行 `scripts/check_cpu_reference.sh`。

```bash
python -m pytest -q packages/framework/test/dynamics/test_{paths,path_ops,mep_hooks,neb_ops,neb_hooks,neb,idpp}.py
```
