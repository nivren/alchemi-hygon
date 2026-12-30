# S10.1 · 单路径 NEB 与攀爬图像

海光显式 Torch 和 NVIDIA 上游 Warp 均在 116 步收敛到同一个双阱势鞍点附近，
相对端点能垒为 1.0000000000117368，解析值为 1。此处为无量纲解析势。
[同输入探针](../probes/neb_single.py) · [算子契约](../docs/S10_NEB_CONTRACT.md)

## 计算和状态

每个图像一个原子，势为 (x²−1)²+y²+z²。固定端点 (−1,0,0)、(1,0,0)，
三个内部图像取 (−0.5,0,0)、(0.08,0.12,0)、(0.5,0,0)。
以偏离鞍点的中心图像起步，FP64，弹簧常数 1，改进切线、立即攀爬、FIRE2，
最大有效力阈值 1e−5。每个检查点从初态独立运行。

| 步数上限 | 实际步数（双方） | 最大坐标分量差 | 最大有效力分量差 | 海光最大有效力范数 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 1.11e−16 | 0.41189444 |
| 10 | 10 | 3.47e−18 | 2.84e−16 | 0.28911388 |
| 120 | 116 | 4.88e−18 | 3.33e−16 | 9.3909e−6 |

对各次输出的 `state` 按图像顺序逐元素比较。能量、段长、力模式和状态在三个检查点
的最大差均为 0。两个端点坐标保持初值。力模式为 [0,1,2,1,0]，索引 2 攀爬，
最后全部从状态 0 变为 1。海光最终中心坐标约 (−1.311e−6,−3.895e−6,0)。

## 单卡端到端计时

海光项目环境 DTK 26.10、Torch 2.13 HIP、BW1000 64G，物理卡 4，
工作树 Framework 与 Ops。远端 H100 80GB 物理卡 0，Torch 2.13 + CUDA 13，
应用虚拟环境，Framework `cae2dc0` 和 Ops `88700b5`，两上游工作树干净，
应用仓库保留原有修改。运行前只读检查两端进程、显存及利用率，所选卡空闲。
探针核对包实际加载位置，两端各只暴露一张卡。海光显式 `torch_reference`，
上游为默认 Warp 力与默认优化器。两端均采用相同 Torch 解析模型。

| 工作量 | 海光 ms | H100 ms | 海光 / H100 |
|---|---:|---:|---:|
| 进程内首次建路径和 1 步 | 1654.55 | 323.72 | 5.11 |
| 独立运行到收敛，116 步 | 814.72 | 359.53 | 2.27 |
| 预热后固定 10 步中位数 | 78.49 | 35.10 | 2.24 |

同步计时从创建输入开始，含模型、策略、引擎构建和运行，截止设备同步。
导入、状态导出和断言在计时区外。首调用可能命中已有磁盘缓存，JIT 未单独拆分。
先跑 1 步和收敛用例，随后预热 10 步，再从相同初态各跑 5 次，每次实际 10 步。
海光 78.66、78.49、78.60、78.35、78.39 ms，H100 37.71、35.56、34.96、35.10、34.83 ms。
共享节点存在其他 CPU 工作负载。数据只适用于该小路径，检查输入时可发生设备同步。

## 回归与复跑

- CPU 项目环境 `bash scripts/check_cpu_reference.sh` 依次通过 522、389、52 项，
  跳过 58、90、18 项。保留脚本原有筛选。退出码 0。
- 海光单卡 90 项通过，退出码 0。新测试覆盖每图像多原子投影、
  FP32/64、不同弹簧、普通与攀爬力，以及三种 FP64 单路径优化。
  CPU 另测退化切线、相消、周期跨界的最小镜像、非法输入和配置序列化。
  普通阶段收敛后再攀爬的用例以 240 步为上限，检查最终状态 2 和相同力阈值。
- 沿用 [S10.0](s100-neb.md) 的独立 CPU 进程加载 Warp 与 PhysicsNeMo 运行
  原上游七文件，261 通过、99 跳过，退出码 0。

确认资源可用后，在仓库根目录用项目环境复跑。远端 GPU_UUID 取当次空闲卡。
远端探针通过标准输入执行，限时包含启动、预热和计时。

```bash
source scripts/activate_hygon_env.sh project
export HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
timeout -k 3 125 python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb_paths_reference.py packages/framework/test/compatibility/test_neb_forces_reference.py packages/framework/test/dynamics/test_paths.py packages/framework/test/dynamics/test_idpp.py
timeout -k 3 150 python -u probes/neb_single.py
ssh -p 34322 gxn75 "cd ~/codes/alchemi-app || exit 1
CUDA_VISIBLE_DEVICES='${GPU_UUID:?select_idle_GPU}' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 timeout -k 3 270 .venv/bin/python -u - --upstream" < probes/neb_single.py
```

真实锂离子迁移、模型力、IDPP 联用、完整周期跨界优化、多路径和多卡留待后续验证。
