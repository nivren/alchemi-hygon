# S10.2 · 跨周期路径的 IDPP 初始化和约束优化

[双端探针](../probes/neb_periodic.py)复用上游路径插值、IDPP 模型与固定原子接口，
将两次独立的 NEB 优化串联。海光用显式 Torch 参考后端，H100 用上游默认 Warp。
[验收契约](../docs/S10_NEB_CONTRACT.md) · [兼容性回归](../packages/framework/test/compatibility/test_neb_periodic_reference.py)

## 几何与验收

边长 8 的三轴周期立方盒，每图像两个原子。固定第二个原子在原点，移动原子从
(7,1,0) 到 (1,1,0)。最小镜像沿 x 正向走 2。五个图像的初始 x 坐标为
7、7.5、8、8.5、1。两端点冻结。FP64，弹簧常数 1，FIRE2，每阶段最多 300 步，
有效力阈值 1e−5。内部图像共三个。

IDPP 目标间距均为 √2，线性路径中央间距仅为 1。第一阶段收敛后中心 y 为
1.4142173739472208。第二阶段从全新路径启动，只复制 IDPP 坐标，立即攀爬。
以移动原子相对固定原子的最小镜像 (x,y,z) 定义局部势
V=(x²−1)²+(y−1)²+z²。两原子受力等大反向。约束使第二个原子保持原位。
中心鞍点为 (0,1,0)，相对初态能垒为 1。势和数值采用解析单位。

| 阶段 | 两端步数 | 模型求值次数 | 海光末态最大有效力范数 | 两端末态有效力最大分量差 |
|---|---:|---:|---:|---:|
| IDPP | 112 | 113 | 6.9661e−6 | 8.47e−22 |
| 攀爬 NEB | 93 | 94 | 9.1573e−6 | 5.55e−17 |

对照首次运行的 `trajectory` 逐帧比较所有移动原子，两个阶段的坐标分量最大差均为
2.22e−16。两端独立断言每次模型求值时两个端点和各图像固定原子的坐标与初值完全相同，
相邻位移经最小镜像处理后 x 为正，段长小于 1。末态固定节点的有效力和速度均为零。
对照 `state`，两阶段末态坐标、能量、段长、模式和状态的最大差均为零。
最后攀爬图像索引 2，五个状态均为 1，四段长度为 0.5±4.58e−6。
最终能量约 [0, 0.5625068655, 1.0000000000000353, 0.5625068655, 0]。
IDPP 只控制初始几何。这里的能垒来自解析势，真实材料的迁移能垒待验。

## 同工作量单卡计时

运行前检查利用率、显存和进程。海光选空闲物理卡 4，BW1000 64G，DTK 26.10，
Torch 2.13.0 HIP，工作树两个包。远端空闲物理卡 0，H100 80GB，Torch 2.13.0+cu130，
应用仓库 d935c44 有原有修改，Framework cae2dc0 和 Ops 88700b5 工作树干净。
两端核对实际导入目录，仅暴露一张卡。海光同时运行 CPU 回归，共享负载可影响耗时。

| 五图像两阶段端到端 | 海光 ms | H100 ms | 海光 / H100 |
|---|---:|---:|---:|
| 进程内首次调用，含轨迹采集 | 7660.60 | 1077.80 | 7.11 |
| 预热后五次中位数 | 1555.45 | 681.20 | 2.28 |

从构造端点到两个优化器退出，前后设备同步。导入、导出和末态检查在计时区间外。
首次调用含设备内逐帧复制，可能命中磁盘缓存，JIT 未单列。随后关闭采集，预热一次，
再各跑五次。海光为 1553.38、1555.45、1557.68、1595.07、1545.20 ms，
H100 为 683.05、681.20、679.11、678.02、682.52 ms。步数与轨迹以首次调用为准。
该比值只适用于此小规模工作流。

## 回归与复跑

海光单卡含 CPU 参数共 92 项通过。沿用 [S10.0](s100-neb.md) 的独立 CPU 环境运行
上游七文件，261 通过、99 跳过。项目环境 `bash scripts/check_cpu_reference.sh` 三组分别通过 522、390、52 项，
跳过 58、91、18 项。
确认两端空闲后用当次卡号和远端 UUID 复跑。比较两次输出中按阶段、步数标识的
`state` 和 `trajectory`，核对数组形状，再取逐元素绝对差的最大值。

```bash
source scripts/activate_hygon_env.sh project
export HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
timeout -k 3 125 python -m pytest -q --tb=short packages/framework/test/compatibility/test_neb_paths_reference.py packages/framework/test/compatibility/test_neb_forces_reference.py packages/framework/test/dynamics/test_paths.py packages/framework/test/dynamics/test_idpp.py packages/framework/test/compatibility/test_neb_periodic_reference.py
timeout -k 3 150 python -u probes/neb_periodic.py
ssh -p 34322 gxn75 "cd ~/codes/alchemi-app || exit 1
CUDA_VISIBLE_DEVICES='${GPU_UUID:?select_idle_GPU}' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 timeout -k 3 270 .venv/bin/python -u - --upstream" < probes/neb_periodic.py
```
