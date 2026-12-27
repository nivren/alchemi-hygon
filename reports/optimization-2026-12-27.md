# 邻居表缓存与收敛判断复验

产品代码 b77bd4b，收敛改动 66b5ccf，起点 68cfb97。项目 .venv、DTK 26.04、海光 Torch 2.9.0+das.opt1.dtk2604。单卡使用空闲 HCU4，进程内 cuda:0。原始记录在本机 artifacts/close-1227/。

- ConvergenceHook.evaluate_mask 保持每体系一个布尔值。evaluate 继续返回索引或 None；无迁移配置仍校验判据。迁移用原地 masked_fill_，自定义索引判据保留。FusedStage 在活动体系内使用掩码，保留 any 以维持无收敛不触发的事件约定。不能宣称消除了全部同步或 fullgraph 已通过。
- 首轮隐藏 HCU 后四个默认设备与模拟流测试失败，原因是构造时未模拟设备可见性。显式覆盖 CPU/CUDA 两种默认选择，并在构造时模拟设备，保留流传播断言。首轮完整基线还发现 Hook 直接取实现 ID 违反 dispatcher 隔离检查。改用冻结 BackendSelection、cutoff、skin 作缓存键，测试选择变化时失效，原架构检查未放宽。

## 回归

```bash
source scripts/activate_hygon_env.sh project
export OMP_NUM_THREADS=1 NVALCHEMI_TEST_BACKEND=torch_reference
HIP_VISIBLE_DEVICES='' bash scripts/check_cpu_reference.sh
# 单卡运行前核对资源；CPU 轮将 HIP_VISIBLE_DEVICES 置空
HIP_VISIBLE_DEVICES=4 MAX_JOBS=1 timeout 120 .venv/bin/python -m pytest -q \
  packages/framework/test/dynamics/{test_single_loop,test_inflight}.py \
  packages/framework/test/compatibility/test*skin*.py \
  packages/framework/test/compatibility/test_executor_binding.py
```

最终各命令退出 0。base2.log 共 669 passed / 5 skipped（2 个 HCU BFGS 参数、3 个缺 Warp 的 NHC 对照），按脚本原筛选运行。cpu2.log 为 124 passed / 4 skipped，hcu2.log 为 128 passed，含 4 个真卡 HIP skin 参数，其余含 CPU 和 mock。两组有重叠，不累加。

## 单卡微测

使用 test_hip_neighbor_skin.py 的 _batch，32 个周期体系各 16 原子，边长 8，x 坐标 0 到 7.5 间隔 0.5，FP64，eager。每项预热 5 次、31 次计时，逐次同步前后取墙钟中位数。

| 项目 | 对照 ms | 优化 ms |
|---|---:|---:|
| HIP MATRIX，cutoff=2，静止反复调用，skin=0 对比 0.5 命中 | 4.970 | 0.620 |
| ConvergenceHook 状态迁移第一轮 | 0.505 | 0.250 |
| 同上第二轮 | 0.501 | 0.248 |

bench2.log 记录最终邻居结果。compare.log 交替执行 68cfb97 原 ConvergenceHook 与 66b5ccf 新版，均含状态归零，fmax 阈值 0.05，每隔 32 原子设一个 x 力为 1，其余为 0，核对迁移后状态为 [0,1] 重复 16 次。最终缓存修复后单独复测新 Hook 为 0.236 ms，状态核对通过。脚本 bench.py、compare.py 和旧源码 old.py 保存在同一原始记录目录。

静止批次的候选边半径不同；计时只反映缓存命中和状态迁移开销，不代表运动、变胞重建、MACE 完整步或生产吞吐。未复跑真实模型长轨迹和多卡。
