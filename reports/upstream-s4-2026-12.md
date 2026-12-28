# S4 动力学、模型与结构弛豫候选验收

2026-12-28，分支 sync/upstream-2026-12。基线为 [Framework 0.4.0 和 Ops 0.6.0](../docs/UPSTREAM_LOCK.yaml)，按 [S2 迁移表](upstream-s2-2026-12.md)对照 9ee1a1a。范围见[契约](../docs/S4_RESTORE_CONTRACT.md)。本轮未合并到 develop，未变更锁。

## 实现与上游差异

| 阶段 | 对齐方式和验收边界 |
|---|---|
| S4.1 | 沿用上游 FusedStage 的 ON_ADMISSION、退出、首步预计算、reprime_pending 及 HostMemory。普通 step 和 masked_update 共用分阶段掩码，Hook 执行前保护非活动状态。HIP 使用 Torch 流。测试无退出、单独退出、快照独立性、补位 ID 和首步力。 |
| S4.2 | 通过注册表恢复 NVE、Langevin、NHC 与观察者，保持上游单位转换、温度重绑和独立随机步偏移。检查 3/5 阶 Yoshida、异构自由度、链状态冻结、重启、热统计与扩展能量。显式参考 NHC 在 DomainParallel 通信前报错。 |
| S4.3 | MACEWrapper 优先解析已存在的本地文件，保留名称下载和新版 train 语义。仅加载可信 checkpoint。CPU 检查冻结、权重更新和 FineTuningStrategy，单卡另测纯力损失。 |
| S4.4 | 对齐行晶格、部分周期方向、应力与晶胞力、对齐变换及非连续写回。保留 FIRE 和 FIRE2 的原子与晶胞联合控制。CPU 检查非正交有限差分、零下限和解析联合收敛。单卡用 HIP 邻居表和 Torch 优化器检查短轨迹、退出、补位。 |
| S4.5 | 恢复 ASECompatibleBFGS、ASECompatibleBFGSVariableCell、UnitCellFilter、异构分组和按 ID 重启。保留上游 L-BFGS 入口。Jacobi 的多流调度归 Torch 适配层，显式 HIP 求解器检查版本和返回状态。 |

对应 UBF-001–004 为 NHC，005–006、016 为生命周期，007 为离线模型，008 为存储槽位，009–015 为晶胞与状态。候选回归保持这些约束，未据此关闭上游问题。S4.1 的早期单项记录由本报告补充。

## 验证

环境为 Python 3.12、海光 Torch 2.13.0+das.opt1.dtk2610、HIP 7.2.26365、DTK 26.10、rocSOLVER 3.20.0.0a4420f8。单卡为 BW1000 gfx936。无 Warp 或 PhysicsNeMo。原始日志在主工作树 artifacts/upstream-sync-2026-12/。以下测试有重叠，单卡环境中的套件包含 CPU 对照。

| 范围 | 结果 | 日志 |
|---|---|---|
| CPU Ops test/torch | 380 通过，52 跳过 | s4-final-ops2.log |
| CPU Framework test/compatibility | 288 通过，59 跳过 | s4-final-fw.log |
| CPU 阶段、快照、观察者和补位选测 | 57 通过，19 跳过 | s4-life-final.log |
| CPU 本地 MACE-MPA-0 medium | 8 通过 | s4-final-mace.log |
| 单卡环境阶段、快照、观察者和补位选测 | 76 通过 | s4-life-hcu2.log |
| BFGS 步长溢出后保持全部状态，CPU 与两条显式 HIP 路径 | 3 通过 | s4-overflow.log |
| 两个 wheel 安装后，单卡环境混合套件 | 74 通过 | s4-wheel-final.log |
| wheel 本地 MACE 力损失 | 1 通过 | s4-mace-hip.log |

CPU 跳过项包括设备用例与 Warp 对照。上游默认 Warp 的补位测试在此环境缺依赖，保留原参数并单独运行显式 Torch 参数。两个 wheel 和 Ops sdist 构建成功，Ops 两种归档均含 16 个原生源文件。安装验证使用独立环境共享 env213 的依赖和 JIT 缓存，执行前检查两个包的导入路径。两个包的头部检查通过。Ruff F401/F811/F841 无新增问题，F821 在三个既有文件中仍报告与 f5d380f 相同的 9 处形状注解 B/G。

## 数值与设备边界

- 离线水分子使用给定邻居图。FP32 能量和力与 CPU 对照通过 rtol=atol=1e-4，单卡纯力损失反向获得有限且至少一项非零的参数梯度。CPU 的真实 checkpoint 优化步改变了参数。未验证完整训练或大体系精度。
- 两条原生路径在非默认流对 FP64 对称矩阵求解，随机种子 37，B=2，阶数 3、12、33、96、201。对 CPU eigvalsh 最大绝对误差 2.011e-12，正交性最大元素误差 4.93e-14，相对重构误差最大 7.01e-14，info 全为零，最多 10 轮。见 s4qual.log。
- 用 probes/ase_bfgs_lapack_trace.c 单独跟踪 6、9、15、18、33、96、201 阶。Torch 在前六组观察到主机 LAPACKE_dstedc 系列调用，参考路径已加运行时提示。显式 hip.bfgs-ase-rocsolver-v1 和 hip.bfgs-ase-jacobi-streams-v1 均未观察到这些符号。该探针无法排除其他主机操作。见 s4trace.log、s4-path-*.log。

## 复现入口

在候选根目录选择上述依赖环境，两个包的 test.conftest 同名，分进程执行。下面的 CPU 命令将 Torch 存储限定在 pytest 进程内。MACE 项须先设置 NVALCHEMI_TEST_MACE_CHECKPOINT 指向可信本地模型。

```bash
export PYTHONPATH="$PWD/packages/framework:$PWD/packages/ops"
export HIP_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
python -m pytest -q packages/ops/test/torch/
function run_s4_framework_tests() {
  python -c 'import pytest,sys
from nvalchemi.data import storage_backend
with storage_backend("torch_reference"):
    raise SystemExit(pytest.main(["-q", *sys.argv[1:]]))' "$@"
}
run_s4_framework_tests packages/framework/test/compatibility/
run_s4_framework_tests packages/framework/test/compatibility/test_{dynamics_selection,inactive_dynamics_outputs,heterogeneous_trajectory_reference}.py packages/framework/test/dynamics/test_{sinks,inflight,single_loop,admission_state,observer_hooks}.py -k 'dynamics_selection or refill_preserves_replacement_system_id or refill_preserves_system_ids_with_multiple_replacements or refill_replaces_graduated_with_fresh or inactive_dynamics_outputs or heterogeneous_trajectory or HostMemory or refill_replaces_dataset_forces or refill_primes_only or refill_allocates or refill_preserves_pending or reprime_entry_converges or reprime_on_entry_delays or graduated_kinematics or preserves_graduated_model or counter_and_hook_graduation or (test_inflight_refill and torch_reference) or no_write_when_no_converged'
if [[ -f "$NVALCHEMI_TEST_MACE_CHECKPOINT" ]]; then
  run_s4_framework_tests packages/framework/test/models/test_mace.py -k 'uses_existing_local_path or train_true or checkpoint_spec_round_trips_train_flag or checkpoint_wrapper_defaults_to or fine_tuning_strategy_force_loss_updates_real_checkpoint'
fi
```

单卡只在确认设备空闲后单独指定可见卡。wheel 套件选取 compatibility 下 test_ase_bfgs*_hcu、test_hip_variable_cell_workflow、test_dynamics_reference_langevin_restart、test_public_dynamics_reference、test_heterogeneous_trajectory_reference 及 test_dynamics_reference_nhc 的 test_restart_split_matches_continuous_and_rejects_invalid_state。另跑 test_mace.py 的 test_local_checkpoint_hip_force_loss。

## 后续

S5 建议固定输入和配置，对比旧基线与候选的实际应用、预热后耗时、显存和端到端成本。暂不放行自动后端选择。未验收 NVIDIA 默认路径、NPT/NPH、L-BFGS、多卡、完整编译或性能。旧基线性能数据不外推。
