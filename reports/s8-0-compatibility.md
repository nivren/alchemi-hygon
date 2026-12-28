# S8.0 适配兼容性复查

本表反映 S8.0 起点。逐项处理结果和迁移方式见 [M1](s8-m1.md)，显式存储与准入见 [M2](s8-m2.md)。

2026-12-29。对照旧海光 `9ee1a1a`、[锁定上游](../docs/UPSTREAM_LOCK.yaml) 和海光 `c3ed24b`。以 [S2 补丁与修复索引](upstream-s2-2026-12.md)、[S3.2](upstream-s32-2026-12.md)、[S5](upstream-s5-2026-12.md)、[S7](upstream-s7-2026-12.md) 为历史证据。复查范围是本轮升级与旧应用的差异。历史延期的训练、多卡、编译以及新版 L-BFGS 尚需各自验收。

| 项目 | 旧版及上游对照 | 适配版证据与处置 |
|---|---|---|
| 默认存储 | 旧版 level_storage.py 构造时选 TorchStorageBackend。0.4.0 的分段展开在加速设备调用 Warp | S3.2 a74a298 恢复显式 Torch，默认沿用上游。无 Warp 的 defrag 与 DCU 选择失败。S8.3 恢复海光默认体验，S8.4 将无上下文调用纳入验收 |
| 存储分发 | 旧版 expand_segments 为后端方法。上游重构为多层存储 | 六个入口已注册。LevelStorage._expand_idx 直接分支，put 和 Batch.defrag 分别判断 Torch 预筛选和邻居重定位。S8.1 统一入口，S8.2 核对边界与组语义 |
| 使用方式 | 旧版默认 Torch 有独立测试 | examples/README.md 明示作用域，scripts/check_cpu_reference.sh 的 Framework 测试统一包裹上下文。S8.3–4 增加独立进程默认入口并保留显式门 |
| 能量漂移 | 旧版 EnergyDriftMonitorHook 接收 compute_backend | dynamics/hooks/monitors.py 仅从 workflow 取后端。S8.7 恢复独立覆盖并测试未指定时继承、非法值拒绝 |
| 邻居几何 | 上游统一了位移方向与 COO 索引类型 | 见 [S3.4](upstream-s34-2026-12.md)和[几何契约](../docs/S35_GEOMETRY_CONTRACT.md)。按 r_j−r_i+S@cell 与 int32 验收。S8.7 记录需要适配的历史断言 |
| 轨迹输出 | 旧应用可读取邻居，新上游 3aedb9d 的 dynamics/sinks.py 明确排除五个可重建邻居字段 | HostMemory 跟随上游。S8.7 核对读取方和重建所需配置，验证重算后的邻居集合、PBC 与 ID，记录迁移办法 |
| 后端选择 | 旧版具备注册与选择规则，升级后重接注册表 | 当前存储 auto 未准入，hip 也无存储执行器。S8.7 逐操作核对历史准入与当前能力，性能准入见 S8.5–6 |
| 历史工具 | probes/storage_backend_probe.py 依赖旧类，framework_neighbor_hip_contract.py 依赖 __wrapped__ | S8.7 迁至当前执行器与公共入口，独立构建的 cell key 探针另复现。新旧探针均需核对真实执行路径 |
| 测试映射 | git diff --diff-filter=D 9ee1a1a c3ed24b 在 Framework compatibility 下列出 test_backend_default_boundary、test_fire2_skin_functional、test_fire2_upstream_reference | S8.7 对照 test_storage_dispatch、test_hip_neighbor_skin、test_dynamics_reference_fire 的断言及独立参考，逐条补缺 |
| 新增依赖 | S1 导入受 Warp、PhysicsNeMo 限制，S3.1 已隔离部分导入。上游分组和新层级进入新写入链 | 导入测试和显式分组写入已有证据。S8.2 验多层容量，S8.4 验退出补位。S8.7 按场景核对其余延迟导入与可选能力，关联 feature ID |

## 复现与配对证据

本次在 project 环境 CPU 无 Warp 复现。用一个含两原子的 AtomicData 通过 Batch.from_data_list 建立 CPU 批次，对其调用 `defrag(torch.tensor([False]))`。默认路径抛出 ModuleNotFoundError（warp），显式 torch_reference 结果 batch_ptr 为 int32 [0, 2]。S2 已列出 LP-004/070，S3.2 以显式成功和默认缺依赖时报错验收，S5 延续显式上下文。这解释了前一轮验收漏掉正常入口的原因。

以下为 c3ed24b 的历史单卡补验。原始数据位于本地 `artifacts/recheck-c3ed24b-TUQfuo/`，含 validated.json、verify.py、joint.py、csp.log 与 csp2.log。复查读取既有结果，S8.4 需在新提交重新取证。

- 固定胞 32/32 收敛，655 步，最大力 0.00995462 eV/Å 以下。
- 三体系变胞 Torch/HIP 邻居、FP32/64 四组共 12 项达到 0.01 eV/Å 与 0.1 GPa 阈值。步数旧版 77/153/53，新版 77/153/54。joint.py 显式选择存储和调用方流。
- 46/92 原子算例原入口在 index_select 展开时导入 Warp 失败。叠加 Torch 存储和调用方流后 233 步，末态广义力 0.04355 与 0.04916 eV/Å。两个条件同时变化，需在 S8.4 固定流策略单独验证存储。11 种宽度合成重启 10 步结果逐位一致。
- S7 的 64 晶体核对覆盖入场、补位与退出，全部达到 10 步上限。长步收敛另计。

后续按 [S8 计划](../docs/S8_PLAN.md) 跟踪。兼容性收口以 M1 的真实默认入口和行为对照为准。
