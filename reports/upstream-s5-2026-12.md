# S5 应用回归和性能验收

2026-12-28。建议将 sync/upstream-2026-12 提交集成评审，保留 develop 的 9ee1a1a 作为回退点。本轮通过 [S5 约定](../docs/S5_ACCEPTANCE.md) 的单卡限定验收。模型加载时间增加，建议评审时单列短作业风险。未合并、发布或变更上游锁。

## S5.1 公开入口和修复

- 示例 01–09 通过作用域显式选择 Torch 存储。保留库默认选择。CPU 初测示例 08 失败，最小复现见 test_fused_bfgs_scopes_model_input_gradients_to_compute。上游 FusedStage 在整步开启位置梯度，与 ASE BFGS 的推理坐标约束冲突。包含这类优化器的融合流程现在将模型输入梯度限制在 compute 内，保留保守力求导、外部输入校验和其他阶段原有行为。
- 旧 CPU 入口引用已不存在的测试。恢复注册表、执行器、导入边界和 LJ 测试，按候选策略验证默认 auto 拒绝和隔离注册表中的显式准入。LJ 采用张量化边索引和逐原子归约，支持非周期全表/半表与周期全表，保留力及二阶导数。周期半表、开关函数、应力与域并行不在本次范围。新版 Hook 使用上游 DynamicsStage 枚举。
- 新 CPU 命令覆盖 Ops test/torch、Framework compatibility 和 LJ、上游生命周期选测、指定本地模型时的 MACE 选测。它与旧分支的筛选列表有差异，旧版 Warp 测试不能计作本次通过。

## S5.2 真实模型与补位

MACE-MPA-0 medium，Li₂MgGe、LiSnCl₃、NaLiTl₂ 共 4、10、4 个原子。单卡 FIRE/FIRE2 各验证 FP64、FP32 五步变胞轨迹。每步对照 Torch 邻居，核对周期镜像、能量、力、应力与优化器状态。

| 精度 | 最大能量差 eV | 最大力分量差 eV/Å | 最大应力分量差 eV/Å³ |
|---|---:|---:|---:|
| FP64 | 1.78e-15 | 1.51e-14 | 2.17e-16 |
| FP32 | 3.82e-6 | 5.12e-6 | 1.10e-7 |

旧探针在补位后、刷新前检查了待激活体系的邻居表。按 0.4.0 的 reprime_pending 语义，更新前核对实际使用的力，计算后核对完整邻居和模型输出。三种结构分别获得 1、3、2 次更新，四个融合步完成，体系 ID 和来源保持一致。这里按预算退出，物理收敛另见示例 08。

## S5.3 同机对比

旧基线 9ee1a1a，候选测量时 HEAD 为 66114c7 并包含 S5 工作区变更，产品与探针提交至 3e2c22e。性能比较用源码，安装包测试单列。见[逐次样本、哈希和误差](upstream-s5-samples-2026-12.json)。两轮分别按旧→新、新→旧顺序，每次启动独立进程。相同海光 Torch 2.13、DTK 26.10、HIP 7.2.26365、BW1000 64G 单卡、ASE 3.29.0、mace-torch 0.3.15、e3nn 0.4.4。各进程一个 OMP 线程，种子 42。

使用 FP64、B=3、HIP cell_list、skin=0，Torch 积分更新，禁用 Dynamo、cuEquivariance 与模型编译。FIRE/FIRE2 的 dt 为 0.02，NHC 为 0.5 fs、300 K、25 fs 耦合、三节链、三阶 Yoshida。每种方法分开记录首次任务、逐步审计、额外一次预热和七个热样本。合计每版本每方法 14 个热样本。逐步比对位置、速度、晶胞、能量、力及变胞应力，最大力差 1.87e-14 eV/Å，最大能量差 1.43e-14 eV。均满足原容差。

| 方法 | 短任务中位耗时 ms 旧→新 | 变化 | 三步更新 ms 旧→新 | 体系步/s 旧→新 | 峰值分配 MiB 两版 |
|---|---:|---:|---:|---:|---:|
| FIRE | 173.86 → 166.45 | −4.26% | 131.98 → 125.28 | 51.8 → 54.1 | 246.31 |
| FIRE2 | 175.18 → 167.43 | −4.43% | 133.38 → 126.52 | 51.4 → 53.8 | 246.30 |
| NHC | 166.12 → 167.18 | +0.64% | 126.62 → 126.81 | 54.2 → 53.8 | 246.30 |

短任务从内存中复制输入、构建 Batch 和动力学对象开始，含一次初始求力及三次更新，边界同步。更新段仅计后三步。吞吐按 9 个体系步除以短任务耗时，峰值为 Torch max_memory_allocated，未计外部库内存。CIF 读取、模型加载和文件输出单列或排除。共享服务器上有并行 CPU 测试。第二轮 FIRE2 仅从 168.37 降至 167.92 ms，数据不支持普遍提速结论。三个任务均未触发热运行或显存 10% 回退复查线。

首次模型加载含 from_checkpoint、eval 和冻结，旧版 207、169 ms，候选 449、445 ms。仅两个进程样本，未定位原因。首次 FIRE 任务含运行时初始化，旧版 13.88–14.17 秒，候选 13.34–14.00 秒。首次单独编译旧版扩展的尝试超过 235 秒，未纳入测量。核对五组 HIP 源文件相同后，两版共用已构建缓存。未测全新安装的总启动时间。

## S5.4 安装包与回归

| 项目 | 结果 |
|---|---|
| CPU Ops | 403 通过，52 跳过 |
| CPU Framework 兼容性和 LJ | 305 通过，59 跳过 |
| CPU 生命周期选测 | 52 通过，18 跳过 |
| CPU 本地 MACE 选测 | 8 通过 |
| 单卡环境 LJ 双粒子与空行 | FP32/64 CPU、DCU 共 4 通过，检查解析力、曲率与跨体系拒绝 |
| CPU 和单卡安装包 | 两组 01–09 均通过，另对比连续与拆分续算 |

CPU 跳过项包括加速设备和 Warp 对照。两个包的头部检查、compileall 和 git diff --check 通过。Ruff F401/F811/F841 无新增问题，F821 的 7 处 B 和 1 处 PipelineModelWrapper 注解在改动前已存在。未构建 Sphinx 文档。

两份 wheel 安装在独立环境，共享 env213 的依赖。Ops wheel 与 sdist 各有 16 个原生源文件。两份 wheel 内 Framework 332 个、Ops 240 个 Python 和原生源码文件与最终工作树逐字节一致。示例 01 在 DCU 选 HIP 邻居，05、06、08、09 选显式 Jacobi BFGS，模型示例使用 Torch 邻居。示例 08 两端均在 9 个融合步完成三体系，按输入索引对齐的末态能量最大差 4.45e-15 eV。示例 09 用 LiSnCl₃ 确认第二步发生实际位移，并比较 1+1 与连续 2 步的几何、能量、力和应力。短步示例没有统一收敛要求。

## 复现与证据

主工作树 artifacts/upstream-sync-2026-12/s5/ 下的 gate.log、fire.json、base/candidate/candidate2/base2.json、excpu.log、exhip.log 和 ljhip.log 记录上述成功复验，退出码均为 0。原始日志和模型不入库。从候选根目录执行，P 指向环境解释器，OLD 为干净 9ee1a1a，W 指向安装两份候选 wheel 的解释器。M 为可信权重，L 为样本目录，OUT 为新的输出目录。先确认设备空闲，GPU 编号按本机调整。

```bash
source /opt/dtk-26.10/env.sh
export LD_LIBRARY_PATH=/opt/openmpi/5.0.11/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 ROCM_HOME=/opt/dtk-26.10 PYTORCH_ROCM_ARCH=gfx936 MAX_JOBS=2
mkdir -p "$OUT"
NVALCHEMI_TEST_PYTHON="$P" NVALCHEMI_TEST_MACE_CHECKPOINT="$M" timeout 560 bash scripts/check_cpu_reference.sh
export PYTHONPATH="$PWD/packages/framework:$PWD/packages/ops"
export HIP_VISIBLE_DEVICES=4
timeout 220 "$P" probes/hip_variable_cell_mace_workflow.py --checkpoint "$M" --data-root "$L" --output "$OUT/fire.json"
function measure_mace_case() {
  local tree="$1" name="$2"
  shift 2
  TORCHDYNAMO_DISABLE=1 PYTHONPATH="$tree/packages/framework:$tree/packages/ops" \
    timeout 215 "$P" probes/upstream_s5_mace.py --root "$tree" --checkpoint "$M" --data-root "$L" --output "$OUT/$name.json" "$@"
}
measure_mace_case "$OLD" base
measure_mace_case "$PWD" candidate --compare "$OUT/base.json"
measure_mace_case "$PWD" candidate2 --compare "$OUT/base.json"
measure_mace_case "$OLD" base2 --compare "$OUT/candidate2.json"
unset PYTHONPATH
for device in cpu cuda; do
  timeout 195 "$W" -I -B probes/upstream_s5_examples.py --wheel --device "$device" --data-root "$L" --checkpoint "$M" --output "$OUT/$device"
done
timeout 135 "$W" -I -B -m pytest -q packages/ops/test/torch/test_torch_reference_backend.py -k lj_pair_curvature
```

本机使用 s34-cache 下同名子目录设置 NVALCHEMI_HIP_{BATCH_CELL_KEY_COUNT,BATCH_CELL_QUERY,BATCH_QUERY_MATERIALIZE,CELL_FILL,CELL_SCAN}_BUILD_DIR，BFGS 两个缓存为 s4-cache/eigh 和 s4-cache/jacobi。首次使用需另行预热。未覆盖大批量长轨迹、多卡、完整训练、上游 L-BFGS、NPT/NPH、NVIDIA/Warp 或自动策略放行。集成前建议优先评审模型加载和实际应用规模下的表现。
