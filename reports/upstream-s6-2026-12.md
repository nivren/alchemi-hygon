# S6 候选集成与回退评审

2026-12-28。建议保留候选分支用于限定验证，暂缓切换 develop。短轨迹数值和中位性能通过[评审约定](../docs/S6_INTEGRATION.md)。发布前还需解决默认分配器下的应用失败、明确独立安装方式，并复核短任务尾延迟。

## 来源与历史补丁

稳定点为 9ee1a1a，候选应用验收点为 56cfd89。按[锁文件](../docs/UPSTREAM_LOCK.yaml)逐包对比标签提交树、记录树和 import_commit 的 import_path 子树，Framework 0.4.0、Ops 0.6.0 均完全相同。候选相对上游的 13 和 7 个许可相关路径中，两包各只有 test/_license/header_check.py 变化，接受移植文件头。LICENSE 与归属文件未变。

[历史修复索引](../docs/UPSTREAM_BUGFIX_STATUS.yaml)保留十月快照，追加本次祖先关系检查。用本地 bare 缓存逐条运行 git merge-base --is-ancestor。UBF-003、005、008、014、015、016 的修复提交已进入 Framework 标签。UBF-009、011 对应的 6967a46 未进入 Ops 标签，按[代码审阅](upstream-review-2026-12.md)和晶胞力回归核对等价公式。其余八项没有登记上游修复 SHA。全部保留本地回归门。

## BW1000 单卡配对结果

同一 DTK 26.10、Python 3.12.13、Torch 2.13 隔离环境，单进程单卡，OMP 线程为 1。使用本地 MACE-MPA-0 medium、e3nn、FP64、显式 HIP cell_list、skin 为 0、Torch 积分器。输入为[固定清单](../probes/upstream_s6_li32.txt)的 32 个晶体共 267 个原子。模型与逐文件 SHA256、版本、每个方法首次任务、7 个热样本和逐帧误差见[采样记录](upstream-s6-samples-2026-12.json)。

第一轮旧版后候选，第二轮候选后旧版。两轮分别启动独立进程，第二轮仅对加载函数增加 Python 行事件计时和 GC 回调。旧版和候选共用候选探针，断言包路径和输入一致。每方法单列首次任务，再采集数值帧并预热，合并两轮的 14 个热样本取中位数。总耗时含构建批次、初始化、首次力计算和三步更新，边界同步。峰值为 Torch allocated，含在用的模型。

| 方法 | 旧版总耗时 ms | 候选总耗时 ms | 变化 | 三步更新 ms 旧→新 | 候选峰值 MiB |
|---|---:|---:|---:|---:|---:|
| FIRE | 355.82 | 363.49 | +2.16% | 260.84 → 265.57 | 2841.03 |
| FIRE2 | 354.69 | 360.96 | +1.77% | 259.92 → 263.48 | 2841.03 |
| NHC | 359.09 | 366.43 | +2.04% | 264.39 → 268.99 | 2845.27 |

峰值差均小于 0.01 MiB。三步逐帧检查 batch_ptr、位置、晶胞、速度、力、能量及变胞应力。最大绝对差分别为位置 4.45e-16 Å 以内、晶胞 1.82e-17 Å 以内、速度 7.69e-16 以内、力 3.42e-14 eV/Å 以内、能量 5.69e-14 eV 以内、应力 2.45e-15 eV/Å³ 以内。仅比较同设备旧版，未建立 NVIDIA 对照。

首次模型加载两轮为 196.95 → 414.57 ms、193.95 → 440.13 ms。计时从读取本地 checkpoint 构建模型到冻结并同步，不含解释器启动和此前的文件哈希。第二轮 torch.load 所在线段为 187.12 → 432.29 ms，其中 GC 为 5.18 → 249.60 ms。独立 cProfile 也显示反序列化、JIT 与 FX 重建占主要时间。GC 触发时点能解释本次加载差距，无法据此断言每次都会增加固定成本。未改变加载器、缓存策略或 GC 阈值。

两轮候选 FIRE 第七个样本分别为 648.62 和 644.32 ms，旧版两轮均小于 367 ms。三步更新未出现同幅尖峰，额外时间在建批到首次力计算之间。保留全部样本，不能从中位数推出尾延迟已达标。

用 2682555 的 --trace-gc 单独重跑候选并与 base 对照，三种方法数值通过。这组数据单列在 gc_diagnostic，未加入上表。加载仅 189.60 ms，其中 GC 2.67 ms。FIRE 尖峰移至第二个样本，总耗时 647.84 ms，初始化至首轮力计算期间的 GC 占 277.70 ms，三步更新 264.63 ms。这里只测量完整落在计时窗口内的 Python 回收事件。尚未定位触发回收的对象来源。

## 下游接口与失败模式

从相邻 alchemi-app 的工作树复制 apps、tests 和 pyproject.toml 到隔离目录。其 HEAD 为 aeb4ac0，包含未提交改动。apps/relaxation 下 Python 文件按相对路径排序，对 sha256sum 清单再取 SHA256 得 5a9a5b6f96905915951f5ce1cc857ba6f09e6f5aa6ed8bbc552055ca04d4b985。未修改原应用，不能将结果归给干净的 aeb4ac0。

用同一清单单独建输入目录，ALCHEMI_INPUT_WORKERS=1，调用 apps.relaxation.pipeline.run_relaxation。候选包在 data.storage_backend("torch_reference") 作用域内运行。模型为本地 FP64 e3nn，runtime 取 batch_size=8、max_wall_seconds=100、neighbor_backend=hip、skin=0。仅一个变胞 FIRE2 阶段，dt=0.02、fmax=0.01、stress_gpa=0.1、max_steps=5。

- 默认 expandable_segments=true 时，修复前两版均在首批报零体积，应用断言退出 1。候选诊断进程捕获 torch.linalg.inv 的原始 torch.AcceleratorError，报告 hipErrorOutOfMemory。8 个晶胞行列式均为正。错误暴露点不能证明求逆就是最早失败的异步操作，也不能证明物理显存耗尽。
- 显式设为 false 后两版退出 0。按文件名匹配，32 条原始索引、原子数、退出原因、状态和步数均一致，全部触及五步上限。最大差为能量 2.85e-14 eV 以内、最大力 3.89e-15 eV/Å 以内、最大绝对应力 1.30e-15 eV/Å³ 以内，体积差为零。27 个 CIF 的字节哈希不同。ASE 回读后元素顺序和晶胞一致，直接坐标差最大 6.68 Å，使用 find_mic 后最大距离 8.89e-16 Å 以内。此结果不覆盖收敛、FastEq、长作业或多卡。
- 修复限定于异常分类。Torch 参考网格和 HIP 批量元数据只对 LinAlgError 产生原有奇异晶胞提示。其余运行时异常原样传出，不在库中切换分配器。新增两项 CPU 测试修复前均失败，修复后通过。在 2682555 下用默认配置复测，应用断言仍退出 1，已直接报告 AcceleratorError 和 hipErrorOutOfMemory。

## 复核方法

使用 S5 隔离环境及相同的预编译缓存。P 指向该环境的 Python，M 为已核验的模型，L 为 Li-MP 根目录，S 为新的输出目录。以下命令在候选根目录执行，单卡任务需预先限定一张空闲卡。对照前将 ROOT 分别设为 9ee1a1a 或候选绝对目录，NAME 依次用 base、candidate、candidate2、base2。从第二次起用 --compare 指定前一版的结果。需要诊断垃圾回收时另加 --trace-gc。

```bash
export OMP_NUM_THREADS=1 TORCHDYNAMO_DISABLE=1
export PYTHONPATH="$ROOT/packages/framework:$ROOT/packages/ops"
timeout 260 "$P" probes/upstream_s5_mace.py --root "$ROOT" --checkpoint "$M" \
  --data-root "$L" --manifest probes/upstream_s6_li32.txt --output "$S/$NAME.json"
# 下面使用候选包
export PYTHONPATH="$PWD/packages/framework:$PWD/packages/ops"
"$P" -m pytest -q scripts/test_upstream_delta.py scripts/test_upstream_bugfix_regressions.py
"$P" -m pytest -q packages/ops/test/torch/{test_hip_batch_metadata,test_torch_reference_backend}.py
"$P" probes/reference_smoke.py --device cpu
NVALCHEMI_TEST_PYTHON="$P" bash scripts/check_hcu_reference_smoke.sh
```

CPU 同步工具 27 项、应用副本 tests/test_pipeline.py 9 项通过。Ops 两文件 CPU 36 项通过，18 个设备用例随后单卡执行。六个参考探针 CPU、HCU 均退出 0，显式覆盖 LJ、两种周期邻居、Verlet、动能和 FIRE。旧 torch_backend 模块只提供三个兼容导入，不改变 auto 策略。

单卡重跑 test_hip_batch_metadata.py 共 38 项通过，其中包括 CPU 用例及先前跳过的 18 项设备用例。原始日志、行事件脚本和应用副本保存在主仓库 artifacts/upstream-sync-2026-12/s6，不随 Git 发布。

## 合并、回退与后续条件

在临时 detached 工作树从 9ee1a1a 执行 git merge --no-ff --signoff 2682555。合并树 475a8a2e66b9d3758de26990239cdab814a1a508 与候选代码树相同。重新设置 PYTHONPATH 指向演练目录，27 个同步工具测试及六个 CPU 探针通过。执行 git revert -s -m 1 HEAD 后树为 5fccc8a38bfcfd10465f28ab96340dce9417f606，与原稳定点相同。两次状态均干净，演练目录已移除。此步骤验证 Git 内容，不覆盖已运行的进程、缓存和用户数据。

建议按下列次序推进。

1. 解决安装差距。原环境 Torch 2.9.0+das.opt1.dtk2604 低于 Ops torch extra 的 2.10 下限。候选隔离环境 uv pip check 检查 80 个包，有两项缺失，分别为 nvidia-physicsnemo>=2.2.0 和 warp-lang>=1.16.0。先明确 DCU 与 NVIDIA 的依赖边界，在空环境构建并安装两个 wheel，核对元数据及显式后端，避免覆盖稳定环境。
2. 在独立配置中核实应用分配器兼容性及更长的真实补位任务，观察显存、GC 长尾、收敛和重启。下游默认配置失败仍阻止直接切换。保持显式后端和旧环境，不放行 auto。
3. 经确认后通过 PR 采用有明确第一父提交的合并。若 develop 前移，重新检查差异、回归及撤销结果。发布时同时记录代码、环境、应用配置和模型哈希。出现数值偏差、漏结构或显存失败时停止新任务，恢复旧环境及配置，对实际合并提交执行 git revert -s -m 1，复跑稳定点烟测。不要改写共享历史。后续重新引入已撤销的合并时需处理撤销提交，不能只合并原分支尖端。
