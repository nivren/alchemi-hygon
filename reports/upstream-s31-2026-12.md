# S3.1 可选依赖隔离与候选安装验证

基于 S2 的 f122497 和[原始锁](../docs/UPSTREAM_LOCK.yaml)，工作树为 sync/upstream-2026-12。仍为 Candidate。LP-093 的[契约与输入](../docs/S31_IMPORT_CONTRACT.md)只覆盖公开导入和基础分组。

## 改动与证据

- 原样版本导入 AtomicData 即进入 Warp 存储代码。现按需加载分段内核、动力学算子和 Hook，独立解析训练与分布式可选类型。Ops 缺 Warp 时允许导入命名空间，仍保留安装存在时的初始化和异常。未增加隐式后端或修改发行依赖。
- 对照 S2，修改模块已有的 `__all__` 列表与顺序不变。七个 Framework 命名空间的 178 个导出位置中，175 个可解析，另外 3 个都指向需 PhysicsNeMo 的 TorchProfilerHook。计数含重导出。无 Warp 时不承诺 Ops 的 24 个 torch 符号可执行。
- 新建 wheel 环境，以 `--no-index --no-deps` 安装本次两包，用 .pth 复用 S1 env213 依赖，关闭 PYTHONPATH，核对两个包均从新环境加载。S1 freeze 对比未变。未验证默认依赖解析、NVIDIA 或安装完整 Warp 和 PhysicsNeMo 后的执行。

| 验证 | 结果 | 范围 |
|---|---|---|
| CPU 安装包专项 | 4 通过 | 公开导入与类型身份、缺组件报错、损坏的 Warp 依赖错误传播、Batch 分组 |
| HCU4 安装包 | 1 通过 | BW1000，单卡 cuda:0，5 个体系共 9 个原子，位置形状 [9,3]，组编号 [0,0,1,1,1]，组内序号 [0,1,0,1,2] |
| 源码 CPU 回归 | 168 通过、26 跳过、3 失败 | 含专项、AtomicData、GroupLayout、Hook 上下文与注册、ConvergenceHook。跳过涉及设备及 pymatgen。原测试有一次能量字段随位置 dtype 转换的警告 |

3 项失败均在 test_group_layout.py 的分组 put 流程进入 buffer_kernels.py 时缺少 warp。涉及 test_put_copies_only_groups_that_fit 和 test_trim_and_defrag_remove_put_groups 的 trim、defrag 两个参数，后两项尚未进入整理步骤。未调整 skip、xfail 或容差。建议 S3.2 恢复显式 Torch 存储路径，验证容量不足时整组拒绝、多字段一致性、分段偏移、空位与整理。邻居构图、动力学、模型推理、训练、通信和物理精度仍待单独验收。

## 复核

在候选工作树、S1 的 DTK 26.10、海光 Torch 2.13、Python 3.12.13 和 OpenMPI 环境中执行。原始日志位于主仓库 artifacts/upstream-sync-2026-12/ 下的 s31-before.log、s31-all3.log、s31-source-check.log、s31-build.log、s31-wheel-check.log 和 s31-hcu-check.log。单卡运行前只读确认空闲，对安装包测试显式断言 HIP 可用且仅有一张可见卡。

```sh
export OMP_NUM_THREADS=1
HIP_VISIBLE_DEVICES='' PYTHONPATH="$PWD/packages/framework:$PWD/packages/ops" \
  timeout 180 ../env213/bin/python -B -m pytest -q \
  packages/framework/test/data/{test_atomic_data,test_group_layout}.py \
  packages/framework/test/hooks/{test_context,test_protocol,test_registry}.py \
  packages/framework/test/dynamics/test_single_loop.py::TestConvergenceHook \
  packages/framework/test/compatibility/test_optional_imports.py
for pkg in ops framework; do
  ../build-env/bin/python -I -B -m build -w -n -o "$PWD/../s31-dist" "packages/$pkg"
done
```

安装后从工作树外运行[专项文件](../packages/framework/test/compatibility/test_optional_imports.py)，CPU 隐藏设备，HCU 仅运行 test_public_batch_grouping。Ops 文件头通过，Framework 仍仅有上游 test/distributed/_core/test_compile_halo_static.py 文件头失败。Ruff F401/F811/F821 检查仍报上游 8 处 jaxtyping 的 B 维度标注，S2 同样为 8 处。
