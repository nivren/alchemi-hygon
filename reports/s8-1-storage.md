# S8.1 存储入口整合验证

2026-12-29，在 c3ed24b 基础上的 S8 分支 `4697956`，project 环境，使用源码成对加载。依据 [S32-STORAGE-001](../docs/S32_STORAGE_CONTRACT.md)。Framework 采用当前上下文选择，Ops 的 torch_reference.storage-v1 登记第七个入口 expand_segments。框架统一管理分段写入前容量预筛选和压紧后邻居偏移。后续执行器需接受该调用约定，具备内部处理时需同步调整策略并验证恰好一次处理。

## 回归记录

新增两个索引类型用例和一次实际分发跟踪。实现前 3 项失败，分别暴露未注册和层内绕过执行器问题。实现后在 CPU、HCU4 通过。输入边界 [0,2,2,5]、选择 [2,1,0,2]，输出 int64 [2,3,4,0,1,2,3,4]。空选择与空段返回零长度，重复选择总量 2³¹ 触发 OverflowError。另验 bool、int32/64、FP32/64 字段压紧及掩码写回。现有成组复制与压紧对照按整数与浮点逐项零容差检查。

| 执行范围 | 通过 | 跳过 | 本地日志（artifacts/） |
|---|---:|---:|---|
| scripts/check_cpu_reference.sh，Ops、Framework、生命周期选测 | 406 + 312 + 52 | 52 + 59 + 18 | s81-cpu.log |
| CPU 存储分发与可选导入 | 26 | 1 | s81-final-cpu.log |
| CPU test_level_storage，排除 4 个直接调用 Warp 的专属测试 | 164 | 9 | s81-level.log |
| CPU test_batch 选择 index_select | 14 | 10 | s81-batch.log |
| HCU4 单卡存储分发 | 23 | 0 | s81-final-device.log |
| HCU4 可见时 test_batch 选择 index_select，含主机参数 | 23 | 1 | s81-batch-device.log |

不同测试集合存在重叠。常规 CPU 门在追加五个字段类型用例前执行，最后两轮定向分发测试均包含这五项。单卡 Batch 跳过双卡用例。原始日志本地保留。完整 CPU 门见仓库脚本，独立复跑方法如下。

```bash
source scripts/activate_hygon_env.sh project
export OMP_NUM_THREADS=1
HIP_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q packages/framework/test/compatibility/test_{storage_dispatch,optional_imports}.py
```

单卡先检查资源，再以空闲卡序号设置 HIP_VISIBLE_DEVICES，限时 100 秒运行 test_storage_dispatch.py。分层和 Batch 测试在相同环境通过以下入口调用，单卡只运行 Batch 选测。

```python
import pytest
from nvalchemi.data import storage_backend

with storage_backend("torch_reference"):
    result = pytest.main(["-q", "packages/framework/test/data/test_batch.py", "-k", "index_select"])
    raise SystemExit(result)
```

CPU 分层测试将路径改为 test_level_storage.py，筛选式改为 `not ExpandSegmentsWarp`。Warp 加速路径、海光默认配置、成对 wheel、多卡、全流程弛豫和性能仍待分别验收。动态展开为检查 int32 输出上界读取一次设备标量。
