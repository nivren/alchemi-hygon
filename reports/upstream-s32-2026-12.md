# S3.2 后端注册与 Torch 存储

2026-12-28 在 sync/upstream-2026-12 的 a771167 上接续 LP-094。候选 Framework 0.4.0 与 Ops 0.6.0 的版本及来源见[源码锁](../docs/UPSTREAM_LOCK.yaml)。

## 使用方式

在成对安装的候选包中，调用方显式包住整个批次操作。选择记录可用 selection.as_dict() 查看。

```python
from nvalchemi.data import storage_backend

with storage_backend("torch_reference") as selection:
    buffer.put(source, mask)
    source.defrag()
```

选择保存在当前上下文，嵌套调用共享，退出后恢复。默认和 None 继续走上游路径，在缺少 Warp 时，调用 Warp 写入仍会报错。显式上下文内的 Torch 存储支持统一层、分段层及完整分组的写入与整理，还会调整压紧后的邻居索引。动态长度读取可能触发主机同步。

Ops 从 9ee1a1a 恢复 ImplementationRegistry、BackendSelection、resolve_backend 和按声明加载的执行器。候选目录包含 Warp 默认标识和 torch_reference.storage-v1 的 6 个入口。auto 只允许唯一且已获准的匹配项，当前存储仅显式启用。HIP、Triton 和旧邻居、动力学实现待逐项重接。详见[契约](../docs/S32_STORAGE_CONTRACT.md)。

## 实测

环境为 Python 3.12.13、DTK 26.10、海光 Torch 2.13、OMP_NUM_THREADS=1。只读确认 HCU4 空闲后以 HIP_VISIBLE_DEVICES=4 限时执行，单卡 BW1000 映射为 cuda:0。

| 测试 | 结果 |
|---|---|
| 源码 CPU，Batch、GroupLayout、LevelStorage 及专项 | 613 通过，149 跳过，含设备相关跳过，7 条警告 |
| 源码单卡环境，Batch、GroupLayout 及专项按 put、defrag 和专项文件筛选 | 215 通过，368 未选，其中通过项包含 71 个名称带 cuda 的参数用例 |
| 安装包 CPU，导入及存储专项 | 18 通过，单卡对照 1 项跳过 |
| 安装包单卡环境，存储专项 | 15 通过，含 CPU 与 HCU 直接对照 |

S3.1 的三个上游用例在显式上下文内均通过 CPU 和 cuda 参数。单卡对照用 4 个体系共 10 个原子，目标仅容纳前一组 5 个原子。复制后原位压紧，掩码及两批的坐标、原子序号、邻居索引、原子与边指针、组编号共 13 个张量以零容差通过。该结果覆盖存储前向。NVIDIA Warp 执行、模拟精度、梯度、编译和性能待验。

两包分别构建 wheel，在 s32-wheel-env 以 --no-index --no-deps 安装，通过 .pth 复用 env213 依赖，核对两个包均来自新环境。Ops 文件头通过，Framework 仍有上游 test_compile_halo_static.py 文件头问题。改动文件 Ruff F401/F811/F821 通过。

## 复现

在候选工作树中加载 S1 环境后运行。原始日志与临时运行脚本位于主仓库 artifacts/upstream-sync-2026-12 下，分别为 s32-source.log、s32-hcu.log、s32-wheel-cpu.log、s32-wheel-hcu.log。首次临时运行脚本缺少多进程入口保护，修正后 Gloo 三项通过。

```sh
export PYTHONPATH="$PWD/packages/framework:$PWD/packages/ops"
export OMP_NUM_THREADS=1
HIP_VISIBLE_DEVICES='' timeout 170 ../env213/bin/python -B -c '
import pytest, sys
from nvalchemi.data import storage_backend
with storage_backend("torch_reference"):
    raise SystemExit(pytest.main(["-q", *sys.argv[1:]]))
' packages/framework/test/data/test_{batch,group_layout,level_storage}.py \
  packages/framework/test/compatibility/test_storage_dispatch.py
```
