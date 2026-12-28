# S3.3 显式 Torch 邻居参考

在候选分支 ee11715 上接续 LP-095。上游来源为[候选锁](../docs/UPSTREAM_LOCK.yaml)，海光迁移输入为 9ee1a1a。使用方式如下。

```python
from nvalchemi.neighbors import compute_neighbors
from nvalchemi.models.base import NeighborListFormat

compute_neighbors(batch, cutoff=5.0, format=NeighborListFormat.COO,
                  backend="torch_reference", method="cell_list")
```

NeighborListHook 接收同名 backend 和 method，模型工厂 make_neighbor_hooks 使用 backend 和 neighbor_list_method。选择 torch_reference 后默认 dense，周期半表显式选择 cell_list。省略 backend 沿用上游 Warp。auto 尚无获准的邻居实现，请求会明确报错。

## 复用和适配依据

| 部分 | 迁移处理 |
|---|---|
| 旧版本地实现 | 复用 Dense 枚举、Cell List 分箱、计数、扫描、填充和分层查询，以及皮肤距离缓存、容量扩缩、按体系重建逻辑。通过 S3.2 注册表绑定两个实现 |
| Ops 0.6.0 | [几何反向计算](../packages/ops/nvalchemiops/torch/neighbors/_autograd.py#L198)和[上游断言](../packages/ops/test/neighbors/bindings/torch/test_neighborlist.py#L1027)使用 r_j − r_i + shift @ cell。9ee1a1a 的向量与此互为相反数，模长相同。修正两种算法的向量及旧测试预期，补齐 Dense 周期 COO 几何返回，使用 int32 邻居指针 |
| Framework 0.4.0 | 使用 Batch.set_level 写回 COO，保留 ON_ADMISSION 的重置时序，验证同形换入和关闭 PBC 后清除旧镜像。校验晶胞与位置 dtype 一致，修正迁移来的溢出夹具，避免混用 FP32 和 FP64 |
| 兼容性 | S3.2 存储测试改用独立的未知操作名检查拒绝行为。原有上游测试保留。旧 auto 成功用例按候选准入策略改成显式构图，并单测拒绝 auto |

## 验证

DTK 26.10、海光 Torch 2.13、Python 3.12.13、OMP_NUM_THREADS=1。只读确认 HCU4 空闲，HIP_VISIBLE_DEVICES=4，限时单卡 BW1000。两包分别构建 wheel，以 --no-deps 安装在独立环境，通过 .pth 复用 S1 依赖，核对包来源和可见设备。

| 范围 | 结果 |
|---|---|
| Ops CPU，test_torch_reference_backend.py 和 test_torch_reference_cell_list.py | 24 通过 |
| Framework CPU，compatibility、Hook 和一次性构图 | 57 通过，1 项存储跨设备对照跳过 |
| Wheel CPU，邻居专项和可选导入 | 16 通过 |
| Wheel 单卡环境，邻居专项 | 20 通过，其中 8 项显式使用 cuda:0 |

[专项测试](../packages/framework/test/compatibility/test_neighbor_dispatch.py)用边长 2、横坐标 0.125 和 1.875 的跨界原子对，核验镜像 −1/+1、位移 −0.25/+0.25 和距离 0.25。FP32、FP64 均按独立表达式检查 Cell List 对坐标与晶胞的一阶及二阶导数。周期单原子半表只保留一条自镜像边，全表容量为一时触发溢出。CPU 另覆盖混合周期和三斜晶胞。原始日志在主工作树 artifacts/upstream-sync-2026-12/s33-final-{opscpu,fwcpu}.log 和 s33-verified-{cpu,hcu}.log。

当前范围为 eager 参考实现，逐体系循环和动态形状读取可能同步。高级接口边界见[契约](../docs/S33_NEIGHBOR_CONTRACT.md)。未实测 NVIDIA、HIP 自定义构图、端到端物理精度或性能。Ops 文件头检查通过，Framework 仍有上游 test_compile_halo_static.py 的文件头问题。
