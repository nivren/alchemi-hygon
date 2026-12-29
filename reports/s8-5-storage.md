# S8.5–6 单卡存储实测

2026-12-29，BW1000 64G，gfx936:sramecc+:xnack-，海光 Torch 2.13.0，DTK 26.10。执行时无其他可见作业，单进程依次使用 `torch_reference.storage-v1`、`hip.storage-v1`。测量使用相同的 9 种工作负载、7 个入口，每实现 63 组。有效样本见 `artifacts/s8-m1-71sffP/torch_reference-final.json` 和 `hip-final.json`，含所有采样、流及设备同步事件。初轮 8 个体系按序号取模导致三组全选，已修正为按 37 置换后取整并重测两侧。下表仅使用修正后的结果。

## S8.5 负载和开发顺序

| 实际 Batch 循环 | 墙钟中位数 ms | 插桩总计 ms | 分段写入 ms | 分段压紧 ms | 两者时间占比 |
|---|---:|---:|---:|---:|---:|
| Torch | 50.00 | 56.13 | 22.80 | 19.70 | 75.7% |
| HIP | 35.14 | 40.98 | 13.39 | 14.03 | 66.9% |

一次构造 128 体系，用 8–16 原子循环分布。装满后每轮移出最后 32 个体系，随后重新写满，共 8 轮。新建目标、检查容量、写入、压紧、更新元数据计入整轮，输入准备在外。预跑后测 5 次，另用当前流事件按实际 Framework 分发打点一次。占比分母取同一插桩周期，包含区间内的主机提交空档。末态坐标与原始逐项一致。耗时改善 29.7%，对应 1.42 倍。

先做分段写入与压紧，复用掩码扫描基础实现邻居偏移和索引展开。容量与体系字段在这组补位中未成为主要耗时，保留同设备 Torch 组合。DTK 环境的 Torch cumsum 负责稳定前缀扫描。复制、索引生成及边偏移在有效分段上直接执行，减少行号、偏移和高级索引的临时分配。

## 七入口对照

4096×16 行小体系 FP32，1024 体系 0–256 行混合 FP64，8×65536 行大体系 FP32。字段宽度 3，边为两列 int32，掩码 bool，段指针 int32，ID int64。每类掩码目标比 10%、50%、90%，实际选择分别为 410/2048/3686、102/512/922、1/4/7。写入和展开取选中段，压紧保留其余段。每入口每形状记录首次、5 次预热、15 个同步墙钟样本。取每组中位数，再取九组中位数。速度比为 Torch 时间除以 HIP 时间。

| 入口 | Torch μs | HIP μs | 比值 | 各组比值范围 |
|---|---:|---:|---:|---:|
| `expand_segments` | 252.4 | 248.6 | 1.02 | 0.95–1.17 |
| `put_masked_segmented` | 519.8 | 294.5 | 1.77 | 1.62–1.81 |
| `defrag_segmented` | 490.1 | 339.4 | 1.44 | 1.41–1.46 |
| `shift_put_segments` | 444.1 | 154.6 | 2.87 | 2.83–2.92 |
| `compute_put_fit_mask_per_system` | 114.0 | 127.7 | 0.89 | 0.88–0.90 |
| `put_masked_per_system` | 328.5 | 338.4 | 0.97 | 0.96–0.97 |
| `defrag_per_system` | 215.2 | 228.0 | 0.94 | 0.94–0.97 |

| 入口 | Torch 核数 | HIP 核数 | Torch 同步 | HIP 同步 | Torch 峰值 MiB | HIP 峰值 MiB | Torch GB/s | HIP GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `expand_segments` | 13–15 | 7–8 | 2 | 2 | 7.002 | 3.501 | 2.02 | 2.09 |
| `put_masked_segmented` | 26–29 | 8–10 | 3 | 1 | 12.251 | 0.063 | 2.99 | 5.40 |
| `defrag_segmented` | 24–27 | 10–12 | 3 | 1 | 8.751 | 6.001 | 3.19 | 4.67 |
| `shift_put_segments` | 21–23 | 3–4 | 3 | 1 | 9.001 | 0.032 | 2.36 | 6.78 |
| `compute_put_fit_mask_per_system` | 7–8 | 7–8 | 1 | 1 | 0.067 | 0.067 | 0.02 | 0.02 |
| `put_masked_per_system` | 19–20 | 19–20 | 1 | 1 | 0.102 | 0.102 | 0.03 | 0.03 |
| `defrag_per_system` | 9 | 9 | 1 | 1 | 0.078 | 0.078 | 0.05 | 0.04 |

峰值为调用期间 Torch allocator 增量最大值。有效 GB/s 用选中载荷字节和墙钟计算，压紧统计保留行读写，展开统计输出，未计补零、扫描、掩码和其他元数据流量，fit 单独按两次掩码传输计。核数为 profiler 设备活动中剔除拷贝、填充的事件。同步列为每次采集记录的 StreamSynchronize 和 DeviceSynchronize 事件总数，含采集器收尾的 1 次 DeviceSynchronize。分段补位、压紧、邻居平移从 2 次调用内流同步降至 0，框架容量检查和回读及其他入口仍可同步。

| 入口 | 首次 Torch μs | 首次 HIP μs | 小 Torch μs | 小 HIP μs | 混合 Torch μs | 混合 HIP μs | 大 Torch μs | 大 HIP μs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `expand_segments` | 15741.9 | 733096.6 | 252.4 | 249.8 | 244.4 | 251.0 | 260.4 | 236.6 |
| `put_masked_segmented` | 6417.3 | 9877.3 | 528.5 | 317.9 | 519.8 | 294.5 | 515.1 | 291.3 |
| `defrag_segmented` | 19629.2 | 14371.2 | 500.2 | 349.1 | 490.1 | 339.4 | 483.6 | 336.6 |
| `shift_put_segments` | 654.4 | 308.3 | 450.3 | 157.8 | 441.8 | 154.6 | 444.1 | 154.2 |
| `compute_put_fit_mask_per_system` | 16558.0 | 14488.1 | 118.3 | 132.7 | 114.0 | 127.4 | 113.8 | 127.4 |
| `put_masked_per_system` | 642.2 | 707.9 | 330.8 | 343.4 | 328.5 | 338.4 | 320.9 | 333.1 |
| `defrag_per_system` | 455.4 | 385.9 | 221.0 | 228.9 | 215.2 | 228.0 | 203.6 | 216.2 |

首次列为各入口在 4096×16、410 个选中时的第一次调用，按进程内先后顺序测量，包含首次分配和运行时开销。HIP 展开包含加载已有扩展缓存。空缓存首次单独 JIT 编译与加载约 22.8 秒（初版，jit.log）。发行包从新目录重新编译见独立门。展开的小体系收益不稳定，峰值和带宽随形状变化。实际应用证据与准入结论见 [M2](s8-m2.md)。

复测前确认单卡空闲，在项目根目录执行以下命令。设备号可按分配修改。重复调用热测需要可用的 DTK、兼容编译器及 Ninja。

```bash
source scripts/activate_hygon_env.sh project
export HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 MAX_JOBS=2
timeout 165 .venv/bin/python probes/storage_benchmark.py --backend torch_reference --output artifacts/torch-storage.json
timeout 165 .venv/bin/python probes/storage_benchmark.py --backend hip --output artifacts/hip-storage.json
timeout 165 .venv/bin/python probes/storage_benchmark.py --backend hip --validate-only --output artifacts/hip-checked.json
```
