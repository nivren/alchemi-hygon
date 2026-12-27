# S2 上游原样导入与海光补丁迁移清单

2026-12-27。sync/upstream-2026-12 已接入两个正式 tag 的完整历史。当前状态为 **Candidate**。
原有海光功能仍在本地 develop 的 9ee1a1a，使用旧版应用请保持该工作树和环境。
此阶段只建立新源码基线，没有合入 develop、发布或移植后端。

## 1. 来源与验收

| 包 | 官方 tag | 原样导入 | 可达提交 | 跟踪文件 | test/ 下文件 |
|---|---|---|---:|---:|---:|
| Framework | [v0.4.0](https://github.com/NVIDIA/nvalchemi-toolkit/tree/613b499f97694a0db988fddcaa790568f5415187) | 3aedb9d | 183 | 818 | 273 |
| Ops | [v0.6.0](https://github.com/NVIDIA/nvalchemi-toolkit-ops/tree/a0900f6fafebefb32731a461fae12dec71905288) | cf7527f | 170 | 636 | 213 |

[候选锁](../docs/UPSTREAM_LOCK.yaml)记录 URL、完整提交、树哈希、导入提交和许可证清单。两个导入提交的第二父提交分别为官方 tag 指向的提交。工作树从 S1 的 d776788 继续，ac67f7b 仅清空隔离分支内的旧前缀，随后逐包 git subtree add，无 squash。完整的目录树哈希相同，包含文件内容、文件模式、许可证和测试。test/ 是文件计数，未执行完整上游测试。三个原样模块的证据不能外推到公开包。

- 用 S1 独立 build-env 从 packages 重建两个 wheel，分别与 S1 的 wheel 逐字节一致。环境和哈希见 [S1 报告](upstream-s1-2026-12.md)。
- DTK 26.10、海光 Torch 2.13、Python 3.12.13、OMP_NUM_THREADS=1，使用 S1 最终 env213 和本次导入的 Framework。在 CPU、空闲 HCU4（BW1000 gfx936，cuda:0）各限时 90 秒执行 upstream_sync_v1.py --release v0.4.0，均退出 0，各通过 13 项。仅覆盖分组、广播一阶梯度与 Hook 上下文等隔离用例。
- Framework .licenses/test_inventory.py 的 17 项及本地 test_upstream_delta.py 的 21 项通过。Ops header_check.py 退出 0。
- **保留的上游检查失败**。Framework test/_license/header_check.py 退出 1，唯一报告文件为 test/distributed/_core/test_compile_halo_static.py。该文件前五行有 NVIDIA 版权、Apache-2.0 SPDX 和简短声明，比模板短。在 S1 独立官方 tag 复跑同样失败。保留原始文件与原断言，后续跟踪上游模板修复，未作合规通过声明。
- 首次对空前缀导入的 Ops 做单提交空白检查，已有 CRLF 文件被报告。对 9ee1a1a 到 S2 的实际变更运行 git diff --check 通过。根 .gitattributes 只对 Framework 第三方授权汇编设置 8 字符冲突标记，避免 RST 7 和 32 字符标题下划线误报，未修改汇编内容。
- 原始日志在主工作树 artifacts/upstream-sync-2026-12/s2-*。未运行旧版海光应用门，S1 确认原样源码在无 Warp 环境无法导入 Batch、Dynamics 和 MACEWrapper。旧版测试和特性状态按[历史锁](../docs/history/UPSTREAM_LOCK-9ee1a1a.yaml)解释。

## 2. 逐文件对照

[203 项文件表](upstream-s2-files.tsv)按旧锁到 9ee1a1a 的差异逐个记录文件、变更类型、三方文本结果、建议审查阶段和旧产品 blob。可用 git show 9ee1a1a:路径 查看原移植实现。旧基线提交和 tag 已分叉，试算以旧锁为参照，不能直接应用合并结果。

| 包 | 仅本地变化 | 双改可文本合并 | 双改有冲突 | 合计 |
|---|---:|---:|---:|---:|
| Framework | 55 | 19 | 27 | 101 |
| Ops | 93 | 6 | 3 | 102 |
| 合计 | 148 | 25 | 30 | 203 |

30 个冲突文件含 27 个 Python 文件、两个 pyproject.toml 与 methods.rst。它们是后续补丁重放风险，当前工作树无未解决合并。local-only 文件可以优先复用，仍须检查 API、依赖和 ABI。text-clean 文件需做语义回归。conflict 文件以新版接口为入口人工重接。阶段按首次审查的主要职责分配，共享文件可能跨阶段。

在 S2 工作树根目录运行以下只读核对。脚本核验冻结的两次导入，最后两条命令单独检查当前树是否仍原样，后续适配阶段应改用补丁差异审计。

```bash
python3 scripts/audit_s2_import.py | diff -u reports/upstream-s2-files.tsv -
git diff --exit-code 613b499f97694a0db988fddcaa790568f5415187 HEAD:packages/framework
git diff --exit-code a0900f6fafebefb32731a461fae12dec71905288 HEAD:packages/ops
```

## 3. 旧补丁的处理与验收

编号对应 [LP 原始索引](../docs/UPSTREAM.md)。下表按工作内容合并展示，包含历史测试、文档和探针。沿用测试目的，保留已在包外的工具，不把历史实验全部注册为生产功能。

| LP 编号 | 阶段 | 处理与回归 |
|---|---|---|
| 003、006、007、014、017–020 | S3 | 恢复可选导入、注册表、选择传递和执行器。对照默认 Warp 行为、未知后端报错和缓存隔离 |
| 004、070 | S3 | 重接 Batch 与 Torch storage，复验多字段写入、空位、分段与重排 |
| 005、013、015、016、021、022 | S3 | 保留 dense 和 cell list 参考，旧过渡名称 016 沿用最终 method 语义。复验周期镜像、full/half 和连续梯度 |
| 023–026、029、030、032–034 | S3 | 恢复 key、计数、扫描、填充和批量构建。按新 DTK 重新编译扩展，检查 wheel 与 JIT 来源 |
| 038、040–042、045、048–051 | S3 | 恢复查询、排序与几何候选，区分前向和反向，核对 padding、边序及容量错误 |
| 054、055、057–061、085、086 | S3 | 重接计划、运行时、元数据和协同查询。保持显式 HIP，逐项检查设备、流和重建 |
| 027、028、031、035–037、039、043、044、046、047、052、053、056、062、063 | S3/S5 | 保留基准、边界测试和 ADR。复跑正确性后再测预热、显存与端到端速度 |
| 001、008–012、081、082 | S4 | 恢复阶段退出、快照、观察者与补位。覆盖无收敛、冻结体系、同形换入及首步力 |
| 002、064–068、071 | S4 | 恢复积分器参数化测试、NHC 和 Langevin。检查重启随机数、链状态与热力学量 |
| 069 | S4 | 保留离线 checkpoint 路径，区分新版 train 参数的推理和力损失反传 |
| 072–080、084 | S4 | 重接应力、晶胞工具和两种变胞 FIRE。对照非正交胞有限差分、联合收敛及零下限 |
| 083 | 下游 | 保持应用归属 alchemi-app，项目示例验证公共接口 |
| 087–092 | S4 | 保留 ASE 全 Hessian BFGS、UnitCellFilter、异构批次、Jacobi 和重启。新版 L-BFGS 独立验收 |

补充审查 68cfb97 和 b77bd4b 的 HIP skin 缓存及后端选择失效，接入 ON_ADMISSION 时覆盖相同大小的新成员。66b5ccf 的掩码优化可复用新版 evaluate_mask 机制，必须保护旧 Hook 仅在收敛时触发的语义，并处理 reprime_pending。三项均未直接重放。

## 4. 数值与工作流修复逐项决策

沿用 [UBF 原始记录](../docs/UPSTREAM_BUGFIXES.md)的失败用例。以下为源码审查与后续验收要求，未通过对应新版本测试前不退休任何修复。

| UBF | 处理 |
|---|---|
| 001 | 新版 NHC 两处链调用未显式传 Yoshida 阶数，保留 3/5 阶传参对照 |
| 002 | 保留换入体系 Q 和 ndof 的异构计数检查 |
| 003 | 复验非活动体系私有链状态逐项不变 |
| 004 | 复验 eta 对时间的导数、可逆性和扩展能量 |
| 005 | 新版基础可变字段仅含位置、速度、晶胞，检查退出后能量、力、应力与最终几何匹配 |
| 006 | HostMemory 使用 selected._without_padding().to，验证同设备写入后再修改原数据不污染快照 |
| 007 | 新版仍调用 download_mace_mp_checkpoint，保留离线本地路径分支测试 |
| 008 | 新版已克隆初始目标掩码，优先沿用其槽位语义，验证 Torch 存储所有属性共享目标槽位 |
| 009 | 优先采用新版行晶格晶胞力公式，保留本地梯度、投影、非正交有限差分 |
| 010 | 保留左手晶胞处理与非连续视图写回回归 |
| 011 | 新版仿射变换含转置，单独核对非正交晶胞和位移上限 |
| 012 | 新版 FIREVariableCell 的 post_update 主要更新原子自由度，保留应力驱动与联合控制对照 |
| 013 | 保留功率归约和混合更新分步的竞态回归 |
| 014 | 对齐 AlignCellHook 时检查活动子集与力、速度、应力的坐标变换 |
| 015 | 复验退出、重排后优化器私有状态与体系 ID 一致 |
| 016 | 新版有首步预计算与 reprime_pending，优先沿用其生命周期，复验换入首步与同一步多阶段迁移 |

## 5. 下一阶段入口

建议 S3 首先解决 Ops 顶层 Warp 初始化、Framework 可选导入和 LevelStorage，再恢复显式后端注册、Torch 邻居参考和 HIP 构图。以无 Warp 公开导入、真实 Batch 多字段存储、默认后端显式失败与候选安装测试作为首批验收。分布式和完整训练需独立验证。
