# S1 双包候选隔离环境验证

2026-12-27。建议 S2 使用 DTK 26.10、海光 Torch 2.13 的独立环境接入完整源码。原样双包在无 Warp 环境仍不能运行实际 Batch 与 Dynamics，保持 Candidate。原产品仍用 DTK 26.04 与 Torch 2.9。

## 基线和可回退点

本地 develop 从 e796186 快进到 9ee1a1af05fecbf01f163d2480b4763bfc3e6822，包含 [669 项 CPU 基线及定向验证](optimization-2026-12-27.md)对应的 b77bd4b 产品树。S1 从该提交建立 sync/upstream-2026-12 独立工作树。需要复现旧版时从该 SHA 建立另一工作树即可，不重写历史。未重新发布旧版 wheel。项目 .venv 前后 uv pip freeze 一致，产品锁和 packages 无变更。

使用[冻结输入](../docs/UPSTREAM_CANDIDATES_2026_12.yaml)中的 SHA，两个独立 detached worktree 保留完整上游，源码工作树干净，LICENSE 均保留。Python 3.12.13、build 1.3.0、hatchling 1.27.0。在独立 build-env 运行 python -m build -w -n，两个构建退出 0，逐文件校验 wheel 里的 Python 文件均与对应 tag 相同。

| 包 | tag / tree | 包内 Python 文件 | 本次 wheel SHA256 |
|---|---|---:|---|
| Framework | v0.4.0 / 204b1d3fdc1c64eef5cb0cc5800bc77d2763427a | 316 | 560b60b2f21c4b89eee94ef51df4c790a7ba432d29122d7c0d63d673b3c8cfe1 |
| Ops | v0.6.0 / 952575ab9c3624386fa35111f13c548688789ead | 185 | 0e098c719078255f69021eb7a52811e52dac720b608f90856741f6e75f84a1f4 |

121 处显式跨包导入静态找到符号，未验证调用语义。按 9ee1a1a 产品树与候选比较，Framework / Ops 分别有 1363 / 600 个 AST 接口与导出差异。旧锁到候选的差异另见[上轮报告](upstream-review-2026-12.md)。所有文件三方文本检查有 27 / 3 个冲突文件，包含非 Python 文件。仅 Python 为 25 / 2。差异工具单元测试 21 项通过。

## 隔离运行环境

新建两个环境，以 configs/hygon-reference-lock.txt 中的依赖和本地 wheelhouse 为输入，用 uv pip install --no-deps 显式装入固定包及候选 wheel，避免解析器替换海光 Torch。以 uv pip check 独立检查依赖，退出 1 的结果保留。没有安装 NVIDIA Warp、PhysicsNeMo 或更换驱动。

| 组合 | 测试与结果 |
|---|---|
| env29，DTK 26.04 / Torch 2.9.0+das.opt1.dtk2604 / Triton 3.3.0 | 基线锁叠加两个候选包有 5 个依赖问题。另不满足 Ops 可选 torch extra 的 >=2.10。三个原样模块 CPU 和 HCU4 各 13 项通过 |
| env213，DTK 26.10 / Torch 2.13.0+dtk2610.2610261432.gefb4e1 / Triton 3.7.0+dtk2610.torch2130.2610212057.g024953 | 满足 torch extra。初次 torch 导入缺 libmpi.so.40，进程内引入 /opt/openmpi/5.0.11/lib 后恢复。原依赖集仍有 5 个问题。三个原样模块 CPU 和 HCU4 各 13 项通过 |
| env213 最终组合 | click 8.5.1、plotext 5.3.2、NumPy 2.3.5；原 matscipy 1.1.1 要求 NumPy <2，改为 1.3.1。重测安装 wheel 内三个模块，CPU 和 HCU4 各 13 项通过。80 个包还缺 warp-lang >=1.16.0、nvidia-physicsnemo >=2.2.0 |

公开导入检查使用独立解释器 -I -B，核对导入路径都在对应环境中。两套环境的 torch、triton、nvalchemi 顶层和 mace.modules 可导入，未验证 Triton kernel。nvalchemiops、nvalchemi.data、data.batch、dynamics.base、models.mace 和 nvalchemiops.torch.fire2 均首先报缺 warp（检查退出 1）。入口包括 Ops __init__.py:18、Framework data/level_storage.py:94 和 dynamics/hooks/_utils.py:36。PhysicsNeMo 是依赖声明缺口，尚未走到其运行验证。

[探针](../probes/upstream_sync_v1.py)按 SHA256 校验原样 group_layout、hooks/_context、hooks/_protocol。使用 ProbeBatch 夹具，验证完整分组掩码、拒绝部分组、到达索引字段、FP32/64 广播及一阶梯度等。旧版默认模式 CPU 11 项也通过。HCU4 映射到 cuda:0，BW1000 64G gfx936，各探针限时 90 秒，成功退出 0。没有用这些结果认定公开 Batch、补位生命周期、分布式或上游 Warp 内核通过。

## 真实模型环境核验

env213 最终组合，mace-torch 0.3.15、e3nn 0.4.4，通过 ASE MACECalculator 直接加载本地 mace-mpa-0-medium.model，校验 SHA256 为 75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638。Si2 原子位置 (0,0,0)、(2.31,0.1,0.2) Å，边长 8 Å 全周期立方胞。核对模型参数设备和 FP64、输出有限值，CPU/HCU4 对照 rtol=1e-7、atol=1e-8 通过，退出 0。最大绝对差为能量 8.88e-16 eV、原子力 3.55e-15 eV/Å、应力 2.17e-17 eV/Å³。未用 Framework MACEWrapper，无真实弛豫、性能或训练结论。

## 复核与下一步

主仓根目录下 artifacts/upstream-sync-2026-12/ 保存独立环境、candidate、dist、prep.sh、lock29.txt、lock213.txt、candidate-freeze.txt、run.sh、stock.py、mace_check.py、static-evaluation.json、check*.log、stock*.log 和各轮结果。prep.sh 用于空白实验目录的首轮安装，最终 env213 在此基础上用 uv pip install --no-deps 单独固定表中四个版本。复核现有环境时不要重新创建环境。下列命令在主仓根目录的 bash 中执行，HCU 命令仅在确认 4 号卡空闲后运行。

```bash
export D="$PWD/artifacts/upstream-sync-2026-12"
cd "$D"
uv pip check --python env213/bin/python
bash run.sh 26.10 213 stock.py
bash run.sh 26.10 213 worktree/probes/upstream_sync_v1.py '' --release v0.4.0 --framework-root env213/lib/python3.12/site-packages --device cpu --output repeat-cpu.json
hy-smi
bash run.sh 26.10 213 worktree/probes/upstream_sync_v1.py 4 --release v0.4.0 --framework-root env213/lib/python3.12/site-packages --device cuda:0 --output repeat-hcu.json
bash run.sh 26.10 213 mace_check.py 4
```

前两项预期非零。run.sh 仅在子进程 source /opt/dtk-26.10/env.sh，再将 /opt/openmpi/5.0.11/lib 放到 LD_LIBRARY_PATH 首位，清空 PYTHONPATH，设置 OMP_NUM_THREADS=1 和 HIP_VISIBLE_DEVICES，使用 timeout 90 env213/bin/python -I -B。env29 用 26.04，无额外 MPI 路径。

建议 S2 在独立分支保留两个 tag 的完整历史与测试并核对树哈希，隔离登记依赖差异。首先恢复无 Warp 导入、存储及 Batch，再接入后端。保留上游默认路径，对未安装的 Warp 与 PhysicsNeMo 依赖显式报错。新环境须复验 HIP 扩展 ABI、数值与全部应用后才可替代产品环境。
