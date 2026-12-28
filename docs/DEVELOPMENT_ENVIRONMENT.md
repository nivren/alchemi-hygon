# 海光 DCU 开发环境部署指南

本文面向第一次加入本项目的开发者。它描述的是当前已验证的 Hygon Torch reference
开发环境和可复现的检查方法，不是把所有上游 NVIDIA CUDA/Warp 功能一次性装齐的安装手册。
先建立一个能运行 CPU/reference 和 HCU smoke 的环境，再按具体任务增加依赖。

当前主机的事实以 [ENVIRONMENT.md](ENVIRONMENT.md)、
[configs/hygon-dcu-213-lock.txt](../configs/hygon-dcu-213-lock.txt)、
[S7_DCU.md](S7_DCU.md) 和
[configs/hygon-wheel-manifest.txt](../configs/hygon-wheel-manifest.txt) 为准。
旧基线（`9ee1a1a`、Framework 0.2.0 / Ops 0.4.1、DTK 26.04 / Torch 2.9）的锁文件保留在
[configs/hygon-reference-lock.txt](../configs/hygon-reference-lock.txt)，本机备份目录为 `.venv.bak-dtk2604`。
锁文件中的 /data/envs/*.whl 是主机本地海光 wheel；换机器时必须重新确认 wheel、DTK
和 ABI，不能把这些路径当成公共下载地址。

## 1. 环境分层

| 层 | 当前参考值 | 用途 |
|---|---|---|
| 操作系统/架构 | Ubuntu 22.04.5、x86_64 | 当前服务器基线 |
| DCU/DTK | BW200 / UBB BW1000、gfx936、DTK 26.10、OpenMPI 5.0.11 | HCU 运行和 HIP/Triton 编译 |
| Python | CPython 3.12（当前 uv 提供 3.12.13） | framework 0.4.0 / ops 0.6.0 声明版本的交集 |
| Torch | 2.13.0+dtk2610.2610261432.gefb4e1，海光本地 wheel | 模型、reference、HIP 算子和训练前端 |
| Triton | 3.7.0+dtk2610.torch2130.2610212057.g024953，海光本地 wheel | 基础能力已探针通过，生产算子仍未自动启用 |
| Python 环境 | 项目根目录 `.venv`（旧 DTK 26.04 备份为 `.venv.bak-dtk2604`） | 正式开发环境；被 `.gitignore` 忽略 |
| HIP JIT 缓存 | `~/.cache/torch_extensions/dtk2610_torch213` | 由激活脚本自动设置，与旧 DTK 26.04 缓存隔离 |
| 依赖源 | 本地离线 wheel 目录、北外 PyPI 镜像、`/data/envs/uv-cache` | 仅用于第三方 Python 依赖；Torch/Triton 仍从本地 wheel 来 |

当前已验证的 HCU 是共享服务器资源。ENVIRONMENT.md 和报告中的绝对耗时不能直接作为
发布性能承诺；新的 benchmark 必须注明是否独占设备、cold/JIT 还是 steady-state。

## 2. 前置检查

以下命令只读检查当前 shell，不安装软件：

~~~bash
cd /path/to/alchemi-hygon
command -v git
command -v uv
python3 --version
test -f /opt/dtk-26.10/env.sh
test -f /opt/dtk-26.10/env.zsh
test -d /opt/openmpi/5.0.11/lib
test -f /data/envs/torch-2.13.0+dtk2610.2610261432.gefb4e1-cp312-cp312-manylinux_2_28_x86_64.whl
test -f /data/envs/triton-3.7.0+dtk2610.torch2130.2610212057.g024953-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
~~~

如果 DTK 或 wheel 不存在，不要自行升级系统驱动、切换 /opt 下的 DTK 或从 PyPI 安装
CUDA 版 Torch。记录缺失项并使用 CPU/reference 路径继续工作，或向环境管理员申请对应
资源。

核对本地 wheel 的完整性：

~~~bash
sha256sum /data/envs/torch-2.13.0+dtk2610.2610261432.gefb4e1-cp312-cp312-manylinux_2_28_x86_64.whl
sha256sum /data/envs/triton-3.7.0+dtk2610.torch2130.2610212057.g024953-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
~~~

输出应分别与 [configs/hygon-wheel-manifest.txt](../configs/hygon-wheel-manifest.txt) 一致。

## 3. 创建或复用项目环境

项目环境不存在时创建 CPython 3.12 环境。已有 `.venv` 时不要随意覆盖；从旧 DTK 26.04 升级时应先备份为 `.venv.bak-dtk2604`。

先使用装有 `build` 和 `hatchling` 的独立 Python 3.12 构建解释器（`$BUILD_PY`）构建海光隔离变体 `+dcu` wheel（去掉默认 Warp / PhysicsNeMo 强制安装，不改动 `packages/` 内的上游 `pyproject.toml`），再安装锁定依赖与两个 `+dcu` wheel（完整离线安装流程详见 [S7_DCU.md](S7_DCU.md)）：

~~~bash
cd /path/to/alchemi-hygon
"$BUILD_PY" scripts/build_dcu_wheels.py /tmp/alchemi-dcu-dist
UV_CACHE_DIR=/data/envs/uv-cache uv venv --python 3.12 .venv
# 离线模式可改用 --no-index -f <离线wheel目录>，联网镜像模式如下：
UV_CACHE_DIR=/data/envs/uv-cache \
  uv pip install \
  --python .venv/bin/python \
  --index-url https://mirrors.bfsu.edu.cn/pypi/web/simple \
  -r configs/hygon-dcu-213-lock.txt /tmp/alchemi-dcu-dist/*.whl
uv pip check --python .venv/bin/python
~~~

该命令会安装锁定的 MACE/e3nn/ASE/NumPy 2.x、本地 Torch 2.13 / Triton 3.7 wheel 以及 `nvalchemi-toolkit-ops==0.6.0+dcu`、`nvalchemi-toolkit==0.4.0+dcu`。新机器若本地 wheel 路径不同，不要直接修改并提交共享锁文件；应由管理员在
机器上提供同版本 wheel，或生成只留在机器上的私有 lock，并把差异记录在环境报告中。

输入规格与历史 DTK 26.04 锁文件（`configs/hygon-reference.in`、`configs/hygon-reference-lock.txt`）保留用于历史回退。`packages/framework/uv.lock` 与
`packages/ops/uv.lock` 是各自上游包的解析锁，不替代 Hygon 环境锁。

### 开发工具

锁文件刻意保持较小，未承诺包含完整 upstream dev group。需要 lint、pre-commit
或 coverage 时按当前网络和权限单独安装，并把实际版本写入报告：

~~~bash
UV_CACHE_DIR=/data/envs/uv-cache \
  uv pip install --python .venv/bin/python \
  --index-url https://mirrors.bfsu.edu.cn/pypi/web/simple \
  pre-commit ruff==0.11.13 pytest-timeout pytest-cov
~~~

不要运行 uv sync --all-extras。framework 的 cu12/cu13、MACE、UMA 等 extra 存在
互斥依赖，而且 CUDA extras 可能替换海光 Torch；本项目 DCU 环境不安装
nvidia-physicsnemo，也不把 Warp 当作 HCU 默认路径。

## 4. 加载环境

从项目根目录执行：

~~~bash
source scripts/activate_hygon_env.sh project
~~~

脚本会：

- bash 加载 `/opt/dtk-26.10/env.sh`，zsh 加载 `/opt/dtk-26.10/env.zsh`；
- 将 `/opt/openmpi/5.0.11/lib` 前置加入 `LD_LIBRARY_PATH`（Torch 2.13 加载 `libmpi.so.40` 所需）；
- 激活项目 `.venv`，设置 `ROCM_HOME=/opt/dtk-26.10`、`PYTORCH_ROCM_ARCH=gfx936` 及隔离的 HIP JIT 扩展缓存目录 `~/.cache/torch_extensions/dtk2610_torch213`；
- 设置 `HYGON_PROJECT_ROOT`、`HYGON_PYTHON_ENV`、`PYTHONPATH`（优先加载工作树 `packages/framework` 与 `packages/ops`）；
- 设置 UV/PIP 默认镜像和 `UV_CACHE_DIR`。

不要在 zsh 中手动 source 只适用于 bash 的 env.sh。GPU 可见性、线程数和超时由每条
探针/作业命令显式设置，不要把 HIP_VISIBLE_DEVICES 固定写进全局环境脚本。

### 复核旧基线与切换环境

在主仓库根目录执行。旧环境归档 `.venv.bak-dtk2604` 内的激活脚本和命令可能仍引用原 .venv 路径，不要直接激活。首次准备时指定本地旧版第三方 wheel 目录，可重复使用 -f。Torch 2.9 和 Triton 3.3 的本地路径由旧锁文件指定。

~~~bash
bash scripts/setup_hygon_legacy.sh --no-index -f "$LEGACY_WHEELS"
source scripts/activate_hygon_env.sh legacy
python -c 'import torch, nvalchemi; print(torch.__version__, nvalchemi.__file__)'
source scripts/activate_hygon_env.sh project
bash scripts/check_hygon_switch.sh
zsh scripts/check_hygon_switch.sh
~~~

`legacy` 使用 `artifacts/legacy-9ee1a1a` 的 detached 工作树与其目录内重新安装的 .venv。激活只改变当前 shell 环境，不切换主仓库分支或工作目录。需要运行旧版脚本时使用 `"$HYGON_PROJECT_ROOT"` 下的文件。项目与旧环境可通过主仓库的激活脚本往返切换，每次都要启动新的 Python 进程。

冻结依赖时可先执行 `bash scripts/freeze_hygon_env.sh project /tmp/hygon-project.lock`。输出位置支持绝对路径或主仓库相对路径。仅冻结第三方依赖，两个本地项目包单独构建。省略输出参数将更新该模式的共享锁文件。

exploration 模式只用于复现更早的历史探索环境：

~~~bash
source scripts/activate_hygon_env.sh exploration
~~~

它指向外部探索工程的旧 .venv，不是产品安装目标；不要在其中写入项目代码、冻结新依赖
或用它替代项目 .venv 的回归结果。

## 源码示例与安装包的边界

[项目示例](../examples/README.md)通过当前检出的 `packages/framework` 与 `packages/ops`
源码运行。新目录先按上文准备自己的 `.venv`，再激活项目环境；激活脚本不会自动创建环境。
不要把 dcu2 的 `.venv`、外部模型、数据路径或已编译的 HIP 缓存当成源码交付的一部分。

上游 `packages/framework/pyproject.toml` 的默认依赖包含 `nvidia-physicsnemo`，与本指南
精简 reference 环境不同。当前示例运行证据对应 reference 锁文件 + 源码 `PYTHONPATH`，
不等于通用 `pip install` 默认依赖组合已在 Hygon 验收。完整 `test_mace.py` 还会导入训练/
分布式模块，在此环境中因缺 `physicsnemo` 无法收集；真实模型示例的运行证据另行记录。

根目录 `examples/` 不在 framework/ops wheel 内，需要源码仓库或另行取得这些脚本。
2026-11-06 纯 Git 导出检查复用了已准备好的项目 Python 环境，未重建新机器环境。
同轮 wheel 构建尝试因 `build.__main__` 不可用而未完成，环境中 `hatchling` 也不可用；
它不替代历史构建结果，也不能作为本轮安装包交付成功的证据。
后续 2026-11-07 已在独立构建环境补验 wheel/sdist，并在新 reference 环境运行九个示例；
网络离线准备、默认依赖检查缺口和实际验收范围见[交付检查报告](../reports/reference-delivery-check-2026-11-07.md)。

## 外部模型和结构输入

真实模型示例可依赖外部 checkpoint 和结构文件。使用时通过具体脚本的命令行或配置
传入路径；校验模型类型、dtype、元素覆盖和输入格式，并记录模型/结构的来源与哈希。
模型和数据不随项目环境自动提供；实际示例以其使用说明和验证结果为准。

以下是 dcu2 于 2026-11-06 只读核对的示例路径，其他机器需要替换：

| 用途 | dcu2 示例路径 | 备注 |
|---|---|---|
| MACE-OFF23 small checkpoint | `/home/wangleping/.cache/mace/MACE-OFF23_small.model` | SHA-256 `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` |
| MACE-MPA-0 medium checkpoint | `/home/wangleping/.cache/mace/mace-mpa-0-medium.model` | SHA-256 `75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638`；与历史变胞 FIRE2 报告一致 |
| 分子晶体结构预测批量结构 | `/data/csp_data/perf_46`、`/data/csp_data/perf_v2_sorted/perf_v2_92` | CIF；只读抽查了 46 / 92 原子各一个周期结构 |
| 锂钠化合物 | `/data/csp_data/catl_data/li_mp_data` | CIF；历史三样本的文件哈希与验收报告一致 |

同机 `/home/wangleping/mace-mpa-0-medium.model` 的哈希与上表 MPA-0 一致。
路径和文件存在不表示新环境的加载、数值或所有输入已验收；文件可能变化，
运行前应按任务重新核对。合作使用和分发时按数据/模型来源确认使用条件。

## 5. 三步验证

### 5.1 先确认 Torch、设备和梯度

CPU 验证不需要设备节点：

~~~bash
source scripts/activate_hygon_env.sh project
PYTHONPATH=packages/framework:packages/ops \
  .venv/bin/python -u probes/torch_probe.py --device cpu
~~~

HCU 验证必须在 /dev/kfd、/dev/dri 可见的主机权限终端执行：

~~~bash
source scripts/activate_hygon_env.sh project
HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 timeout 60 \
  .venv/bin/python -u probes/torch_probe.py --device cuda
~~~

HIP 版 PyTorch 仍使用 torch.cuda 命名空间，因此不要仅根据字符串 cuda 判断 NVIDIA。
应同时检查 torch.version.hip、torch.cuda.is_available() 和设备名称。受限容器中出现
No HIP GPUs are available 通常只说明设备节点没有映射，不足以推断 DTK 或 HCU 不可用。

### 5.2 运行最小 reference 回归

两个包都包含顶层 `test` 包名，不能在同一个 `pytest` 进程中混跑，避免
`ImportPathMismatchError`。同时 Framework 0.4.0 的 Torch 存储测试需在 `storage_backend("torch_reference")` 上下文中执行。项目脚本已封装上述要求：

~~~bash
source scripts/activate_hygon_env.sh project
.venv/bin/python -I scripts/check_dcu_install.py
HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= bash scripts/check_cpu_reference.sh
# 仅在确认单张空闲 HCU 后执行：
HIP_VISIBLE_DEVICES=4 bash scripts/check_hcu_reference_smoke.sh
~~~

测试通过只说明对应 reference 与注册能力切片通过，不代表完整上游测试、未登记的
Triton/HIP 路径或 DomainParallel 已通过。

### 5.3 检查真实模型（可选）

真实 MACE 探针需要管理员或用户提供可信的本地 checkpoint 和数据，不从脚本中自动下载：

~~~bash
source scripts/activate_hygon_env.sh project
PYTHONPATH=packages/framework:packages/ops \
  HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 timeout 120 \
  .venv/bin/python -u probes/mace_probe.py \
  --device cuda \
  --checkpoint /path/to/MACE-OFF23_small.model
~~~

checkpoint 路径必须是真实文件。报告中记录路径的脱敏标识或 SHA256，不要提交模型、数据、
token 或完整环境变量。当前已验证的本地模型和 HCU 结果见 `docs/STATUS.md` 与
[`reports/README.md`](../reports/README.md)。

## 6. HCU 作业注意事项

- 先用 hy-smi 或管理员提供的作业工具查看资源；共享服务器上不要自行占满所有卡、杀掉
  他人任务或启动无时间上限的 benchmark。
- 探针使用 HIP_VISIBLE_DEVICES=<id> 限定卡号，使用 timeout，并设置合理的
  OMP_NUM_THREADS；双卡探针只有在明确获得两张空闲卡后运行。
- HCU 结果必须写明 DTK 入口、设备型号、架构、可见卡、dtype、随机种子、warmup/同步方式、
  退出码以及是否存在共享负载。
- 原始日志写入被忽略的 artifacts/；可审查、脱敏的结论写入 reports/。不要把大轨迹、
  checkpoint 或机器私有路径加入 Git。

## 7. 常见失败处理

| 现象 | 首先检查 | 处理 |
|---|---|---|
| DTK environment not found | 当前 shell、HYGON_DTK_ENV、DTK 文件路径 | 选择正确的 bash/zsh 入口；不要切换系统 DTK |
| Python environment not found | .venv/bin/activate | 按第 3 节创建环境；不要覆盖已有环境 |
| Torch 变成 CUDA/PyPI 版本 | python -c 'import torch; print(torch.__version__, torch.version.hip)'、uv pip freeze | 停止回归，恢复/重建隔离环境并记录；不要继续用错误环境产证据 |
| No HIP GPUs are available | /dev/kfd、/dev/dri、是否在受限沙箱 | 换设备节点可见的主机作业环境；CPU/reference 可继续 |
| No module named warp | 是否显式请求 Warp、是否误导入 NVIDIA-only 模块 | reference 路径按需导入；不要为通过 HCU smoke 强行安装 CUDA Warp |
| ImportPathMismatchError | 是否同时收集 framework/ops 两个 test 树 | 分两个 pytest 进程执行 |
| mirror 403/超时 | UV_INDEX_URL、缓存和网络策略 | 使用项目脚本指定的镜像；把例外写入报告，不改全局配置 |

## 8. 交接记录

部署完成后至少保留以下信息：

~~~text
主机/作业环境：
DTK 与设备：
Python/Torch/Triton 版本：
环境创建/同步命令：
wheel 来源与 SHA256：
探针命令与退出码：
pytest 命令与结果：
未安装或未验证的依赖：
~~~

环境变更影响支持范围时同步 docs/ENVIRONMENT.md、docs/STATUS.md 和对应
FEATURE_COMPATIBILITY.yaml 条目。不要只在聊天中保留关键环境事实。
