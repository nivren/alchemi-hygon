# S7 DCU 候选验证

## S7.1 独立安装

2026-12-28，在 2f3d882 上按[安装步骤](../docs/S7_DCU.md)新增构建入口。正常构建与 DCU 构建的 Ops 241、Framework 334 个包文件逐个比对，目录一致，包内仅版本字符串不同，LICENSE 均保留。构建脚本遇到版本或依赖行变化会停止，需要再次审查上游。

在本机新建 CPython 3.12.13 环境。离线解析使用已有 wheelhouse、third-party-wheels 和补齐的 click、matscipy、numpy、plotext 本地 wheel。全依赖安装和 uv pip check 退出 0，共 80 个包。两个 +dcu 包都从新环境导入，未安装 Warp 和 PhysicsNeMo。CPU 与 BW1000 单卡各六个参考探针退出 0，HIP Torch 2.13、DTK 26.10。日志在主工作树 artifacts/upstream-sync-2026-12/s7。未验证新宿主机、默认 NVIDIA 执行、JAX、完整训练及多卡。
