# S9.6 独立 L-BFGS 晶体弛豫

海光 BW1000 和 gxn75 H100 从原始 CIF 直接启动单个优化器。两端定胞 32/32、变胞三例 3/3、含锂变胞 64/64 达到各自物理阈值。定胞 FP32 的部分末态构型差异较大。含锂批次在海光补位后跨进程恢复，全部来源按原计划入批和退出。

同端两次重复、四组跨端配对、同力重放与单点复算见[定胞差异定位](s96-replay.md)。该实验补录了第一次更新前的力。

## 范围与输入

本地产品基线 `b6acf07`，两包从项目源码导入，显式选择 `torch_reference`。gxn75 从 alchemi-app 的环境导入 clean-main，Framework `cae2dc0`、Ops `88700b5`，两库工作树干净，沿用上游默认 Warp。应用目录有原有本地改动。本轮直接构造优化器和 MACEWrapper，两侧采用普通 e3nn。每次远端运行前检查利用率、显存和计算进程，绑定空闲卡 UUID，远端限时 290 秒并保留 3 秒强制退出余量。完整运行均在 1 分钟内结束。首次上游尝试因本地模型路径被加载器当作 URL 解析而中止，随后改为两端同用本地权重加载。

[运行探针](../probes/lbfgs_direct.py)使用 history_size 6、maxstep 0.1 Å、skin 0。定胞使用 S8 M1 的 MACE-OFF23 small FP32，核对 32 份 CIF 及模型摘要。变胞使用 MACE-MPA-0 medium FP64，晶胞对齐，容量 16 的批次按来源 ID 核对。两端检查每个 CIF 的 SHA256、原子数、精度、更新上限和模型 SHA256。定胞与变胞权重摘要分别为 `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` 和 `75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638`。

每次更新后检查最大原子力范数 < 0.01 eV/Å。变胞还要求同一构型最大绝对应力分量 ≤ 0.1 GPa。每个来源首次达到阈值即退出。补位体系首次单独计算力，迭代号保持 −1。整个批次第一次 step 内先计算初始力，再执行一次更新，所以日志 initial 对首批保存的是第一次更新后的构型。补位体系的 initial 是首轮补力构型。应力记录取最大绝对分量。

## 双端结果

| 数据和精度 | 海光收敛 | H100 收敛 | 有效更新总数 海光 / H100 | 模型前向次数 海光 / H100 | 循环秒 海光 / H100 |
|---|---:|---:|---:|---:|---:|
| [定胞 32 × 92 原子 FP32](s96-direct-fixed.csv) | 32/32 | 32/32 | 13546 / 13488 | 789 / 835 | 99.85 / 35.29 |
| [变胞三晶体 FP64](s96-direct-trio.csv) | 3/3 | 3/3 | 13 / 13 | 9 / 9 | 27.25 / 3.86 |
| [变胞 64 个含锂体系 FP64](s96-direct-li64.csv) | 64/64 | 64/64 | 1168 / 1191 | 283 / 298 | 42.29 / 16.12 |

循环墙钟含首步、补位、同步和逐体系核验，模型加载和写 JSON 在计时外。工作量随收敛改变。海光定胞和含锂两次运行的峰值张量分配分别为 2233.9 和 3504.5 MiB，H100 为 2238.2 和 3507.5 MiB。

- 定胞两端末态最大力分别为 0.0099702、0.0099801 eV/Å。首个记录的最大力分量差为 2.03e-4 eV/Å。末态单原子能量差的中位数为 0.170 meV，最大为 7.728 meV。清单索引 3 的最大原子位置差为 2.28 Å（按原索引直接相减），两端分别更新 507 和 723 步。两次海光同卡预热后短跑在第 32 步的最大坐标分量差也达到 0.0133 Å。
- 取末态能量差最大的 3、7、18 号体系，用相同权重转 FP64、三体系独立组批复核。两端 3/3 达标，首个记录最大力分量差为 2.31e-12 eV/Å，末态最大能量差为 3.047 meV/原子。精度和批组成同时改变，差异原因待查。收敛判据只约束局部物理量，跨设备末态结构一致性仍待验证。[诊断结果](s96-direct-diag.csv)
- 三晶体两端均分别更新 2、8、3 次。末态位置和晶胞分量最大差分别为 1.16e-12 Å 和 4.62e-14 Å。含锂 64 例两端的首份同来源记录最大力分量差为 9.43e-13 eV/Å，最大应力指标差为 4.45e-13 GPa。海光和 H100 的末态最大应力指标分别为 0.0995081、0.0994752 GPa 以下。4 个 ID 的更新数不同，最大相差 15 步，末态能量最大差 0.0110 meV/原子。

## 补位和跨进程恢复

另在海光从头跑 64 例，在第 4 轮 refill 后保存活跃批次、采样器、优化器历史、补力标志和已退出清单，原进程继续到结束。下一进程加载该文件并重建相同模型和 Hook。第 5 轮有 2 个待补力体系，迭代号均为 −1。恢复后首次评估与连续分支的能量、力范数和应力指标逐分量最大差为 5.22e-14（各自单位）。两条轨迹前 112 轮批次来源完全一致，所有 48 次补位的轮次和 ID 一致，最后一次在第 41 轮。64 个来源各自退出一次。

连续与恢复各 64/64 收敛。来源 0、21、22 的更新次数分别为 341/310、76/79、76/79。前四轮直接沿用检查点记录，恢复进程另评估模型 306 次。独立的海光重复运行也出现更新数差异。恢复仅覆盖探针同版本、同设备可信本地文件，依赖私有初始化标志和完整采样器对象。该测试未建立通用检查点接口或长轨迹逐位复现保证。[连续与恢复逐 ID 对照](s96-direct-resume.csv)

连续分支第 100–341 轮的 Torch 已分配显存为 140.79–140.82 MiB，采样点为每步结束后，缓存池在第 100 和 341 轮均为 9330 MiB。后段主要是单个长尾晶体。长期满载补位的显存趋势仍待更长的独立作业验证。

## 固定工作量计时

定胞相同 32 × 92 原子、同一精度和预算，首轮后同进程重建批次和优化器再运行两次。每次 32 步，均保持全批 32 个体系，共 1024 次体系更新、33 次模型调用。短跑均在预算退出。同步步进只包含 dynamics.step，含模型、邻居、优化器和调度。每步两端都同步，额外的 Python 循环核对和汇总计入墙钟。

| 计时范围 | 海光 BW1000 | gxn75 H100 | 海光耗时 / H100 耗时 |
|---|---:|---:|---:|
| 首轮循环，含首次模型执行与按需编译 | 32.169 s | 3.579 s | 8.99 |
| 预热后两次循环 | 4.629、4.607 s | 1.122、1.018 s | 均值比 4.32 |
| 预热后两次同步步进总和 | 4.576、4.559 s | 1.093、0.989 s | 均值比 4.39 |

计时限本次普通 e3nn、单卡、定胞批量与固定步数。未单独计量编译和调优时间，优化器自身耗时占比需另做分项测量。

## 复跑

在项目根目录激活项目环境，先只读确认空闲的单卡。定胞清单来自结果 CSV，含锂清单复用 S7。两侧分别准备相同的 CIF 和本地权重。远端用 `ssh -p 34322 gxn75`，在 `~/codes/alchemi-app` 运行，设置 `PYTHONPATH=.`，使用其 `.venv/bin/python`，按每轮巡检结果绑定一张空闲卡的 UUID，并增加 `--upstream`。每次用 `timeout -k 3 290` 包住整个远端测试进程。无空闲卡即跳过本窗口。

```bash
source scripts/activate_hygon_env.sh project
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p artifacts
out=$(mktemp -d artifacts/s96-direct.XXXXXXXX)
cut -d, -f2 reports/s96-direct-fixed.csv | tail -n +2 > "$out/fixed.txt"
sed -n '4p;8p;19p' "$out/fixed.txt" > "$out/diag.txt"
fixed=/data/csp_data/perf_v2_sorted/perf_v2_92
lithium=/data/csp_data/catl_data/li_mp_data
p=probes/lbfgs_direct.py
# 在当前 shell 中将 HIP_VISIBLE_DEVICES 设为刚确认空闲的一张卡
timeout 255 python "$p" --root "$fixed" --list "$out/fixed.txt" --steps 2000 --output "$out/hy.json"
timeout 165 python "$p" --root "$fixed" --list "$out/fixed.txt" --steps 32 --repeat 3 --output "$out/hyshort.json"
timeout 225 python "$p" --root "$fixed" --list "$out/diag.txt" --double --steps 1400 --output "$out/hydiag.json"
timeout 160 python "$p" --variable --root "$lithium" --repeat 3 --output "$out/hycell3.json"
common=(--variable --root "$lithium" --list probes/upstream_s7_li64.txt --batch-size 16 --steps 500)
timeout 195 python "$p" "${common[@]}" --output "$out/hyd64.json"
timeout 174 python "$p" "${common[@]}" --save-at 4 --output "$out/live.json"
timeout 165 python "$p" "${common[@]}" --resume "$out/live.pt" --output "$out/restart.json"
python probes/check_lbfgs_direct.py "$out/live.json" "$out/restart.json"
```

两端汇总时将远端 JSON 复制到本地，执行 `python3 probes/check_lbfgs_direct.py local.json upstream.json --csv paired.csv`。原始记录位于本机 `artifacts/s96/direct/`，定胞为 hy、nv2，三晶体为 hycell3、nvcell，含锂组为 hyd64、nv64，短跑和诊断分别以 short、diag 结尾。离线工具核对 CIF 和权重摘要，检查批次身份、力阈值、退出步和有效更新数。CPU 兼容测试覆盖定胞和变胞两文件，33 项通过，11 项依赖设备的用例跳过。
