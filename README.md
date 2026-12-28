# GB300 NVL72 整柜验收自动化测试套件

面向 **NVIDIA GB300 NVL72 液冷整机柜** 的生产级、离线可用验收测试套件。所有默认参数严格按 GB300 NVL72 整柜硬件规格设定，覆盖从到货环境清点、单部件极限性能、全互联集合通信、外部网络、本地存储、功耗散热到长时烤机与重启恢复的完整验收闭环。

- **适用硬件默认规格**：
  - 18 台计算托盘（每托盘 2 颗 72 核 Grace CPU = 144 核、约 960 GB LPDDR5X 主存、64 KiB 页内核、4 张 288 GB HBM3e Blackwell Ultra GPU、4 张 ConnectX-8 800 Gb/s SuperNIC、1 张 BlueField-3 B3240 2×200 Gb/s、2 块 3.84 TB Gen5×4 E1.S 数据盘、1 块 1.92 TB Gen5×4 M.2 系统盘）
  - 9 台 NVLink Switch 托盘（18 颗第 5 代 NVSwitch ASIC，全柜 72 卡 5,112 有向对全互联，1,296 条 50 GB/s NVLink 端点）
- **零外部脚本依赖**：主控调度与解析仅依赖 **Python 3.10+ 标准库、Bash、OpenSSH 与 GNU coreutils**，**不依赖 `jq`** 或联网环境。
- **容错与优雅降级**：对未安装、无权限或当前环境不支持的单项自动标记 `SKIP` 并在报告 `[SKIP 汇总]` 明确列出原因，绝不阻断后续模块执行。

---

## 目录结构

```text
.
├── 00_run_env.sh             # 环境、硬件清点、固件/软件一致性与 Fabric/IMEX 基线
├── 01_run_gpu.sh             # GPU 体检(DCGM L1/L4)、fp64emu2、BF16/FP8/FP4 3轮中位数、HBM、C2C、72卡 HPL-MxP
├── 02_run_comm_nvlink.sh     # 4卡 P2P、72卡全对 mnnvbandwidth、NCCL(1G-16G)、NVSHMEM、NVLoom 5套件
├── 03_run_power.sh           # 单托盘 targeted_power + 整柜同步峰值 mnubergemm + 1Hz dmon/CPU温度/BMC/PDU/CDU
├── 04_run_burnin_12h.sh      # 12h/24h 整柜综合长稳烤机 + 掉卡/ECC/AER/NVLink误码差分 + 烤机后复验 + NVDebug 归档
├── 05_run_cpu.sh             # 分 Socket 单核 FP64 FMA、全核 stress-ng matrixprod、EDAC/RAS 监控
├── 06_run_memory.sh          # 整机及分 Socket 本地/跨路 STREAM Triad、stress-ng 65% VM 校验、EDAC UE
├── 07_run_storage.sh         # 逐盘容量、PCIe Gen5 x4 协商速率、SMART、fio 1M QD32 顺序读 & 4K QD64 随机读（数据盘可选写校验）
├── 08_run_network.sh         # 逐口协商速率、测前/测后 FEC/掉链计数、CX-8 GPUDirect RDMA 吞吐/8B延迟 & BF3 TCP 双向压测
├── 09_run_recovery.sh        # 授权重启后核对 boot_id 变化、72卡 UUID 一致性、Fabric/IMEX 恢复
├── common.sh                 # 环境变量入口（HOSTS_FILE / SSH_USER / HPC_BENCH_DIR / LOG_BASE 等）
├── acceptance.py             # 主控并发调度、超时/中断保护、结构化指标导出与整柜打包
├── checks.py                 # 离线保守判据（兼容 DCGM 4.7/4.8、Blackwell R580+ XML、NVLink 5 误码、AER/Xid/RAS）
├── modules.py                # GPU 与 MNNVL 通信模块实现
├── extras.py                 # 环境、CPU/内存、存储、网络与恢复模块实现
├── power.py                  # 1Hz dmon、CPU 温度与 HTTPS Redfish/CDU 外部遥测
├── tools/
│   ├── cpu_fma_fp64.c        # 零依赖单核 FP64 SIMD FMA 基准（自动编译）
│   └── gpu_gemm_bench.py     # 可选稠密 GEMM 基准脚本（无 cutlass_profiler 时的回退）
├── hosts.txt.example         # 18 托盘主机清单模板
├── site.example.json         # 现场参数与阈值配置模板（全 GB300 默认值）
├── test_acceptance.py        # 离线单元测试套件
└── GB300测试手册.md           # 现场详细操作与判据说明
```

---

## 离线软件与镜像准备清单（测试前提前下载）

被测 GB300 机柜通常处于**无外网离线机房**，建议按 **“宿主机核心驱动/服务 + 容器镜像或离线裸机包”** 方式提前准备：

> **镜像 vs 裸机选型建议**：
> - **驱动、CUDA、DCGM（含 multinode）、DOCA-OFED、Open MPI、NVOS** 属于内核或系统级组件，必须裸机安装并在 18 个托盘严格对齐版本。
> - **HPC-Benchmarks（26.11+）**：若现场支持容器（Docker / Enroot + Pyxis），提前导出 `nvcr.io/nvidia/hpc-benchmarks:26.11` 的 `linux/arm64` 镜像包最省心（已内置 CUDA 13、HPC-X、NCCL、NVSHMEM、HPL-MxP、GEMM）；若现场习惯裸机直接跑，则提前下载官方 ARM64 离线仓库包 `nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb`（约 1.85 GB）。
> - **CPU/内存/存储/网络工具**（`fio`、`stress-ng`、`iperf3`、`nvme-cli`、`ipmitool`、`numactl`、`stream` 等）：建议打包成 ARM64 本地 APT 缓存，或制作一份轻量 `ubuntu:24.04` 工具镜像带入机房。

| 类别 | 软件 / 镜像名称 | 推荐版本（GB300 ARM64） | 对应模块 | 获取方式 / 离线包名 |
|---|---|---|---|---|
| 操作系统 | Ubuntu Server / DGX OS | Ubuntu 24.04 LTS（64 KiB 页 HWE 内核，`arm64`） | 全部 | 交付方预装 / Ubuntu 24.04 ARM64 ISO |
| GPU 驱动 & IMEX | NVIDIA Datacenter Driver + `nvidia-imex` | R580+（推荐 ≥ `580.167.08`，`arm64-sbsa`，18 托盘严格一致） | 00–04, 09 | NVIDIA Datacenter Driver 离线包 |
| 交换机系统 | NVSwitch OS (NVOS) | ≥ `25.02.4354`（与 GPU 驱动对齐） | 00, 02, 09 | 交付方预装 / NVIDIA 企业支持门户 |
| CUDA 工具链 | CUDA Toolkit | ≥ `13.0.2`（推荐 13.3+，`arm64-sbsa`） | 00–04 | `cuda-keyring_1.1-1_all.deb` + CUDA 13 local repo |
| 核心诊断引擎 | NVIDIA DCGM + 多节点插件 | ≥ `4.7`（推荐 `4.8.0+`，须装 `datacenter-gpu-manager-4-cuda13` 与 `...-multinode-cuda13`） | 00–04, 09 | CUDA ARM64 APT 源或镜像 `nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04`（`linux/arm64`） |
| 性能基准套件 | NVIDIA HPC-Benchmarks | ≥ `26.11`（CUDA 13 + SM103 Ozaki-II 优化） | 01, 02 | 裸机：`nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb`（1.85 GB）<br>容器：`nvcr.io/nvidia/hpc-benchmarks:26.11`（`linux/arm64`，8.17 GB） |
| 带宽基准 | NVIDIA `nvbandwidth` | ≥ `0.10.0`（支持 `--format json`，推荐 `v1.0.0`） | 01, 02 | DCGM 4.8 已内置或源码编译 `github.com/NVIDIA/nvbandwidth` |
| AI 稠密算力 | CUTLASS Profiler（SM103） | CUTLASS 3.x / 4.x（含 SM103 BF16/FP8/FP4 内核） | 01 | 源码编译 `cutlass_profiler`；未提供时自动回退至 `tools/gpu_gemm_bench.py`（若含 PyTorch）或标记 `SKIP` |
| 网卡驱动与 RDMA | NVIDIA DOCA-Host / DOCA-OFED + GDRCopy | DOCA ≥ `3.2.1 LTS`（推荐 3.6.1），GDRCopy ≥ `2.5`（最新 `v2.7`） | 00, 02, 08 | NVIDIA DOCA ARM64 离线包（含 `perftest`/`ib_write_bw`/`mlxfwmanager`/`rdma`） |
| MPI 运行时 | Open MPI | ≥ `4.1.1`（推荐 4.1.6 / 5.0.x，18 托盘路径一致） | 01–04 | `openmpi-bin` 或 HPC-Benchmarks 内置 HPC-X |
| 诊断打包 | NVIDIA NVDebug | ≥ `2.2.0` / `2.3.0`（`linux-sbsa`） | 04（可选） | `github.com/NVIDIA/open-nvdebug`（Python 3.12 或编译原生二进制） |
| 主机与存储工具 | `stress-ng`、`fio`、`iperf3`、`nvme-cli`、`ipmitool`、`numactl`、`ethtool`、`pciutils`、`gcc`、`STREAM` | Ubuntu 24.04 官方源（`fio 3.36+`、`stress-ng 0.17+`、`iperf3 3.16+`） | 00, 03–08 | 离线 APT 包组；`STREAM` 源码 `github.com/jeffhammond/STREAM`（编译 `-O3 -fopenmp -DSTREAM_ARRAY_SIZE=200000000`） |
| 可选功能校验 | NVIDIA CUDA Samples | `v13.5`（`deviceQuery`、`bandwidthTest`、`p2pBandwidthLatencyTest`） | 01（可选） | `github.com/NVIDIA/cuda-samples` |

---

## 快速开始（主控托盘部署）

### 1. 部署脚本与配置

```bash
cd /opt/gb300_accept
chmod +x ./*.sh tools/*.py
cp -n hosts.txt.example hosts.txt
cp -n site.example.json site.json
```

编辑 `hosts.txt`，填入 18 个计算托盘管理网 IP 或主机名（每行 1 个，含主控自身），并配置主控到全部 18 台托盘的免密 SSH（建议在各托盘 `/etc/ssh/sshd_config` 配置 `MaxSessions 550` 与 `MaxStartups 10:30:100`）。

### 2. 运行离线自检与环境基线

```bash
python3 -B -m unittest -v
bash ./00_run_env.sh
```

查看 `reports/gb300_00_env_<时间戳>.txt` 以及托盘日志里的 `dependencies.log`，确认软硬件版本对齐且所需工具就位。

### 3. 按顺序执行验收测试

推荐先完成功能与极限性能测试，再进行长时间综合烤机与重启恢复验证：

```bash
# 1) 功能与极限性能
bash ./01_run_gpu.sh            # DCGM L1/L4、fp64emu2、BF16/FP8/FP4、HBM、C2C、72卡 HPL-MxP
bash ./02_run_comm_nvlink.sh    # 4卡 P2P、72卡 mnnvbandwidth、NCCL(1G-16G)、NVSHMEM、NVLoom
bash ./05_run_cpu.sh            # 分 Socket 单核 FP64 FMA、全核 stress-ng、EDAC/RAS
bash ./06_run_memory.sh         # 整机/分 Socket 本地与跨路 STREAM Triad、65% 内存压测
bash ./07_run_storage.sh        # NVMe 容量、PCIe Gen5 x4、SMART、fio 读/随机读（及授权写校验）
bash ./08_run_network.sh        # CX-8 GPUDirect RDMA & BF3 TCP 双向压测 + FEC/掉链差分
bash ./03_run_power.sh 600      # 单托盘 targeted_power + 整柜同步峰值功耗（默认 600s）

# 2) 长时间整柜稳定烤机（建议在 tmux 内运行；默认 43200s=12h，24h 传 86400）
tmux new -s gb300_burnin
bash ./04_run_burnin_12h.sh 43200

# 3) 授权重启后核对恢复（脚本自身不执行重启）
bash ./09_run_recovery.sh
```

---

## 结果目录、日志分类与验收表映射

每次执行均在 `LOG_BASE`（默认 `/var/log/gb300_acceptance`）保留原始日志，并在 `REPORT_DIR`（默认 `./reports`）生成 5 份交付产物：

| 文件 | 用途 |
|---|---|
| `gb300_<模块>_<时间戳>.txt` | 人工首看初筛报告：总判定、各状态计数、**`[SKIP 汇总]`** 及全部异常/关键指标明细 |
| `gb300_<模块>_<时间戳>.csv` | 逐托盘、逐检查项的结构化明细（状态、退出码、耗时、证据文件名） |
| `gb300_<模块>_<时间戳>_metrics.csv` | **验收清单直接填表数据**：按验收表分项整理的逐卡/逐 CPU/逐盘/逐端口与整柜实测数值 |
| `gb300_<模块>_<时间戳>.json` | 完整结构化元数据与基线快照（供 `09_run_recovery.sh` 与跨批次比对使用） |
| `gb300_<模块>_<时间戳>.tar.gz` | 整柜归档包，内含 `mut_headnode/` 整柜日志与 `trays/<host>_<模块>.tar.gz` 逐托盘原始日志与独立 `.stderr` |

### 指标分类映射（`checklist_metrics.csv` → 验收分项）

- `01_rack_joint`（整柜联测）：72 卡 Fabric、18 IMEX、`mnnvbandwidth` 全对均值、HPL-MxP 残差与算力
- `03_gpu_health`（GPU 健康）：逐卡 UUID、可见 MiB、有效链路数、Volatile/Aggregate UE、行重映射状态
- `04_comm_interconnect`（通信互联）：逐卡 H2D/D2H、P2P 有效对端、`min / P5 / mean` GB/s、NVLink 误码增量
- `05_power_burnin`（供电与长稳）：单卡/整柜功率、GPU/HBM/CPU 最高温度、掉卡数、PCIe AER、外部 PDU/CDU 遥测
- `06_gpu_compute`（GPU 算力）：逐卡 `fp64emu2`、BF16/FP8/FP4 三轮中位数 TFLOP/s、HBM GB/s & TB/s、0.95 慢卡核查
- `07_collective_nccl`（集合通信）：`AllReduce / AllGather / ReduceScatter / AlltoAll` 在 `1G / 2G / 4G / 8G / 16G` 的 `oop_busbw`、`ip_busbw`、`time_us` 与 `#wrong`
- `08_external_network`（外部网络）：CX-8 GPUDirect RDMA（吞吐及 8B 延迟）与 BF3 TCP 正反向吞吐、协商速率、FEC 与掉链增量
- `09_cpu_memory`（CPU 与内存）：分 Socket 单核 FP64 FMA Gop/s、本地/跨路 STREAM Triad GB/s、`stress-ng`、EDAC UE 增量
- `10_storage`（存储）：逐盘十进制 TB、PCIe Gen5×4 协商速率/通道、SMART 异常标记、顺序读(1M QD32)与随机读(4K QD64)

更多现场参数（PDU/CDU Redfish `meters`、RoCE `gid_index`、GPUDirect `use_cuda`、只读/可写 `fio_dirs` 等）请参阅 [GB300测试手册.md](GB300测试手册.md)。
