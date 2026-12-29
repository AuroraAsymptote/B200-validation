# GB300 NVL72 整柜验收自动化测试套件

面向 **NVIDIA GB300 NVL72 液冷整机柜** 的生产级、离线可用验收自动化测试套件。所有默认参数严格依据 GB300 NVL72 整柜硬件规格设定，完整覆盖从到货环境与固件清点、单部件极限性能、72 卡全互联集合通信、外部高速网络、本地 Gen5 NVMe 存储、峰值功耗散热到 12h/24h 长稳烤机与重启恢复的端到端验收闭环。

- **适用硬件默认规格**：
  - **18 台计算托盘**：每托盘 2 颗 72 核 Grace CPU（144 核）、约 960 GB LPDDR5X 主存、64 KiB 页内核、4 张 288 GB HBM3e Blackwell Ultra GPU、4 张 ConnectX-8 800 Gb/s SuperNIC、1 张 BlueField-3 B3240 2×200 Gb/s DPU、2 块 3.84 TB Gen5×4 E1.S 数据盘、1 块 1.92 TB Gen5×4 M.2 系统盘。
  - **9 台 NVLink Switch 托盘**：18 颗第 5 代 NVSwitch ASIC，全柜 72 卡同一 Fabric 域、5,112 个有向对全互联、1,296 个 50 GB/s GPU 侧 NVLink 端点。
- **零第三方脚本依赖**：主控调度、环境预检与判据解析仅使用 **Python 3.10+ 标准库、Bash、OpenSSH 与 GNU coreutils**，**不依赖 `jq`** 或外网连接。
- **统一总入口与容错机制**：提供根目录总控入口 `./run_gb300.sh`（支持**终端交互式菜单**与**命令行参数直跑**，内置环境与离线包齐套性检测）；对未安装、未授权或当前环境不支持的单项自动标记 `SKIP` 并在报告 `[SKIP 汇总]` 明确列出，绝不阻断后续测试。

---

## 目录结构

```text
.
├── run_gb300.sh                     # 总入口脚本（终端交互菜单 / 环境与离线包检测 / 全套或单项运行）
├── README.md                        # 项目总览、离线下载直链与快速使用指南
├── configs/                         # 配置文件与模板目录
│   ├── hosts.txt.example            # 18 台计算托盘管理 IP/主机名清单模板
│   └── site.example.json            # GB300 NVL72 默认规格、阈值与可选外部仪表配置模板
├── scripts/                         # 分项测试入口与离线准备脚本
│   ├── common.sh                    # 公共环境变量、路径解析与运行锁入口
│   ├── check_env.sh                 # 环境、18 托盘工具链与离线下载包齐套性预检
│   ├── download_offline_deps.sh     # 联网准备机一键下载 GB300 ARM64 离线依赖/镜像/源码
│   ├── 00_run_env.sh                # 00 环境、清点、BIOS/VBIOS/网卡固件一致性与 Fabric/IMEX 基线
│   ├── 01_run_gpu.sh                # 01 DCGM L1/L4、fp64emu2、BF16/FP8/FP4、HBM/STREAM、C2C、单机/72卡 HPL-MxP
│   ├── 02_run_comm_nvlink.sh        # 02 4卡 P2P、72卡全对 mnnvbandwidth、NCCL(1G-16G)、NVSHMEM、NVLoom 5套件
│   ├── 03_run_power.sh              # 03 单托盘 targeted_power + 整柜同步峰值 mnubergemm + 1Hz dmon/PDU/CDU
│   ├── 04_run_burnin_12h.sh         # 04 12h/24h 整柜综合烤机 + 掉卡/ECC/AER/NVLink差分 + 烤机后复验 + NVDebug
│   ├── 05_run_cpu.sh                # 05 Grace CPU 分路单核 FP64 SIMD FMA、全核 stress-ng、EDAC/RAS
│   ├── 06_run_memory.sh             # 06 整机及分路本地/跨路 STREAM Triad、65% VM 校验、EDAC UE
│   ├── 07_run_storage.sh            # 07 NVMe 容量、PCIe Gen5x4 链路、SMART、只读/授权读写 fio
│   ├── 08_run_network.sh            # 08 网卡连通性预检、CX-8 GPUDirect RDMA 吞吐/8B延迟、BF3 TCP、FEC/掉链差分
│   └── 09_run_recovery.sh           # 09 授权整柜重启后核对 boot_id 变化、72卡 UUID 与 Fabric/IMEX 恢复
├── gb300/                           # Python 核心调度、预检与离线保守判据包
│   ├── acceptance.py                # 并发调度、超时/信号保护、分类归档与结构化指标导出
│   ├── checks.py                    # 离线判据（兼容 DCGM 4.7/4.8、Blackwell R580+ XML、NVLink 5、AER/Xid/RAS）
│   ├── modules.py                   # GPU 算力、HPL-MxP 与 MNNVL 集合通信模块
│   ├── extras.py                    # 环境清点、CPU/内存、存储、网络与恢复模块
│   ├── power.py                     # 1Hz dmon、CPU 温度与 HTTPS Redfish/CDU 遥测监控
│   └── preflight.py                 # 主控、托盘工具链与 offline_bundle 齐套性预检引擎
├── tools/                           # 内置零依赖/辅助微基准工具
│   ├── cpu_fma_fp64.c               # 单核 SIMD FP64 FMA 微基准源码（自动编译）
│   └── gpu_gemm_bench.py            # 可选稠密 GEMM 基准脚本（无 cutlass_profiler 时的回退）
├── tests/                           # 离线回归单元测试套件
│   └── test_acceptance.py
└── docs/                            # 详细操作与判据文档
    └── GB300测试手册.md
```

---

## 离线软件与镜像准备清单（附下载直链与一键下载脚本）

被测 GB300 机柜通常部署在**无外网隔离机房**。正式进场前，可在一台有外网的 Linux 准备机（`x86_64` 或 `arm64` 均可）执行仓库内置脚本一键下载所需离线包，再拷入主控托盘：

### 一键下载与齐套性校验

```bash
# 1. 在有外网的准备机一键下载 ARM64 离线 deb 仓库、开源基准源码与 Ubuntu 24.04 ARM64 工具包
bash scripts/download_offline_deps.sh --all

# 若现场支持容器（Docker / Enroot），可一并拉取并导出 NGC linux/arm64 镜像（约 10+ GB）：
bash scripts/download_offline_deps.sh --all-with-images

# 2. 核验 offline_bundle 目录是否齐全并校验 SHA256 哈希
./run_gb300.sh --check-bundle ./offline_bundle

# 3. 拷入离线 GB300 托盘后，可按需运行生成的离线安装辅助脚本：
sudo bash ./offline_bundle/install_on_gb300.sh
```

### 分项软件版本、下载链接与获取方式明细

| 类别 | 软件 / 镜像名称 | 推荐版本（GB300 ARM64） | 对应模块 | 官方下载链接 / 拉取命令 |
|---|---|---|---|---|
| 操作系统 | Ubuntu Server / DGX OS | Ubuntu 24.04 LTS（`arm64`，64 KiB 页 HWE 内核） | 全部 | [Ubuntu Server ARM64 下载](https://ubuntu.com/download/server/arm) / [NVIDIA 企业支持门户](https://enterprise-support.nvidia.com/s/) |
| GPU 驱动 & IMEX | NVIDIA Datacenter Driver + `nvidia-imex` | R580+（推荐 ≥ `580.167.08`，`arm64-sbsa`，18 托盘一致） | 00–04, 09 | [NVIDIA Datacenter Driver 下载](https://developer.nvidia.com/datacenter-driver-downloads) / [CUDA Ubuntu2404 SBSA 源](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/) |
| 交换托盘系统 | NVSwitch OS (NVOS) | ≥ `25.02.4354`（与计算托盘驱动对齐） | 00, 02, 09 | 整机交付方预装 / [NVIDIA 企业支持门户](https://enterprise-support.nvidia.com/s/) |
| CUDA 工具链 | CUDA Toolkit | ≥ `13.0.2`（推荐 13.3+，`arm64-sbsa`） | 00–04 | [CUDA 下载页](https://developer.nvidia.com/cuda-downloads) · Keyring 直链：[`cuda-keyring_1.1-1_all.deb`](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb) |
| 核心诊断引擎 | NVIDIA DCGM（含多节点插件） | ≥ `4.7`（推荐 `4.8.0+`；必装 `datacenter-gpu-manager-4-cuda13` 与 `...-multinode-cuda13`） | 00–04, 09 | [DCGM 安装指南](https://docs.nvidia.com/datacenter/dcgm/latest/installation.html)（位于上述 CUDA SBSA APT 源）<br>容器镜像：`docker pull --platform linux/arm64 nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04` |
| 性能基准套件 | NVIDIA HPC-Benchmarks | `26.11`（Arm SBSA + CUDA 13） | 01, 02, 04 | 裸机离线包直链（1.85 GB）：[`nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb`](https://developer.download.nvidia.com/compute/hpc-benchmarks/26.11/local_installers/nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb)（[MD5 校验文件](https://developer.download.nvidia.com/compute/hpc-benchmarks/26.11/local_installers/nvidia-hpc-benchmarks-26.11.md5sum.txt)）<br>容器镜像：`docker pull --platform linux/arm64 nvcr.io/nvidia/hpc-benchmarks:26.11` |
| 网卡与 RDMA | NVIDIA DOCA-Host / DOCA-OFED + `perftest` | DOCA ≥ `3.2.1 LTS`（推荐 `3.6.1`，含 `ib_write_bw`/`ib_write_lat`/`mlxfwmanager`） | 00, 02, 08 | [NVIDIA DOCA 下载页](https://developer.nvidia.com/doca-downloads) / [Mellanox Ubuntu2404 ARM64 源](https://linux.mellanox.com/public/repo/doca/latest/ubuntu24.04/arm64-sbsa/) |
| 显存/互联带宽 | NVIDIA `nvbandwidth` | ≥ `0.10.0`（推荐 `v1.0.0`，支持 `--format json`） | 01, 02 | DCGM 4.8 已内置；源码直链：[`nvbandwidth v1.0.0.tar.gz`](https://github.com/NVIDIA/nvbandwidth/archive/refs/tags/v1.0.0.tar.gz) |
| AI 稠密算力 | NVIDIA CUTLASS Profiler | CUTLASS 3.8+ / 4.x（编译 SM103 `cutlass_profiler`） | 01 | 源码直链：[`cutlass-main.tar.gz`](https://github.com/NVIDIA/cutlass/archive/refs/heads/main.tar.gz)（未安装时自动回退 `tools/gpu_gemm_bench.py` 或标记 `SKIP`） |
| 低延迟显存映射 | NVIDIA GDRCopy | ≥ `2.5`（最新 `v2.7`） | 01, 02, 08 | 源码直链：[`gdrcopy-v2.7.tar.gz`](https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v2.7.tar.gz)（亦随 DOCA 分发） |
| 全柜诊断归档 | NVIDIA Open-NVDebug | ≥ `2.2.0` / `2.3.0`（`linux-sbsa`） | 04（可选） | [open-nvdebug Releases](https://github.com/NVIDIA/open-nvdebug/releases) · 源码直链：[`nvdebug-v2.2.0-release.tar.gz`](https://github.com/NVIDIA/open-nvdebug/archive/refs/tags/nvdebug-v2.2.0-release.tar.gz) |
| 主存带宽基准 | OpenMP `STREAM` | 最新版（编译 `-O3 -fopenmp -DSTREAM_ARRAY_SIZE=200000000`） | 06 | 源码直链：[`STREAM-master.tar.gz`](https://github.com/jeffhammond/STREAM/archive/refs/heads/master.tar.gz) |
| 可选 CUDA 校验 | NVIDIA CUDA Samples | `v13.5`（`deviceQuery` / `bandwidthTest` / `p2pBandwidthLatencyTest`） | 01（可选） | 源码直链：[`cuda-samples-v13.5.tar.gz`](https://github.com/NVIDIA/cuda-samples/archive/refs/tags/v13.5.tar.gz) |
| 系统压测与巡检 | `fio`、`stress-ng`、`iperf3`、`nvme-cli`、`ipmitool`、`numactl`、`perftest`、`ethtool`、`pciutils`、`openmpi-bin`、`pdsh`、`tmux`、`gcc` | Ubuntu 24.04 ARM64 官方包（`fio 3.36+`、`stress-ng 0.17+`、`iperf3 3.16+`） | 00, 03–08 | 由 `scripts/download_offline_deps.sh --apt` 自动缓存至 `offline_bundle/apt_arm64/` |

---

## 快速开始（主控托盘部署与执行）

### 1. 初始化配置文件

```bash
cd /opt/gb300_accept
chmod +x run_gb300.sh scripts/*.sh tools/*.py
cp -n configs/hosts.txt.example configs/hosts.txt
cp -n configs/site.example.json configs/site.json
```

编辑 `configs/hosts.txt`，填入 18 台计算托盘管理网 IP 或主机名（每行 1 个，含主控自身），并配置主控到全部 18 台托盘的免密 SSH（建议各托盘 `/etc/ssh/sshd_config` 设置 `MaxSessions 550` 与 `MaxStartups 10:30:100`）。按现场实际情况在 `configs/site.json` 补充可选的 `fio_dirs`、`network`、`switches` / `nmx_url`、`meters`。

### 2. 环境与离线包齐套性预检

在正式发起负载前，随时运行预检确认 18 台托盘 SSH 连通性、驱动/固件/工具链与 10 大模块就绪度：

```bash
./run_gb300.sh --check          # 全面检测主控配置、离线包与 18 台托盘运行环境
./run_gb300.sh --unit-test      # 运行离线回归单元测试（不接触硬件）
```

### 3. 启动测试（支持终端交互菜单或命令行直跑）

#### 方式 A：终端交互式总控菜单（推荐人工现场操作）

```bash
./run_gb300.sh
```

在终端菜单中可直接按键选择：
- `c` / `b` / `u`：检测整柜环境与离线包、校验离线包 SHA256、运行单元测试；
- `a`：按推荐顺序一键运行全部**功能与极限性能**模块（`00 -> 01 -> 02 -> 05 -> 06 -> 07 -> 08 -> 03`）；
- `f`：一键运行**全套验收**（功能与极限性能 + `04` 长稳综合烤机，可交互指定烤机秒数）；
- `00`–`09`：输入单个或多个编号（如 `01` 或 `01 02 05`）灵活执行指定模块。

#### 方式 B：命令行非交互直跑（适合 `tmux` 后台守护或自动化）

```bash
# 1) 一键跑完所有功能与极限性能测试
./run_gb300.sh --all-perf

# 2) 按需单独或组合运行指定模块
./run_gb300.sh 00                   # 仅跑 00 环境与清点基线
./run_gb300.sh --run 01,02,05,06    # 依次运行指定模块组合

# 3) 在 tmux 中运行 12h（43200s）或 24h（86400s）整柜长稳综合烤机
tmux new -s gb300_burnin
./run_gb300.sh 04 43200

# 4) 经授权执行整柜重启后，核对恢复状态（脚本本身绝不触发重启）
./run_gb300.sh 09
```

---

## 结果目录分类与验收表映射

所有原始日志与交付报告均**按模块自动分门别类存放**，互不混杂：

- **原始日志目录**：`${LOG_BASE}/<模块名>/gb300_<模块>_<时间戳>/`（默认 `/var/log/gb300_acceptance/...`）
- **分类报告目录**：`${REPORT_DIR}/<模块名>/`（默认 `./reports/<00_env|01_gpu|...>/`），每次运行生成 5 份标准产物：

| 文件 | 用途 |
|---|---|
| `gb300_<模块>_<时间戳>.txt` | 人工首看初筛报告：总判定、必测/选测计数、**`[SKIP 汇总]`** 及关键性能与异常明细 |
| `gb300_<模块>_<时间戳>_metrics.csv` | **验收清单直接回填数据**：按验收表 10 大分项结构化导出的逐卡/逐 CPU/逐盘/逐端口与整柜指标 |
| `gb300_<模块>_<时间戳>.csv` | 逐托盘、逐检查项状态表（含退出码、耗时、证据文件名） |
| `gb300_<模块>_<时间戳>.json` | 完整结构化元数据与基线快照（供 `09_recovery` 与跨批次比对使用） |
| `gb300_<模块>_<时间戳>.tar.gz` | 整柜归档包，含 `mut_headnode/` 整柜日志与 `trays/<host>_<模块>.tar.gz` 逐托盘原始输出及独立 `.stderr` |

### `checklist_metrics.csv` 分类与整柜验收表对应关系

- `01_rack_joint`（整柜联测）：同 Fabric 域 GPU 数、IMEX 就绪托盘数、托盘内 P2P 最低均值、72 卡 5,112 有向对有效数/失败数/总均值、HPL-MxP 残差与整体/LU PFLOP/s、NCCL 核心 4 项记录数、持续带载卡数与小时数
- `02_inventory`（整柜清点）：各托盘及全柜有效 NVLink 端点数（1,296）、ConnectX-8/BlueField-3 PCI 与 RDMA 设备数、NVSwitch 健康托盘数
- `03_gpu_health`（GPU 健康）：逐卡 UUID、可见 MiB、有效链路数、Fabric 注册状态、Volatile/Aggregate UE、行重映射异常标记、DCGM L4 失败/跳过计数
- `04_comm_interconnect`（通信互联）：逐卡 C2C H2D/D2H、P2P 有效对端与 `min / P5 / mean` GB/s、NVSHMEM 延迟与带宽
- `05_power_burnin`（供电与长稳）：逐卡及整柜 GPU 平均/峰值功率、GPU/HBM/CPU 最高温度、热降频次数、掉卡数、烤机后集合通信校验错误数、重启恢复托盘数、外部 PDU/CDU 遥测
- `06_gpu_compute`（GPU 算力）：逐卡 `fp64emu2`、BF16/FP8/FP4 三轮中位数 TFLOP/s、HBM `nvbandwidth` 与 GPU STREAM Triad TB/s、单托盘 HPL-MxP
- `07_collective_nccl`（集合通信）：`AllReduce / AllGather / ReduceScatter / AlltoAll` 在 `1G / 2G / 4G / 8G / 16G` 的 `oop_busbw`、`ip_busbw`、`time_us` 与 `#wrong`
- `08_external_network`（外部网络）：CX-8 GPUDirect RDMA 正反向吞吐与 8B 延迟、BF3 TCP 正反向吞吐、端口协商速率、测前/测后 FEC 与掉链增量
- `09_cpu_memory`（CPU 与内存）：分 Socket 单核 FP64 FMA Gop/s、整机及分路本地/跨路 STREAM Triad GB/s、`stress-ng`、EDAC UE 增量
- `10_storage`（本地存储）：逐盘十进制 TB、PCIe Gen5×4 协商速率/通道、SMART 异常标记、1M QD32 顺序读与 4K QD64 随机读（及授权数据盘写校验）

详细参数说明、Redfish PDU/CDU `meters` 配置示例及异常处理流程请参阅 [docs/GB300测试手册.md](docs/GB300测试手册.md)。
