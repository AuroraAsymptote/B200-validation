# GB300 NVL72 整柜验收自动化测试套件

面向 **NVIDIA GB300 NVL72 液冷整机柜** 的生产级、**100% 纯离线（零网络依赖）**整柜验收自动化测试套件。所有默认参数严格依据 GB300 NVL72 整柜硬件规格设定，支持**首项测试一键生成整柜软硬件型号/序列号/版本清册**、**自动回填并高亮 12 分页 Excel 验收记录表**、**程序确定性生成含理论峰值对比与风险重点的总结报告**，并可一键打包全部交付结果。

- **适用硬件标准配置**：
  - **18 台计算托盘**：每托盘 2 颗 72 核 Grace CPU（144 核）、960 GB LPDDR5X 主存、64 KiB 页内核、4 张 288 GB HBM3e Blackwell Ultra GPU（`sm_103`）、4 张 ConnectX-8 800 Gb/s SuperNIC、1 张 BlueField-3 B3240 2×200 Gb/s DPU、2 块 3.84 TB Gen5×4 E1.S 数据盘、1 块 1.92 TB Gen5×4 M.2 系统盘。
  - **9 台 NVLink Switch 托盘**：18 颗第 5 代 NVSwitch ASIC，全柜 72 卡同一 Fabric 域、5,112 个有向对全互联、1,296 个 50 GB/s GPU 侧 NVLink 端点。
  - **机柜基础设施**：2 台带外管理交换机、盲插液冷分配歧管（Manifold）与冷板液冷系统、N+N 冗余高功率电源架（Power Shelf）。
- **100% 离线运行与零第三方依赖**：
  - 测试运行期间**绝不发起任何外网请求或镜像在线拉取**（仅使用宿主机已装工具与本地已导入的离线容器镜像）。
  - 主控调度、环境预检、软硬件清册生成、Excel 自动回填高亮与总结报告生成仅依赖 **Python 3.10+ 标准库、Bash、OpenSSH 与 GNU coreutils**，**不依赖 `jq` 或 `openpyxl`**。
  - **主次分明、故障隔离**：聚焦算力极限、HBM3e、NVLink 5/C2C、NCCL/NVSHMEM、CX-8 RDMA、Grace CPU/LPDDR5X、NVMe Gen5 与 **12 小时全机柜高热流功耗综合烤机**等核心验收项；非核心选测项缺失时自动标记 `SKIP` 并继续后续测试，绝不因非关键小工具缺失导致整套验收中断。

---

## 目录结构

```text
.
├── run_gb300.sh                                    # 总控入口（终端交互菜单 / 环境检测 / 全套或单项运行 / 一键打包）
├── README.md                                       # 完整准备、权限说明、双表清单、预估时长与执行手册
├── configs/                                        # 配置模板、理论规格库与验收表模板
│   ├── hosts.txt.example                           # 18 台计算托盘管理 IP/主机名清单模板
│   ├── site.example.json                           # GB300 NVL72 默认规格、阈值、离线镜像名与外部设备配置模板
│   ├── gb300_theoretical_specs.json                # GB300 NVL72 全柜各部件理论峰值与验收复核线存档
│   └── gb300_acceptance_checklist_template.xlsx    # 12 分页整柜交付验收记录表模板（默认 12h 长稳，供自动回填）
├── scripts/                                        # 分项测试入口与离线准备脚本
│   ├── common.sh                                   # 公共环境变量、本地离线镜像自动探测与 root/MPI 兼容配置
│   ├── check_env.sh                                # 主控、18 托盘工具链与离线包齐套性预检
│   ├── download_offline_deps.sh                    # 联网准备机一键下载 GB300 ARM64 离线镜像/deb包/源码
│   ├── 00_run_env.sh                               # 00 首项必跑：整柜软硬件版本号、硬件型号、序列号清册与同域基线
│   ├── 01_run_gpu.sh                               # 01 DCGM L1/L4、16384^3 极限算力、HBM/STREAM、C2C、HPL-MxP(FP16+FP8)
│   ├── 02_run_comm_nvlink.sh                       # 02 4卡 CE/SM P2P、72卡 5112对全互联、NCCL(NVLS)、NVSHMEM(16M)、NVLoom
│   ├── 03_run_power.sh                             # 03 单托盘 targeted_power + 整柜全部件并发峰值功耗与液冷遥测 (600s)
│   ├── 04_run_burnin_12h.sh                        # 04 默认 12h 整柜极限功耗散热综合烤机(GPU+NVSwitch+94%CPU+LPDDR5X+NVMe)
│   ├── 05_run_cpu.sh                               # 05 Grace CPU 分路单核 FP64 SIMD FMA、144核 stress-ng、EDAC/RAS
│   ├── 06_run_memory.sh                            # 06 整机及分路最优线程 STREAM Triad、65%容量 VM 校验、EDAC UE
│   ├── 07_run_storage.sh                           # 07 NVMe 型号/容量、PCIe Gen5x4 协商速率、SMART、只读/授权读写 fio
│   ├── 08_run_network.sh                           # 08 CX-8 单轨及四轨并发 GPUDirect RDMA 吞吐/8B延迟、BF3 TCP、FEC/掉链差分
│   └── 09_run_recovery.sh                          # 09 授权整柜重启后 boot_id、72卡 UUID 与 Fabric/IMEX 自动恢复核查
├── gb300/                                          # Python 标准库核心包
│   ├── acceptance.py                               # 并发调度、超时/中断保护与时间戳分类归档
│   ├── inventory_doc.py                            # 00 首项测试整柜软硬件型号、序列号与版本清册生成器 (.md/.json/.csv)
│   ├── specs.py                                    # 理论规格加载与直观测试目录命名映射
│   ├── checks.py                                   # 离线判据（兼容 DCGM 4.7/4.8、Blackwell R580+ XML、NVLink 5、AER/Xid/RAS）
│   ├── modules.py                                  # GPU 极限算力、HPL-MxP、集合通信与离线容器自动兜底
│   ├── extras.py                                   # 环境清点、sysfs 免权采集、CPU/内存、存储、外部网络与恢复实现
│   ├── power.py                                    # 1Hz dmon、高热流全机伴随负载、负载期 CPU 测温与 Redfish/CDU 遥测
│   ├── preflight.py                                # 运行环境与 offline_bundle 齐套性预检引擎
│   ├── excel_report.py                             # 纯标准库 OpenXML (.xlsx) 自动回填与理论偏差高亮引擎
│   └── report_gen.py                               # 确定性规则驱动的验收总结报告生成器（零 AI）
├── tools/                                          # 内置微基准工具
│   ├── cpu_fma_fp64.c                              # 单核 SIMD FP64 FMA 基准源码（自动编译）
│   └── gpu_gemm_bench.py                           # 稠密 GEMM 极限算力与多卡持续烤机脚本（支持容器与宿主机运行）
├── tests/                                          # 离线回归单元测试套件
│   └── test_acceptance.py
└── docs/                                           # 详细参数口径与故障排查手册
    └── GB300测试手册.md
```

---

## 执行权限要求与「容器镜像 + 宿主机软件」协同机制

> **重要：推荐使用 `sudo -E` 或 `root` 账号执行测试**
>
> 1. **为何建议 `sudo -E` / `root`**：读取 BMC 传感器与日志（`ipmitool mc info / sdr / sel`）、NVMe SMART 健康度（`nvme smart-log`）、主板 DMI 序列号（`dmidecode` / `product_serial`）、受限内核日志（`dmesg` Xid / PCIe AER / RAS 差分）以及调用 Docker 守护进程均需要 `root` 权限。
> 2. **已内置 root 安全兼容**：套件已自动注入 `OMPI_ALLOW_RUN_AS_ROOT=1`、`OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` 与 `DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1`，使用 `sudo -E ./run_gb300.sh` 运行时 OpenMPI 与 DCGM 不会因 root 身份报错退出。
> 3. **非 root 账号无阻塞兜底**：若以具备免密 `sudo`（及 `docker` 组权限）的普通账号执行，脚本对特权硬件查询会自动通过 `sudo -n` 提权（绝不卡在密码输入提示），并在无权限时自动回退至 `/sys/class/nvme`、`/sys/class/dmi/id`、`/sys/class/infiniband` 等免权限内核接口采集型号与链路状态。
> 4. **优先复用离线容器镜像**：复杂的 CUDA 13.5 / HPL-MxP / NCCL 2.32 / NVSHMEM 3.8 / PyTorch 2.16 环境**无需在宿主机裸机折腾编译依赖**——只要提前导入下表 1 的离线镜像（`docker load`），测试脚本在宿主机未找到对应裸机程序时会自动调用本地离线镜像完成测试。

---

## 第一阶段：进场前离线包与镜像准备（在有外网的准备机执行）

进场前在一台联网 Linux 准备机（`x86_64` 或 `arm64` 均可）执行一键下载脚本，将**离线容器镜像**与**宿主机软件包/源码**一并打包：

```bash
# 一键拉取全部宿主机离线 deb 包(含 DCGM 4.8.0-2 多节点包)、固定版本源码包、Ubuntu 24.04 arm64 工具包及 3 个 NGC linux/arm64 镜像
bash scripts/download_offline_deps.sh --all-with-images

# 校验离线包目录完整性与 SHA256 哈希
./run_gb300.sh --check-bundle ./offline_bundle
```

将整个仓库目录（含生成的 `offline_bundle/`）拷入移动介质带入现场。

### 表 1：离线容器镜像清单（Container Images，架构必须为 `linux/arm64`）

以下镜像版本均已针对 **GB300 Grace-Blackwell Ultra（`linux/arm64` / `sm_103` / CUDA 13.x）** 在 NGC 官方仓库核验确认：

| 镜像用途 | 官方镜像地址与核验标签 | 架构与内置核心组件版本 | 对应测试模块 | 联网准备机拉取与离线导出命令 |
|---|---|---|---|---|
| **HPC 混合精度算力与集合通信主镜像（强烈推荐）** | `nvcr.io/nvidia/hpc-benchmarks:26.11` | `linux/arm64`<br>CUDA `13.5.0` · NCCL `2.32.6` · NVSHMEM `3.8.0`<br>内置 `HPL-MxP`、`fp64emu2 GEMM`、`GPU-STREAM`、`nccl_tests`、`nvshmem_device_tests`、`OpenMPI` | `01`, `02`, `04`（压测后复验） | `docker pull --platform linux/arm64 nvcr.io/nvidia/hpc-benchmarks:26.11`<br>`docker save nvcr.io/nvidia/hpc-benchmarks:26.11 \| gzip > hpc-benchmarks_26.11_arm64.tar.gz` |
| **PyTorch 稠密张量极限算力与编译镜像（强烈推荐）** | `nvcr.io/nvidia/pytorch:26.12-py3`<br>（同系 `26.11-py3` 亦可） | `linux/arm64`<br>CUDA `13.5.1` · PyTorch `2.16` · NCCL `2.32.7` · `cuBLASLt` · `nvcc 13.5`<br>运行 `16384³` `BF16/FP8/TF32/FP64` 极限 GEMM 及离线编译 `cutlass_profiler` / `nvbandwidth` | `01`, `03/04`（单机兜底） | `docker pull --platform linux/arm64 nvcr.io/nvidia/pytorch:26.12-py3`<br>`docker save nvcr.io/nvidia/pytorch:26.12-py3 \| gzip > pytorch_26.12-py3_arm64.tar.gz` |
| **DCGM 诊断与遥测容器镜像（可选兜底）** | `nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04` | `linux/arm64`<br>DCGM `4.8.0` · CUDA `13.3.0`<br>内置 `nv-hostengine`、`dcgmi`、`dcgmproftester13`（宿主机未装裸机 DCGM 时的单托盘诊断与按秒 `dmon` 兜底） | `00`, `01`, `03`, `04` | `docker pull --platform linux/arm64 nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04`<br>`docker save nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04 \| gzip > dcgm_4.8.0-ubuntu24.04_arm64.tar.gz` |

> `scripts/download_offline_deps.sh --images` 会自动使用 `docker` / `skopeo` / `crane` 拉取上述 3 个 `linux/arm64` 镜像并保存至 `offline_bundle/images/`。

---

### 表 2：宿主机必装驱动与离线软件/源码清单（Ubuntu 24.04 LTS `arm64 / SBSA`）

以下宿主机组件与源码包版本均已在 NVIDIA Ubuntu 24.04 `sbsa` 官方源、Mellanox DOCA 官方源及 GitHub Releases 核验确认：

| 部署位置与性质 | 软件 / 驱动 / 源码名称 | 核验适配版本（GB300 `arm64-sbsa`） | 作用与对应模块 | 官方下载直链 / 获取方式 |
|---|---|---|---|---|
| **宿主机底座（出厂预装）** | Ubuntu Server / NVIDIA DGX OS | Ubuntu `24.04 LTS`（`arm64`，**64 KiB 页内核**） | 全套运行底座（`00`–`09`） | [Ubuntu Server ARM64](https://ubuntu.com/download/server/arm) / [NVIDIA 企业支持门户](https://enterprise-support.nvidia.com/s/) |
| **宿主机底座（出厂预装）** | NVIDIA Datacenter GPU 驱动 + **`nvidia-imex`** + `nvidia-persistenced` | **R580 LTS**（`>= 580.95.05`，当前源最新 **`580.196.11`**）或 **R595**（`595.112.13`）；`nvidia-imex` 必须与驱动同版本且 18 托盘一致 | GPU 驱动与跨 18 托盘 MNNVL 单一 Fabric 域服务（`00`–`04`, `09`） | [NVIDIA Ubuntu2404 SBSA 官方源](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/) · Keyring：[`cuda-keyring_1.1-1_all.deb`](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb) |
| **交换托盘底座（出厂预装）** | NVLink Switch Tray 系统（**NVOS**） | **`>= 25.02.2579`**（推荐 `25.08` / `26.x`，9 台交换托盘一致） | 18 颗 NVSwitch ASIC 交换织物管理（`00`, `02`, `09`） | 整机随柜预装 / [NVIDIA 企业支持门户](https://enterprise-support.nvidia.com/s/) |
| **宿主机底座（出厂预装）** | **NVIDIA DOCA-Host / DOCA-OFED**（含 `perftest`） | **`3.6.1`（`latest-3.6-LTS`）**（最低 `>= 3.2.1 LTS`，Ubuntu 24.04 `arm64-sbsa`） | ConnectX-8 800G / BF3 200G 驱动、GPUDirect RDMA、`ib_write_bw`、`ib_write_lat`（`00`, `08`） | [DOCA 3.6 LTS Ubuntu2404 ARM64 源](https://linux.mellanox.com/public/repo/doca/latest-3.6-LTS/ubuntu24.04/arm64-sbsa/) / [DOCA 下载页](https://developer.nvidia.com/doca-downloads) |
| **宿主机必装（容器运行时）** | Docker Engine + **`nvidia-container-toolkit`** | Ubuntu 24.04 官方 `docker.io` + NVIDIA Container Toolkit `1.17+` | 在宿主机无外网环境下加载并运行表 1 离线 GPU 镜像（`01`–`04`） | 随 DGX OS 预装，或由离线 APT 源安装 |
| **宿主机必装（脚本已自动下载离线 `.deb`）** | **NVIDIA DCGM 4.8 多节点套件**<br>`datacenter-gpu-manager-4-core`<br>`datacenter-gpu-manager-4-cuda13`<br>`datacenter-gpu-manager-4-proprietary-cuda13`<br>**`datacenter-gpu-manager-4-multinode-cuda13`** | **`1:4.8.0-2` (`arm64`)**（最低 `>= 4.7.1`） | 跨 18 托盘 72 卡同步满载 **`mnubergemm`**、5112 对 **`mnnvbandwidth`**、**`nvloom`** 与 1Hz **`dmon`**（`00`–`04`, `09`） | **已由 `download_offline_deps.sh --debs` 自动下载全套 19 个 `.deb` 至 `offline_bundle/debs/dcgm/`**（源自 [CUDA Ubuntu2404 SBSA 官方库](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/)） |
| **宿主机必装（脚本已自动缓存离线 `.deb`）** | Ubuntu 24.04 `arm64` 基础压测与巡检工具包：<br>`fio`、`stress-ng`、`iperf3`、`nvme-cli`、`ipmitool`、`numactl`、`perftest`、`rdma-core`、`ibverbs-utils`、`ethtool`、`pciutils`、`dmidecode`、`openmpi-bin`、`tmux`、`gcc`、`cmake`、`ninja-build` | Ubuntu 24.04 (`noble`) `arm64` 官方稳定版 | CPU/内存压测、NVMe 读写与 SMART、BMC 巡检、TCP 打流、多节点 MPI 调度（`00`, `03`–`08`） | **已由 `download_offline_deps.sh --apt` 自动缓存至 `offline_bundle/apt_arm64/`** |
| **宿主机二进制（脚本已下载源码）** | **OpenMP `STREAM`**（`/usr/local/bin/stream`） | `STREAM-master`（`install_on_gb300.sh` 自动以 `-O3 -fopenmp -DSTREAM_ARRAY_SIZE=200000000` 编译） | Grace LPDDR5X 整托盘与分 Socket 本地/跨路带宽测试（`06`） | 直链：[`STREAM-master.tar.gz`](https://github.com/jeffhammond/STREAM/archive/refs/heads/master.tar.gz) |
| **宿主机二进制（脚本已下载源码）** | **NVIDIA `nvbandwidth`** | **`v1.0.0`**（支持 `--format json`，DCGM 4.8 多节点包已内置 `mnnvbandwidth`，单机可执行文件编译至 `/usr/local/bin/nvbandwidth`） | HBM3e 本地拷贝、NVLink-C2C 与托盘内 NVLink 5 P2P 带宽（`01`, `02`） | 直链：[`nvbandwidth-v1.0.0.tar.gz`](https://github.com/NVIDIA/nvbandwidth/archive/refs/tags/v1.0.0.tar.gz) |
| **宿主机选装（摸顶 `FP4` 15 PFLOP/s 专用）** | **NVIDIA `cutlass_profiler`**（编译 `ARCH=103a`） | **CUTLASS `v4.9.1`**（需 CUDA 13.0+ 针对 Blackwell Ultra `103a` 编译 `block_scaled_gemm`） | 单卡 `FP4 (15,000 TFLOP/s 理论峰值)` 稠密 GEMM 实测（`01`；未装时 `BF16/FP8` 自动走 PyTorch 镜像，`FP4` 安全标 `SKIP`） | 直链：[`cutlass-v4.9.1.tar.gz`](https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.9.1.tar.gz) |
| **宿主机选装（脚本已下载源码）** | `nvloom`（`v2.3.0`）/ `nccl-tests`（`v2.22.0`）/ `gdrcopy`（`v2.7`）/ `open-nvdebug`（`v2.2.0`）/ `cuda-samples`（`v13.5`） | `v2.3.0` / `v2.22.0` / `v2.7` / `v2.2.0` / `v13.5` | DCGM 4.8 与 `hpc-benchmarks:26.11` 已内置 `nvloom` 与 `nccl_tests`；独立源码供离线备用及故障日志打包（`01`, `02`, `04`） | 均由 `download_offline_deps.sh --sources` 自动下载至 `offline_bundle/sources/` |

---

## 测试模块内容与预估耗时参考

在 18 托盘（72 卡）GB300 NVL72 整柜上，各模块覆盖重点与预估执行耗时如下：

| 编号 | 模块名称（结果子目录前缀） | 核心测试与记录内容 | 18 托盘整柜预估耗时 |
|---|---|---|---|
| **`00`** | **软硬件清点与固件基线**<br>(`00_env_inventory`) | **首项必跑**：采集并汇总 18 托盘 OS/内核/64K 页、BIOS/BMC/驱动/CUDA/VBIOS/DCGM/IMEX/DOCA 版本一致性，72 卡型号/UUID/硬件序列号/NVLink 链路/同域 `ClusterUUID`，72×CX-8 + 18×BF3 型号与固件，54 块 NVMe 型号/序列号/固件/PCIe 速率，**自动生成《软硬件配置与版本清册》** | **约 1 ~ 3 分钟** |
| **`01`** | **GPU 体检、极限算力与 HBM/C2C**<br>(`01_gpu_compute_hbm`) | DCGM Level 1 & Level 4 深度体检、`fp64emu2` 正确性与稳态检验、逐卡 **`16384³` 预热稳频极限稠密 GEMM（BF16 / FP8 / FP4 + 选测 TF32 / FP64）**、HBM3e 带宽（`nvbandwidth` + `GPU-STREAM`）、NVLink-C2C（CE+SM）、单托盘 4 卡及 **72 卡整柜 `HPL-MxP`（`N=1327104`，同时跑 `FP16` 与 `FP8`）** | **约 55 ~ 80 分钟** |
| **`02`** | **NVLink 5 全互联与集合通信**<br>(`02_nvlink_collective`) | IMEX 18 节点 READY 核查、托盘内 4 卡 P2P（CE+SM 单/双向）、**整柜 72 卡 5,112 有向对全互联矩阵**、4/8/64/72 卡 **`NCCL`（开启 `NCCL_NVLS_ENABLE=1` 多播加速，`AllReduce / AlltoAll / AllGather / ReduceScatter`，`8B..16G`）**、`NVSHMEM` 16M `alltoall`、5 套 `NVLoom` 交换织物并发压测、测后 NVLink 误码零增长核查 | **约 45 ~ 65 分钟** |
| **`05`** | **Grace CPU 计算与全核压测**<br>(`05_cpu_compute`) | 36 颗 Grace 分 Socket 绑核单核 FP64 SIMD FMA 峰值测试、18 托盘 × 144 核 `stress-ng --matrixprod --verify` 全核满载压测、EDAC/RAS 零报错核查 | **约 7 ~ 10 分钟** |
| **`06`** | **LPDDR5X 主存带宽与容量校验**<br>(`06_memory_bandwidth`) | 双路整托盘及分 Socket 最优线程（72 核 / 36 核网格扩散扫优）本地与跨路 `STREAM Triad` 带宽、65% 内存容量持续读写校验、EDAC 不可纠正错误零增长核查 | **约 10 ~ 15 分钟** |
| **`07`** | **NVMe Gen5×4 存储健康与读写**<br>(`07_nvme_storage`) | 36 块 E1.S 数据盘 + 18 块 M.2 系统盘容量、PCIe `32.0 GT/s ×4` 协商速率、SMART 健康与介质零错误、`fio` 1M QD32 顺序读写（带 CRC32C 校验）与 4K QD64 随机读写/延迟（系统盘默认只读安全模式） | **约 5 ~ 12 分钟** |
| **`08`** | **CX-8 RDMA 与 BF3 外部网络**<br>(`08_external_network_rdma`) | 连通性预检、72 张 ConnectX-8 800G 逐轨正反向 **GPUDirect RDMA `1 MiB` 线速吞吐 + `8B` 写延迟 + 单托盘 4×800G（3.2 Tb/s）四轨同向并发满载**、18 张 BF3 双口 200G TCP 正反向吞吐、压测前后掉链与 FEC 误码差分 | **约 10 ~ 20 分钟** |
| **`03`** | **整柜峰值功耗与液冷散热**<br>(`03_peak_power_thermal`) | 单托盘 `targeted_power` 瞬态冲顶 + **10 分钟（600s）整柜全部件并发满载（72 卡 `mnubergemm` + ~94% Grace CPU + LPDDR5X + NVMe）** + 1Hz `dmon` 逐卡功耗/GPU 温度/HBM 温度/降频制动监控 + 负载期 CPU 实时测温 + BMC SDR & Redfish PDU/CDU 遥测 | **约 15 ~ 20 分钟** |
| **`04`** | **12h 整柜极限功耗散热综合长稳**<br>(`04_burnin_stability`) | **默认 `12 小时（43200s）`**（与验收记录表默认目标一致）：72 卡 + 18 颗 NVSwitch `mnubergemm` 满功率运行，同时 18 托盘并发叠加 **~94% Grace CPU 核矩阵乘 + 16 并发流式 LPDDR5X 60% 容量写校验 + 多盘 NVMe 并发直接读**，全程 1Hz 监控功耗/液冷/温度/零降频/零掉卡/零 ECC UE/零 Xid/零 AER，结束后自动执行 **72 卡 GEMM + NCCL AllReduce/AlltoAll 恢复正确性复验**与 NVDebug 归档 | **约 12.2 ~ 12.5 小时**<br>（默认 12h，可传参调整） |
| **`09`** | **授权整柜重启恢复核查**<br>(`09_reboot_recovery`) | 在人工执行整柜重启后，核查 18 托盘 `boot_id` 更新、72 张 GPU UUID 零丢失、1,296 条 NVLink 5 满速重训及单一 MNNVL Fabric 域 / IMEX 自动恢复 READY | **约 2 ~ 3 分钟**<br>（不含物理重启耗时） |

- **一键组合 `a`（`--all-perf`，全部功能与极限性能 `00→01→02→05→06→07→08→03`）合计预估**：**约 2.5 ~ 3.5 小时**
- **全流程验收 `f`（`--full`，全部功能与极限性能 + 默认 `12h` 整柜综合长稳 `04`）合计预估**：**约 15 ~ 16 小时**（适合白天完成全部极限性能摸底与异常排查，夜间挂起 12 小时满载功耗散热长稳烤机，次日早上直接收包）

---

## 第二阶段：现场离线部署、配置与环境预检（在主控计算托盘执行）

### 1. 部署目录与离线安装工具/镜像

将包含 `offline_bundle/` 的套件目录拷入主控托盘（如 `/opt/gb300_accept`），若各托盘尚未导入测试镜像或缺少 `dcgmi` / `fio` / `stress-ng` / `stream`，在各托盘用 `sudo` 执行离线安装脚本：

```bash
cd /opt/gb300_accept
chmod +x run_gb300.sh scripts/*.sh tools/*.py

# 在各托盘离线安装 deb 工具包、DCGM 4.8.0-2 多节点包、导入 NGC ARM64 镜像并编译 STREAM（全程零网络）：
sudo bash ./offline_bundle/install_on_gb300.sh

# 若需在首台 ARM64 托盘利用已导入的 pytorch:26.12-py3 镜像离线编译 SM103 FP4 cutlass_profiler（可选）：
# tar -xzf offline_bundle/sources/cutlass-v4.9.1.tar.gz -C /tmp && \
# sudo docker run --rm -v /tmp/cutlass-4.9.1:/src -w /src nvcr.io/nvidia/pytorch:26.12-py3 bash -c \
#   "mkdir -p build && cd build && cmake .. -DCUTLASS_NVCC_ARCHS=103a -DCUTLASS_LIBRARY_KERNELS=all && make cutlass_profiler -j32" && \
# sudo cp /tmp/cutlass-4.9.1/build/tools/profiler/cutlass_profiler /usr/local/bin/
```

### 2. 配置 18 台托盘清单与现场参数

```bash
cp -n configs/hosts.txt.example configs/hosts.txt
cp -n configs/site.example.json configs/site.json
```

1. **编辑 `configs/hosts.txt`**：按 `T01`–`T18` 物理托盘顺序填入 18 台计算托盘管理 IP 或主机名（每行 1 个，含主控自身，建议与 `/etc/nvidia-imex/nodes_config.cfg` 一致）。
2. **确认免密 SSH 与并发会话数**：确保执行账号（若用 `sudo -E ./run_gb300.sh` 则为 `root`，或通过 `export SSH_USER=<账号>` 指定）到全部 18 台托盘（含自身）免密 SSH 互通；18 台托盘 `/etc/ssh/sshd_config` 已设 `MaxSessions 550`、`MaxStartups 10:30:100`；主控 `nv-hostengine` 服务环境已带 `DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1`。
3. **按现场环境填写 `configs/site.json` 选填项**（未配置的选填项自动安全标记 `SKIP`）：
   - `fio_dirs`：填入已挂载的本地测试目录（M.2 系统盘目录务必设 `"allow_write": false` 仅做读测；E1.S 数据盘空挂载目录经确认后设 `"allow_write": true`）。
   - `network`：配置 CX-8 RDMA（支持 `"use_cuda": 0..3` 开启 GPUDirect RDMA，RoCE 环境可配 `"gid_index"`）与 BF3 TCP 的 18 托盘测试 IP。
   - `switches` 或 `nmx_url`：9 台 NVLink Switch 托盘地址或 NMX HTTPS 接口。
   - `meters`：机柜 PDU/Power Shelf 与液冷 CDU 的 HTTPS Redfish 地址（只读凭据通过环境变量 `REDFISH_USER` / `REDFISH_PASS` 传入，不要写入 `site.json`）。

### 3. 运行环境与离线包齐套性预检

```bash
sudo -E ./run_gb300.sh --check
```

一次性并行检查全部 18 台托盘 SSH 连通性、64K 页、驱动/CUDA/DCGM/多节点插件、常驻服务、工具链/容器与 `offline_bundle` 完整性，输出 **10 大模块就绪状态矩阵**。

---

## 第三阶段：执行整柜验收测试（建议使用 `sudo -E` 在 `tmux` 内运行）

```bash
tmux new -s gb300_accept
cd /opt/gb300_accept
```

### 方式 A：终端交互式菜单（推荐）

```bash
sudo -E ./run_gb300.sh
```

- 输入 **`00`**：单独先跑第 1 项环境清点，2 分钟内即生成整柜《软硬件配置与版本清册》核对到货配置；
- 输入 **`a`**：一键按序跑完全部**功能与极限性能测试**（`00 -> 01 -> 02 -> 05 -> 06 -> 07 -> 08 -> 03`，约 2.5~3.5 小时），完成后自动回填高亮 Excel 表、出总结报告并打包；
- 输入 **`f`**：一键执行**全流程整柜验收**（全部功能与极限性能 + **`04` 默认 12 小时**整柜极限功耗散热综合压测，直接回车即按默认 `43200s = 12h` 运行）；
- 输入 **`00`–`09`**（支持多项组合如 `01 02 05`）：单项或组合复测；
- 输入 **`r` / `p`**：重新生成总结报告与 Excel 表，或一键打包交付包。

### 方式 B：命令行非交互直跑

```bash
# 1) 全流程一键执行：全部功能与极限性能 + 默认 12 小时(43200s)整柜极限功耗散热综合长稳（结束后自动填表、出报告并打包）
sudo -E ./run_gb300.sh --full 43200

# 或分阶段执行：
sudo -E ./run_gb300.sh 00                   # 第 1 步：采集整柜软硬件版本号、硬件型号与序列号清册
sudo -E ./run_gb300.sh --all-perf           # 第 2 步：跑完全部功能与极限性能测试
sudo -E ./run_gb300.sh 04 43200             # 第 3 步：跑 12 小时(43200s)整柜综合功耗散热长稳压测

# 2) 经现场授权完成整柜物理重启后，并入原会话执行 09 重启恢复核查并重新打包：
sudo -E SESSION_ID=<原会话时间戳> ./run_gb300.sh 09
sudo -E ./run_gb300.sh --pack reports/session_<原会话时间戳>
```

---

## 第四阶段：查看报告与一键导出回传结果

所有输出均按带时间戳的会话目录与直观测试名分门别类归档在 `reports/` 下：

```text
reports/
├── GB300_NVL72_交付结果包_20261229_090000.tar.gz                 # ★ 唯一需拷回的完整交付压缩包
├── GB300_NVL72_交付结果包_20261229_090000.tar.gz.sha256          # ★ 交付包 SHA256 校验文件
└── session_20261229_090000/
    ├── GB300_NVL72_软硬件配置与版本清册_20261229_090000.md        # ★ 首项测试自动生成的整柜软硬件型号/序列号/版本号总清册
    ├── GB300_NVL72_软硬件配置与版本清册_20261229_090000.json      # ★ 结构化软硬件资产与版本清册 JSON
    ├── GB300_NVL72_验收记录表_20261229_090000.xlsx               # ★ 自动回填 + 理论偏差高亮的 12 分页 Excel 验收表 (默认 12h 长稳)
    ├── GB300_NVL72_验收总结报告_20261229_090000.md               # ★ 程序自动生成的总结报告 (突出失败项、慢卡偏差与理论值对比)
    ├── GB300_NVL72_验收总结报告_20261229_090000.txt              # ★ 终端直读纯文本版总结报告
    ├── 00_env_inventory_20261229_090005/                         # 含 hardware_software_inventory.{md,json,csv}
    ├── 01_gpu_compute_hbm_20261229_090512/
    ├── 02_nvlink_collective_20261229_102530/
    ├── 03_peak_power_thermal_20261229_114000/
    ├── 04_burnin_stability_20261229_120000/
    ├── 05_cpu_compute_20261229_111000/
    ├── 06_memory_bandwidth_20261229_112000/
    ├── 07_nvme_storage_20261229_113000/
    ├── 08_external_network_rdma_20261229_113500/
    └── 09_reboot_recovery_20261230_004000/
        ├── summary_report.txt                                    # 该测试项初筛结论与 [SKIP 汇总]
        ├── check_details.csv                                     # 逐托盘检查状态与退出码
        ├── metrics.csv                                           # 结构化实测数值
        ├── run_data.json                                         # 完整快照数据
        └── raw_logs_archive.tar.gz                               # 18 托盘原始输出与独立 .stderr 归档
```

### 结果回传只需两步

1. 若采用单项分步运行（未触发自动打包），执行一次打包命令：
   ```bash
   sudo -E ./run_gb300.sh --pack
   ```
2. 将 `reports/` 下的 **`GB300_NVL72_交付结果包_<时间戳>.tar.gz`** 与同名 **`.sha256`** 两个文件拷出回传即可（包内已完整包含软硬件版本型号清册、自动填好并高亮的 `.xlsx` 验收表、总结报告及全部原始日志）。

更多参数口径、Redfish 传感器字段配置与故障排查方法见 [docs/GB300测试手册.md](docs/GB300测试手册.md)。
