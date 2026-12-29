# GB300 NVL72 整柜验收自动化测试套件

面向 **NVIDIA GB300 NVL72 液冷整机柜** 的生产级、离线可用整柜验收自动化测试套件。所有默认参数严格依据 GB300 NVL72 整柜硬件规格设定，支持**自动回填并高亮 Excel 验收记录表**、**程序自动生成含理论峰值对比与风险重点的总结报告**，并可一键打包全部交付结果。

- **适用硬件标准配置**：
  - **18 台计算托盘**：每托盘 2 颗 72 核 Grace CPU（144 核）、960 GB LPDDR5X 主存、64 KiB 页内核、4 张 288 GB HBM3e Blackwell Ultra GPU、4 张 ConnectX-8 800 Gb/s SuperNIC、1 张 BlueField-3 B3240 2×200 Gb/s DPU、2 块 3.84 TB Gen5×4 E1.S 数据盘、1 块 1.92 TB Gen5×4 M.2 系统盘。
  - **9 台 NVLink Switch 托盘**：18 颗第 5 代 NVSwitch ASIC，全柜 72 卡同一 Fabric 域、5,112 个有向对全互联、1,296 个 50 GB/s GPU 侧 NVLink 端点。
  - **机柜基础设施**：2 台带外管理交换机、盲插液冷分配歧管（Manifold）与冷板液冷系统、N+N 冗余高功率电源架（Power Shelf）。
- **零第三方依赖**：主控调度、环境预检、Excel 自动回填高亮与总结报告生成全部仅使用 **Python 3.10+ 标准库、Bash、OpenSSH 与 GNU coreutils**，**不依赖 `jq` 或 `openpyxl`**，无外网环境开箱即用。
- **自动回填 Excel 与确定性总结报告**：每项测试完成后自动将实测数据填入 12 分页 `.xlsx` 验收表（自动对不达标或与理论峰值差异过大的单元格标红/标黄高亮），并由规则引擎程序生成 Markdown 与纯文本验收总结报告（突出失败项、慢卡/木桶效应、理论值对比及未测项）。

---

## 目录结构

```text
.
├── run_gb300.sh                                    # 总控入口（终端交互菜单 / 环境检测 / 全套或单项运行 / 一键打包）
├── README.md                                       # 完整准备、部署、执行与结果导出说明
├── configs/                                        # 配置模板、理论规格库与验收表模板
│   ├── hosts.txt.example                           # 18 台计算托盘管理 IP/主机名清单模板
│   ├── site.example.json                           # GB300 NVL72 默认规格、阈值与外部设备配置模板
│   ├── gb300_theoretical_specs.json                # GB300 NVL72 全柜各部件理论峰值与验收复核线存档
│   └── gb300_acceptance_checklist_template.xlsx    # 12 分页整柜交付验收记录表空白模板（供程序自动回填）
├── scripts/                                        # 分项测试入口与离线准备脚本
│   ├── common.sh                                   # 公共环境变量、时间戳会话目录与运行锁封装
│   ├── check_env.sh                                # 主控、18 托盘工具链与离线包齐套性预检
│   ├── download_offline_deps.sh                    # 联网机一键下载 GB300 ARM64 离线依赖/镜像/源码
│   ├── 00_run_env.sh                               # 00 环境清点、BIOS/VBIOS/网卡固件一致性与同域 Fabric/IMEX
│   ├── 01_run_gpu.sh                               # 01 DCGM L1/L4、16384^3 极限算力、HBM/STREAM、C2C、单机/72卡 HPL-MxP(FP16+FP8)
│   ├── 02_run_comm_nvlink.sh                       # 02 4卡 CE/SM P2P、72卡 5112对全互联、NCCL(NVLS)、NVSHMEM(16M)、NVLoom
│   ├── 03_run_power.sh                             # 03 单托盘 targeted_power + 整柜同步峰值 mnubergemm + 1Hz dmon/PDU/CDU
│   ├── 04_run_burnin_12h.sh                        # 04 整柜综合长稳压测(GPU+NVSwitch+CPU+内存+NVMe) + 差分核查 + 恢复复验
│   ├── 05_run_cpu.sh                               # 05 Grace CPU 分路单核 FP64 SIMD FMA、144核 stress-ng、EDAC/RAS
│   ├── 06_run_memory.sh                            # 06 整机及分路最优线程 STREAM Triad、65%容量 VM 校验、EDAC UE
│   ├── 07_run_storage.sh                           # 07 NVMe 容量、PCIe Gen5x4 协商速率、SMART、只读/授权读写 fio
│   ├── 08_run_network.sh                           # 08 连通性预检、CX-8 单轨及多轨并发 GPUDirect RDMA 吞吐/8B延迟、BF3 TCP、FEC/掉链差分
│   └── 09_run_recovery.sh                          # 09 授权整柜重启后 boot_id、72卡 UUID 与 Fabric/IMEX 自动恢复核查
├── gb300/                                          # Python 标准库核心包
│   ├── acceptance.py                               # 并发调度、超时/中断保护与时间戳分类归档
│   ├── specs.py                                    # 理论规格加载与直观测试目录命名映射
│   ├── checks.py                                   # 离线判据（兼容 DCGM 4.7/4.8、Blackwell R580+ XML、NVLink 5、AER/Xid/RAS）
│   ├── modules.py                                  # GPU 极限算力、HPL-MxP 与 MNNVL 集合通信实现
│   ├── extras.py                                   # 环境清点、CPU/内存、存储、外部网络与恢复实现
│   ├── power.py                                    # 1Hz dmon、伴随整机压测与 HTTPS Redfish/CDU 遥测监控
│   ├── preflight.py                                # 运行环境与 offline_bundle 齐套性预检引擎
│   ├── excel_report.py                             # 纯标准库 OpenXML (.xlsx) 自动回填与理论偏差高亮引擎
│   └── report_gen.py                               # 确定性规则驱动的验收总结报告生成器（零 AI）
├── tools/                                          # 内置微基准工具
│   ├── cpu_fma_fp64.c                              # 单核 SIMD FP64 FMA 基准源码（自动编译）
│   └── gpu_gemm_bench.py                           # 可选稠密 GEMM 基准脚本（含预热稳频，无 cutlass 时的回退）
├── tests/                                          # 离线回归单元测试套件
│   └── test_acceptance.py
└── docs/                                           # 详细参数口径与故障排查手册
    └── GB300测试手册.md
```

---

## 第一阶段：进场前离线包准备（在有外网的准备机执行）

被测 GB300 机柜通常处于无外网隔离环境。进场前在一台联网 Linux 机器（`x86_64` 或 `arm64` 均可）执行以下步骤打包代码与离线依赖：

```bash
# 1. 一键下载 NVIDIA ARM64 离线 deb 包、开源基准源码与 Ubuntu 24.04 ARM64 系统工具包
bash scripts/download_offline_deps.sh --all

# 若现场支持容器（Docker / Enroot），建议一并导出 NGC linux/arm64 镜像（约 10+ GB）：
bash scripts/download_offline_deps.sh --all-with-images

# 2. 校验离线包目录完整性与 SHA256 哈希
./run_gb300.sh --check-bundle ./offline_bundle
```

将整个仓库目录（含生成的 `offline_bundle/`）拷入移动介质带入现场。

### 分项软件版本与官方下载直链明细

| 类别 | 软件 / 镜像名称 | 推荐版本（GB300 ARM64） | 对应模块 | 官方下载链接 / 拉取命令 |
|---|---|---|---|---|
| 操作系统 | Ubuntu Server / DGX OS | Ubuntu 24.04 LTS（`arm64`，64 KiB 页 HWE 内核） | 全部 | [Ubuntu Server ARM64 下载](https://ubuntu.com/download/server/arm) / [NVIDIA 企业支持门户](https://enterprise-support.nvidia.com/s/) |
| GPU 驱动 & IMEX | NVIDIA Datacenter Driver + `nvidia-imex` | R580+（推荐 ≥ `580.167.08`，`arm64-sbsa`，18 托盘严格一致） | 00–04, 09 | [NVIDIA Datacenter Driver 下载](https://developer.nvidia.com/datacenter-driver-downloads) / [CUDA Ubuntu2404 SBSA 源](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/) |
| 交换托盘系统 | NVSwitch OS (NVOS) | ≥ `25.02.4354`（与计算托盘驱动版本对齐） | 00, 02, 09 | 交付方预装 / [NVIDIA 企业支持门户](https://enterprise-support.nvidia.com/s/) |
| CUDA 工具链 | CUDA Toolkit | ≥ `13.0.2`（推荐 13.3+，`arm64-sbsa`） | 00–04 | [CUDA 下载页](https://developer.nvidia.com/cuda-downloads) · Keyring 直链：[`cuda-keyring_1.1-1_all.deb`](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb) |
| 核心诊断引擎 | NVIDIA DCGM（含多节点插件） | ≥ `4.7`（推荐 `4.8.0+`；须装 `datacenter-gpu-manager-4-cuda13` 与 `...-multinode-cuda13`） | 00–04, 09 | [DCGM 安装指南](https://docs.nvidia.com/datacenter/dcgm/latest/installation.html)（位于 CUDA SBSA APT 源）<br>容器镜像：`docker pull --platform linux/arm64 nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04` |
| 性能基准套件 | NVIDIA HPC-Benchmarks | `26.11`（Arm SBSA + CUDA 13） | 01, 02, 04, 08 | 裸机离线包直链（1.85 GB）：[`nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb`](https://developer.download.nvidia.com/compute/hpc-benchmarks/26.11/local_installers/nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb)（[MD5 校验文件](https://developer.download.nvidia.com/compute/hpc-benchmarks/26.11/local_installers/nvidia-hpc-benchmarks-26.11.md5sum.txt)）<br>容器镜像：`docker pull --platform linux/arm64 nvcr.io/nvidia/hpc-benchmarks:26.11` |
| 网卡与 RDMA | NVIDIA DOCA-Host / DOCA-OFED + `perftest` | DOCA ≥ `3.2.1 LTS`（推荐 `3.6.1`，含 `ib_write_bw`/`ib_write_lat`/`mlxfwmanager`） | 00, 02, 08 | [NVIDIA DOCA 下载页](https://developer.nvidia.com/doca-downloads) / [Mellanox Ubuntu2404 ARM64 源](https://linux.mellanox.com/public/repo/doca/latest/ubuntu24.04/arm64-sbsa/) |
| 显存/互联带宽 | NVIDIA `nvbandwidth` | ≥ `0.10.0`（推荐 `v1.0.0`，支持 `--format json`） | 01, 02 | DCGM 4.8 已内置；源码直链：[`nvbandwidth v1.0.0.tar.gz`](https://github.com/NVIDIA/nvbandwidth/archive/refs/tags/v1.0.0.tar.gz) |
| AI 稠密算力 | NVIDIA CUTLASS Profiler | CUTLASS 3.8+ / 4.x（编译 SM103 `cutlass_profiler`） | 01 | 源码直链：[`cutlass-main.tar.gz`](https://github.com/NVIDIA/cutlass/archive/refs/heads/main.tar.gz)（未安装时自动回退 `tools/gpu_gemm_bench.py` 或标记 `SKIP`） |
| 低延迟显存映射 | NVIDIA GDRCopy | ≥ `2.5`（最新 `v2.7`） | 01, 02, 08 | 源码直链：[`gdrcopy-v2.7.tar.gz`](https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v2.7.tar.gz) |
| 全柜诊断归档 | NVIDIA Open-NVDebug | ≥ `2.2.0` / `2.3.0`（`linux-sbsa`） | 04（可选） | [open-nvdebug Releases](https://github.com/NVIDIA/open-nvdebug/releases) · 源码直链：[`nvdebug-v2.2.0-release.tar.gz`](https://github.com/NVIDIA/open-nvdebug/archive/refs/tags/nvdebug-v2.2.0-release.tar.gz) |
| 主存带宽基准 | OpenMP `STREAM` | 最新版（编译 `-O3 -fopenmp -march=native -ffast-math -DSTREAM_ARRAY_SIZE=200000000`） | 06 | 源码直链：[`STREAM-master.tar.gz`](https://github.com/jeffhammond/STREAM/archive/refs/heads/master.tar.gz) |
| 可选 CUDA 校验 | NVIDIA CUDA Samples | `v13.5`（`deviceQuery` / `bandwidthTest` / `p2pBandwidthLatencyTest`） | 01（可选） | 源码直链：[`cuda-samples-v13.5.tar.gz`](https://github.com/NVIDIA/cuda-samples/archive/refs/tags/v13.5.tar.gz) |
| 系统压测与巡检 | `fio`、`stress-ng`、`iperf3`、`nvme-cli`、`ipmitool`、`numactl`、`perftest`、`ethtool`、`pciutils`、`openmpi-bin`、`pdsh`、`tmux`、`gcc` | Ubuntu 24.04 ARM64 官方包 | 00, 03–08 | 由 `scripts/download_offline_deps.sh --apt` 自动缓存至 `offline_bundle/apt_arm64/` |

---

## 第二阶段：现场部署、配置与环境预检（在主控计算托盘执行）

### 1. 部署目录与安装缺失离线工具

将套件放入其中一台计算托盘（作为主控托盘）的 `/opt/gb300_accept`：

```bash
cd /opt/gb300_accept
chmod +x run_gb300.sh scripts/*.sh tools/*.py

# 如托盘尚未安装 fio / stress-ng / stream / hpc-benchmarks，可在各托盘执行离线安装辅助脚本：
# sudo bash ./offline_bundle/install_on_gb300.sh
```

### 2. 配置 18 台托盘清单与现场参数

```bash
cp -n configs/hosts.txt.example configs/hosts.txt
cp -n configs/site.example.json configs/site.json
```

1. **编辑 `configs/hosts.txt`**：填入 18 台计算托盘的管理网 IP 或主机名（每行 1 个，含主控自身，顺序建议与 `/etc/nvidia-imex/nodes_config.cfg` 完全一致）。
2. **确认免密 SSH 与并发限制**：确保当前执行账号（默认 `root`，可通过 `export SSH_USER=...` 指定）到全部 18 台托盘（含主控自身）已配置免密 SSH，且 18 台托盘 `/etc/ssh/sshd_config` 已设置 `MaxSessions 550` 与 `MaxStartups 10:30:100`；若以 `root` 运行 DCGM 多节点测试，确认主控 `nv-hostengine` 服务环境含 `DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1`。
3. **按现场环境补充 `configs/site.json` 可选项**（未配置的选填项会自动标记 `SKIP`，不影响其他测试）：
   - `fio_dirs`：配置已挂载的本地测试目录（例如系统盘设 `"allow_write": false` 只做读测，数据盘经授权后设 `"allow_write": true`）。
   - `network`：配置 CX-8 RDMA（可带 `"use_cuda": 0..3` 开启 GPUDirect RDMA，RoCE 可带 `"gid_index"`）与 BF3 TCP 的 18 托盘业务 IP 列表。
   - `switches` 或 `nmx_url`：9 台 NVLink Switch 托盘管理地址或 NMX HTTPS 接口。
   - `meters`：机柜 PDU/Power Shelf 与液冷 CDU 的 HTTPS Redfish/遥测地址（账号密码通过环境变量 `REDFISH_USER` / `REDFISH_PASS` 注入，切勿明文写入 `site.json`）。

### 3. 运行环境与离线依赖齐套性检测

```bash
./run_gb300.sh --check
```

该命令并行探测全部 18 台托盘的 SSH 连通性、内核页大小、驱动/CUDA/DCGM/多节点插件、常驻服务、基准工具路径及 `offline_bundle` 状态，并输出 **10 大测试模块就绪矩阵**（`READY` / `PARTIAL` / `BLOCKED`）。确认无阻塞项后即可开始正式测试。

---

## 第三阶段：执行整柜验收测试

强烈建议先进入 `tmux` 会话，防止长时运行期间终端断连：

```bash
tmux new -s gb300_accept
cd /opt/gb300_accept
```

### 方式 A：终端交互式菜单（推荐）

直接运行：

```bash
./run_gb300.sh
```

在交互菜单中可直观操作：
- 输入 `c`：执行环境与离线包齐套性检测；
- 输入 `a`：一键按序完成全部**功能与极限性能测试**（`00 -> 01 -> 02 -> 05 -> 06 -> 07 -> 08 -> 03`），结束后自动回填高亮 Excel 表、生成总结报告并打成单一交付包；
- 输入 `f`：一键执行**全流程验收**（全部功能与极限性能 + `04` 整柜综合长稳压测，支持自定义压测秒数，如 12 小时 `43200` 或 24 小时 `86400`）；
- 输入 `00`–`09`（支持多项组合如 `01 02 05`）：单独或组合重跑任意测试项；
- 输入 `r` / `p`：随时刷新总结报告与 Excel 表，或一键打包全部结果。

### 方式 B：命令行非交互直跑

```bash
# 1) 一键运行全部功能与极限性能 + 12 小时(43200s)整柜综合长稳压测（完成后自动生成报告、填表并打包）
./run_gb300.sh --full 43200

# 或分步运行：
./run_gb300.sh --all-perf           # 先跑全部功能与极限性能
./run_gb300.sh 04 43200             # 再跑 12h 综合长稳压测（24h 传 86400）

# 2) 经现场授权对整柜执行重启后，在原会话中执行 09 重启恢复核查并重新打包：
# （将 <SESSION_ID> 替换为重启前 reports/session_<SESSION_ID> 的时间戳，即可自动合并进同一份验收表与报告）
SESSION_ID=<SESSION_ID> ./run_gb300.sh 09
./run_gb300.sh --pack reports/session_<SESSION_ID>
```

---

## 第四阶段：查看报告与一键导出回传结果

每次启动测试都会在 `reports/` 下创建带时间戳的会话目录，内部子目录**按具体测试内容清晰命名并各自附带执行时间戳**（同会话内多次重跑单项也会按时间戳区分，自动取最新一次汇总）：

```text
reports/
├── GB300_NVL72_交付结果包_20261229_083000.tar.gz          # ★ 唯一需拷回的完整交付压缩包
├── GB300_NVL72_交付结果包_20261229_083000.tar.gz.sha256   # ★ 交付包 SHA256 校验文件
└── session_20261229_083000/
    ├── GB300_NVL72_验收记录表_20261229_083000.xlsx        # ★ 自动回填 + 理论偏差高亮的 12 分页 Excel 验收表
    ├── GB300_NVL72_验收总结报告_20261229_083000.md        # ★ 程序自动生成的总结报告 (Markdown 版)
    ├── GB300_NVL72_验收总结报告_20261229_083000.txt       # ★ 程序自动生成的总结报告 (终端直读纯文本版)
    ├── 00_env_inventory_20261229_083005/                  # 环境清点与固件基线
    ├── 01_gpu_compute_hbm_20261229_084512/                # GPU体检、极限算力、HBM与HPL-MxP
    ├── 02_nvlink_collective_20261229_101530/              # NVLink全互联、NCCL、NVSHMEM与NVLoom
    ├── 03_peak_power_thermal_20261229_113000/             # 整柜峰值功耗与液冷散热
    ├── 04_burnin_stability_20261229_120000/               # 整柜长稳综合压测与恢复复验
    ├── 05_cpu_compute_20261229_110000/                    # Grace CPU 单核FMA与全核压测
    ├── 06_memory_bandwidth_20261229_111000/               # LPDDR5X 主存带宽与校验
    ├── 07_nvme_storage_20261229_112000/                   # NVMe Gen5存储健康与读写
    ├── 08_external_network_rdma_20261229_112500/          # CX-8 RDMA与BF3外部网络
    └── 09_reboot_recovery_20261230_003000/                # 整柜重启恢复核查
        ├── summary_report.txt                             # 该测试项初筛结论与 [SKIP 汇总]
        ├── check_details.csv                              # 逐托盘检查状态与退出码
        ├── metrics.csv                                    # 结构化实测数值
        ├── run_data.json                                  # 完整快照数据
        └── raw_logs_archive.tar.gz                        # 18 托盘原始输出与独立 .stderr 归档
```

### 结果回传只需两步

1. 若采用单项分步运行（未触发自动打包），执行一次打包命令：
   ```bash
   ./run_gb300.sh --pack
   ```
2. 将生成的 **`reports/GB300_NVL72_交付结果包_<时间戳>.tar.gz`** 与同名 **`.sha256`** 文件拷出回传即可（包内已完整包含自动填好并高亮的 `.xlsx` 验收表、总结报告及全部 18 托盘原始证据日志）。

更多参数调优细节、Redfish 传感器字段路径配置与故障定位说明见 [docs/GB300测试手册.md](docs/GB300测试手册.md)。
