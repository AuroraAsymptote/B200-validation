# GB300 NVL72 整柜验收

本套件在 **18 台计算托盘、72 张 GPU** 的同一机柜内运行。第一台计算托盘 **T01** 兼任主控，参与全部测试。联网准备机负责制作 ARM64 离线包，现场通过内网调度，最终在 T01 生成验收表、软硬件清册、总结报告和原始日志包。

| 阶段 | 在哪里操作 | 完成标志 |
|---|---|---|
| [1. 下载镜像和软件](#离线依赖清单) | 联网的 Ubuntu 24.04 准备机 | 完整离线包通过校验，代码和物料可转运 |
| [2. 安装与检查权限](#现场安装与权限) | T01～T18 每台计算托盘 | 同版本、同路径，三份镜像已导入，工具和服务可用 |
| [3. 填写现场配置](#现场配置) | T01 | 托盘顺序、固件、盘位、网络、管理接口和仪表均已核对 |
| [4. 预检与运行](#整柜执行) | T01 | 预检显示 18/18，`00`～`08` 按计划通过，保留会话编号 |
| [5. 重启与复验](#重启复验) | 现场执行获批重启，再回到 T01 | 同一会话的 `09` 通过 |
| [6. 验收与交付](#结果与交付) | T01 | 核对十个模块和人工凭证，交付 `.tar.gz` 和 `.tar.gz.sha256` |

[硬件覆盖和时间安排](#硬件覆盖和时间安排) · [逐项判据](#各模块测什么) · [失败后续测](#失败后续测) · [故障定位](#故障定位) · [仓库目录](#仓库目录)

> **开测前**取得整柜维护窗口，排空生产任务，确认供电预算、双路冗余、CDU、漏液保护、急停和现场监护。功率、温度及水路范围须经 OEM 和现场批准。脚本读取功率限制，不调频、不调整功率上限、不执行断电或重启。默认只读测盘。
>
> **`--full` 到 04 为止。** 首次自动生成的压缩包仍缺重启复验。重启前记录 `SESSION_ID`，重启后沿用该编号执行 `09`，再运行 `--pack` 更新交付包。重启后先跑 `00` 会导致之前的成绩无法沿用。

## 硬件覆盖和时间安排

| 硬件 | 每台计算托盘 | 整柜验收范围 |
|---|---|---|
| Grace CPU 与 LPDDR5X | 2 颗，每颗 72 核，合计 2 个 NUMA 节点 | 36 颗 CPU、2,592 个物理核逐核验算，36 路主存测本地、跨路及聚合带宽 |
| GB300 GPU 与 HBM | 4 张 GPU，每颗 Grace 连接 2 张 | 72 个唯一 UUID，逐卡诊断、算力、显存和 C2C，整柜 HPL-MxP |
| NVLink | 4 × 18 个 GPU 侧端点 | 1,296 个端点，72 × 71 = 5,112 个有向通信对，9 台交换托盘共 18 颗 ASIC |
| 外部网络 | 4 张 800 Gb/s CX-8、1 张双口 200 Gb/s BF3 B3240 | 72 条 RDMA 链路和 36 个 TCP 端口，逐端口双向及并发 |
| NVMe | D0、D1 各 3.84 TB，D2 系统盘 1.92 TB | 36 块数据盘、18 块系统盘，按盘位、序列号及命名空间核对 |
| 管理、供电与液冷 | BMC、传感器、DPU | 2 台带外交换机、全部电源模块、N+N 冗余、机柜功率和水路遥测，另核验实物凭证 |

**按执行顺序安排维护窗口。** 同类托盘测试并行，模块依次运行。下表列出代码规定的负载时长和会影响排期的步骤。安装编译、通信初始化、清点、诊断、归档及人工重启需另外留时。

| 顺序 | 模块与结果目录前缀 | 主要耗时 |
|---|---|---|
| 00 | `00_env_inventory` | 清点 18 台，依次启动 MPI、DCGM 多机诊断和 torchrun |
| 01 | `01_gpu_compute_hbm` | DCGM L1/L4、逐卡三轮算力、显存与 C2C、HPL-MxP，按整柜最慢托盘和联合任务排期 |
| 02 | `02_nvlink_collective` | 仅 NVLoom 就有 5 × 600 秒，另有全对全矩阵、四种规模 NCCL 和 NVSHMEM |
| 05 | `05_cpu_compute` | 每颗单核 5 秒、全部核心并行 30 秒、全核矩阵压测 900 秒 |
| 06 | `06_memory_bandwidth` | 双路、本地和跨路 STREAM 后，80% 主存读写校验 900 秒 |
| 07 | `07_nvme_storage` | 每盘顺序读 4 GiB、随机读 30 秒，授权写测另计 |
| 08 | `08_external_network_rdma` | 9 对托盘并行，六轨逐方向各 30 秒，两组并发逐方向各 25 秒，另测延迟和链路 |
| 03 | `03_peak_power_thermal` | 各托盘功率诊断、整柜脉冲 120 秒、联合满载至少 600 秒 |
| 04 | `04_burnin_stability` | 整柜连续满载至少 43,200 秒，结束后复验计算和通信 |
| 09 | `09_reboot_recovery` | 获批重启后重新核对资产、计算、通信、存储和外部网络 |

仅 NVLoom、两项 900 秒压力、03 的脉冲与满载、04 的长稳合计已达 **13 小时 32 分钟**。完整验收还要加上表中其余步骤。可将白天用于部署和分项测试，夜间在监护下做长稳，次日复验并收包。

## 离线依赖清单

`--download --all-with-images` 获取表一全部镜像和表二标为“自动下载”的物料。操作系统、驱动、IMEX、DOCA、CUDA 开发环境、容器运行时及设备固件由交付方提前备妥。断网现场仍需机柜内网、SSH、管理接口和仪表网络。

**断网前还要备齐现场资料。** 这些数据和接入程序无法从公共软件源下载，具体格式见[现场配置](#现场配置)。

- 18 台管理地址和物理顺序、6 组共 108 个测试 IP、网卡与 GPU 映射、三盘挂载和测试文件准备方案。
- 机柜及整流模块序列号、批准的固件版本矩阵、人工验收凭证。
- 实时机柜设备接口或现场采集程序，PDU、CDU、告警接口及字段映射、私有 CA、访问权限和批准的各项限值。

### 表一　容器镜像

三份均取 **`linux/arm64`** 平台，下载时保留完整标签。左侧链接指向 NGC 的镜像页面，文件名是安装脚本在 `offline_bundle/images/` 中查找的名称。

| 镜像及用途 | 完整镜像名 | 离线文件名 |
|---|---|---|
| [HPC-Benchmarks](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/hpc-benchmarks) · HPL-MxP、FP64 仿真、GPU STREAM、NCCL、NVSHMEM | `nvcr.io/nvidia/hpc-benchmarks:26.11` | `hpc-benchmarks_26.11_arm64.tar.gz` |
| [PyTorch](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) · BF16、FP8、torchrun、72 卡联合负载 | `nvcr.io/nvidia/pytorch:26.12-py3` | `pytorch_26.12-py3_arm64.tar.gz` |
| [DCGM](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/cloud-native/containers/dcgm) · 诊断工具备用环境 | `nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04` | `dcgm_4.8.0-ubuntu24.04_arm64.tar.gz` |

标准离线安装会校验并导入三份镜像。即使已备好 DCGM 镜像，宿主机仍须安装 `nv-hostengine`、`dcgmi` 和多节点插件。镜像路径由 `hpc_image`、`pytorch_image`、`dcgm_image` 指定，留空时脚本会检查本地工具和镜像。`tools_image` 是可选的自备工具镜像。

### 表二　系统软件、驱动和源码

| 获取方式 | 软件与版本 | 用途及下载入口 |
|---|---|---|
| 准备机安装 | Ubuntu 24.04，x86_64 或 ARM64，Git、Python 3.10+、Bash、APT、`apt-utils`、`ubuntu-keyring`、OpenSSH 客户端、curl 或 wget、tar、gzip | 下载源码、读取 Ubuntu 签名索引、生成本地 `Packages`。镜像导出另需 crane、skopeo 或 Docker 其中一种 |
| 现场预装 | [Ubuntu Server 24.04 ARM64](https://ubuntu.com/download/server/arm)，SBSA、64 KiB 页内核，OpenSSH 服务、Bash、Python 3.10+、coreutils、util-linux、tar | 18 台均可非交互 SSH。`getconf PAGESIZE` 应输出 `65536` |
| 现场预装 | NVIDIA 数据中心 GPU 驱动、同版本 `nvidia-imex`、`nvidia-persistenced` | [Ubuntu 24.04 SBSA 软件源](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/)。程序检查主版本至少 580，实际完整版本须与交付基线一致 |
| 现场预装 | [CUDA Toolkit 13.x](https://developer.nvidia.com/cuda-toolkit-archive)，支持 SM103a，含 `nvcc`、`cuda.h`、链接库和 stubs | 编译 nvbandwidth、CUDA perftest 和 FP4 profiler。仅有驱动或容器内运行库无法完成编译 |
| 现场预装 | [DOCA-Host / DOCA-OFED](https://developer.nvidia.com/doca-downloads)，Ubuntu 24.04 ARM64/SBSA，按整机批准版本 | CX-8、BF3、mlx5、GPUDirect RDMA 和 `ofed_info`。确认与离线 APT 包兼容 |
| 现场预装 | [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) 与 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) | 各托盘须能在非交互会话中使用 Docker 和 `--gpus all` |
| 现场预装 | BIOS、BMC、VBIOS、网卡和 NVMe 固件、NVOS、带外交换机和电源固件 | 依据 OEM 交付清单或 [NVIDIA 企业支持门户](https://enterprise-support.nvidia.com/s/)。验收程序核对版本，不刷写固件 |
| 自动下载 | CUDA keyring `1.1-1`、DCGM `4.8.0-2` 的 23 个 ARM64 deb | [SBSA 源](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/) → `debs/`。包括主机服务、CLI、libdcgm、Python 绑定、CUDA 13 诊断和多节点插件 |
| 自动下载 | Ubuntu 24.04 ARM64 工具及递归依赖 | [Ubuntu Ports](https://ports.ubuntu.com/ubuntu-ports/) → `apt_arm64/`。完整请求列表见 [apt_offline.sh](scripts/apt_offline.sh) |
| 自动下载，现场编译 | [STREAM 6703f75](https://github.com/jeffhammond/STREAM/tree/6703f7504a38a8da96b353cadafa64d3c2d7a2d3)、[nvbandwidth v1.0.0](https://github.com/NVIDIA/nvbandwidth/releases/tag/v1.0.0)、[argparse v3.2](https://github.com/p-ranav/argparse/tree/v3.2) | 主存、显存、C2C 和托盘内 P2P。安装 `/usr/local/bin/stream` 和 `/usr/local/bin/nvbandwidth` |
| 自动下载，现场编译 | [perftest 24.01.0](https://ports.ubuntu.com/ubuntu-ports/pool/universe/p/perftest/perftest_24.01.0+0.38.orig.tar.gz) | 适配 CUDA 13，将 `ib_write_bw` 和 `ib_read_lat` 安装至 `/opt/gb300/bin/`，保留厂商工具 |
| 自动下载，按需编译 | [CUTLASS v4.9.1](https://github.com/NVIDIA/cutlass/tree/v4.9.1) 及[固定 FP4 内核](configs/fp4_kernel.txt) | **FP4 必测**。已有 profiler 试跑不通过时构建 SM103a 内核、主机参考实现及共享库 |
| 自动下载，备用源码 | nvloom v2.3.0、nccl-tests v2.22.0、gdrcopy v2.7、open-nvdebug v2.2.0、cuda-samples v13.5 | 保存在 `sources/`。常规通信测试用 DCGM 和 HPC 套件。需要 NVDebug 或 CUDA Samples 选测时，另行准备可执行程序 |

`offline_bundle/VENDOR_PORTAL_CHECKLIST.txt` 随下载脚本生成，列出预装版本参考，包括 R580（≥580.95.05）或 R595（595.112.13）驱动、DOCA 3.6.1 LTS 和 NVOS 版本系列。以本柜批准的完整版本为准，提前确认与镜像、CUDA 及网卡驱动相容。调度、清册、Excel 填表及报告使用 Python 标准库，无需额外安装 openpyxl。

<details>
<summary>展开软件明细和直链，核对 1 个 keyring、23 个 DCGM 包、10 份源码及 Ubuntu 工具</summary>

**`offline_bundle/debs/`**　keyring 放在此目录，下面 23 个 DCGM 包放在 `debs/dcgm/` 子目录。

- [cuda-keyring_1.1-1_all.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb)
- [dcgmi_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/dcgmi_4.8.0-2_arm64.deb)
- [libdcgm_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/libdcgm_4.8.0-2_arm64.deb)
- [nv-hostengine_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/nv-hostengine_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-python3_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-python3_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-core_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-core_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-cuda13_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-cuda13_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-proprietary_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-proprietary_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-proprietary-cuda13_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-proprietary-cuda13_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-multinode_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-multinode_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-multinode-cuda13_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-multinode-cuda13_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-dcgmproftesterkernels_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-dcgmproftesterkernels_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-cuda13-cublas_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-cuda13-cublas_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-cuda13-curand_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-cuda13-curand_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-cuda13-cusparselt_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-cuda13-cusparselt_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-cuda13-nccl_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-cuda13-nccl_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-cuda13-ubergemm2_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-cuda13-ubergemm2_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-module-config_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-module-config_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-module-diag_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-module-diag_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-module-health_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-module-health_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-module-introspect_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-module-introspect_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-module-nvswitch_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-module-nvswitch_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-module-policy_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-module-policy_4.8.0-2_arm64.deb)
- [datacenter-gpu-manager-4-module-sysmon_4.8.0-2_arm64.deb](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/datacenter-gpu-manager-4-module-sysmon_4.8.0-2_arm64.deb)

**`offline_bundle/sources/`**　浏览器保存的文件名可能不同，按下列名称存放。

- [argparse-v3.2.tar.gz](https://github.com/p-ranav/argparse/archive/refs/tags/v3.2.tar.gz)
- [perftest-24.01.0.tar.gz](https://ports.ubuntu.com/ubuntu-ports/pool/universe/p/perftest/perftest_24.01.0+0.38.orig.tar.gz)
- [nvbandwidth-v1.0.0.tar.gz](https://github.com/NVIDIA/nvbandwidth/archive/refs/tags/v1.0.0.tar.gz)
- [nvloom-v2.3.0.tar.gz](https://github.com/NVIDIA/nvloom/archive/refs/tags/v2.3.0.tar.gz)
- [cutlass-v4.9.1.tar.gz](https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.9.1.tar.gz)
- [nccl-tests-v2.22.0.tar.gz](https://github.com/NVIDIA/nccl-tests/archive/refs/tags/v2.22.0.tar.gz)
- [STREAM-6703f75.tar.gz](https://codeload.github.com/jeffhammond/STREAM/tar.gz/6703f7504a38a8da96b353cadafa64d3c2d7a2d3)
- [gdrcopy-v2.7.tar.gz](https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v2.7.tar.gz)
- [open-nvdebug-v2.2.0.tar.gz](https://github.com/NVIDIA/open-nvdebug/archive/refs/tags/nvdebug-v2.2.0-release.tar.gz)
- [cuda-samples-v13.5.tar.gz](https://github.com/NVIDIA/cuda-samples/archive/refs/tags/v13.5.tar.gz)

**`offline_bundle/apt_arm64/`**　以下是直接请求的 Ubuntu 工具包。APT 还会解析这些工具和 DCGM 所需的依赖，实际版本与数量由下载时的签名索引决定。请用脚本生成本地索引和校验清单。

```text
fio stress-ng iperf3 nvme-cli ipmitool numactl rdma-core ibverbs-utils
ethtool pciutils dmidecode openmpi-bin libopenmpi-dev gcc g++ make cmake
iproute2 iputils-ping libnuma-dev libibverbs-dev librdmacm-dev libpci-dev libibumad-dev
python3 openssh-client lshw kmod
```

</details>

### 联网下载与转运

在联网准备机的新目录中执行。以下示例用 skopeo 导出镜像，脚本优先使用已安装的 crane，其次 skopeo，最后 Docker。预留镜像未压缩 tar、压缩文件和转运副本的空间。

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates curl python3 apt-utils ubuntu-keyring openssh-client skopeo
git clone https://github.com/AuroraAsymptote/B200-validation.git gb300_accept
cd gb300_accept
git rev-parse HEAD

# 只列出下载计划，便于提前核对网络访问
bash run_gb300.sh --download --all-with-images --dry-run
```

确认实际使用的工具可以访问 [NGC](https://docs.nvidia.com/ngc/gpu-cloud/ngc-catalog-user-guide/index.html)。如需登录，先用镜像导出工具完成认证，例如 `skopeo login nvcr.io`。凭据留在准备机。下载预演不会发起网络请求，必须完成下面的实际下载与校验。

```bash
bash run_gb300.sh --download --all-with-images &&
bash run_gb300.sh --check-bundle ./offline_bundle
```

- `--all` 不含镜像。可用 `--debs`、`--sources`、`--apt`、`--images` 分项补齐。`--apt` 依赖已下载的 DCGM deb。每次补齐后都要重新运行 `--check-bundle`。
- [下载脚本](scripts/download_offline_deps.sh)列出三份镜像、各 deb 和十份源码的精确地址。[固定哈希](configs/offline.sha256)覆盖 keyring、DCGM 和源码。Ubuntu 依赖使用签名索引及空的 ARM64 dpkg 状态解析，可通过 `UBUNTU_PORTS` 指定提供同等签名索引的镜像站。
- 完整校验还会检查安装脚本、FP4 内核名、包架构、本地索引、离线依赖解析、docker-save 标签、镜像平台和各层。确认无缺项、命令退出码为 0 后再转运。已下载的镜像能否运行，还需在目标托盘验证。

在同一仓库根目录打包。`git archive` 只取已提交的代码，离线物料单独打包，便于在物料不变时更新程序。

```bash
git archive --format=tar.gz --output=../gb300_code.tar.gz HEAD &&
tar -cf ../gb300_offline.tar offline_bundle &&
(cd .. && sha256sum gb300_code.tar.gz gb300_offline.tar > gb300_install.sha256)
```

转运上级目录中的 `gb300_code.tar.gz`、`gb300_offline.tar` 和 `gb300_install.sha256`。另行保留准备机上的提交号和原始校验清单。不要遗漏现场预装项所需的安装介质。

## 现场安装与权限

### 每台计算托盘安装一次

将三个转运文件放到每台托盘的 `/srv/gb300-media/`。下例将同一版仓库安装到 `/opt/gb300_accept`。可替换为其他空目录，但 18 台必须使用**相同的绝对路径**。在授权的安装账号下执行，校验失败时停止，先核对转运文件。

```bash
cd /srv/gb300-media &&
sha256sum -c gb300_install.sha256 &&
sudo mkdir -p /opt/gb300_accept &&
sudo tar -xzf gb300_code.tar.gz -C /opt/gb300_accept &&
sudo tar -xf gb300_offline.tar -C /opt/gb300_accept
```

排空任务后，在每台托盘选择一条安装命令。普通安装与 T01 的 root 方案二选一。

```bash
cd /opt/gb300_accept
sudo bash offline_bundle/install_on_gb300.sh
```

若批准使用 root 在 **T01** 上发起 DCGM 多机诊断，T01 改用以下命令。其余 17 台仍用普通安装。

```bash
cd /opt/gb300_accept
sudo bash offline_bundle/install_on_gb300.sh --dcgm-root
```

[安装脚本](scripts/install_on_gb300.sh)验证 SHA256，仅使用包内 APT 源，先模拟安装并禁止删包。随后启用并重启 `nvidia-dcgm`、导入镜像、编译工具并试跑 FP4。`BUILD_JOBS` 控制 CUTLASS 编译并发数。若与现有 DOCA 栈冲突，先在交付系统副本上解决版本冲突，保留原厂驱动。

`--dcgm-root` 在 T01 写入 `/etc/systemd/system/nvidia-dcgm.service.d/gb300.conf`，设置 `DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1`。预检读取实际 `nv-hostengine` 服务进程的环境。只在当前 shell 设置同名变量无法配置已运行的服务。

安装结束后在每台托盘核对架构为 `aarch64`、页大小为 `65536`、GPU 四张、三个服务均为 `active`、三份镜像均为 `linux/arm64`。

```bash
uname -m
getconf PAGESIZE
nvidia-smi -L
systemctl is-active nvidia-imex nvidia-persistenced nvidia-dcgm
docker image inspect --format '{{.Os}}/{{.Architecture}} {{.RepoTags}}' \
  nvcr.io/nvidia/hpc-benchmarks:26.11 \
  nvcr.io/nvidia/pytorch:26.12-py3 \
  nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04
```

### 账号和内网

安装完成后，调度命令均在 **T01 仓库根目录**执行。使用同一个获授权的账号完成配置、预检、测试和打包。在长时间运行前可进入已安装的 tmux 会话。重启后需重新登录。

| 检查项 | 现场要求 |
|---|---|
| 主控与 SSH | T01 可免密登录 T01～T18，含自身。事先核验主机指纹并写入执行账号的 `known_hosts`。`SSH_USER` 默认为 `root`，使用非 root 账号时显式设为实际远端账号 |
| 本机和远端权限 | 能读 dmesg、BMC、NVMe SMART、EDAC、DCGM 日志和温度传感器，能执行 Docker、MPI 和 GPU 测试。解压时使用了 sudo，非 root 执行前需由管理员为该账号开通 T01 的 `configs/`、`reports/` 和 `/var/log/gb300_acceptance/` 读写权限。DCGM 服务账号也需能启动多机诊断 |
| 工具路径 | 非交互 SSH 中能找到 `nvcc`、`mpirun`、`dcgmi`、`nvbandwidth`、`stream` 和 `cutlass_profiler`。预检会比较两份 `tools/` 辅助程序的 SHA256 |
| HPC 运行方式 | 各托盘统一使用完整的原生 HPC 套件，或统一使用已导入的镜像。多机容器使用 Open MPI 5 / PRRTE，由 T01 通过 SSH 启动远端容器。主容器只读挂载 T01 执行账号的 `$HOME/.ssh`，仅使用受信任镜像，无需向其他托盘分发主控私钥 |
| 通信 | 管理网允许 SSH、MPI、DCGM 和分布式进程互通。00、03、04 使用 T01 的 TCP 29500。08 从 18515、18615、18715 起按轨道和方向分配测试端口。确认容器也能解析主机名，测试流量走隔离网络 |
| 管理面 | T01 能通过 HTTPS 读取机柜和仪表数据，私有 CA 文件可读。若启用 NVOS SSH 检查，也要能登录 9 台交换托盘 |

## 现场配置

保留示例文件，实际配置放在 T01。`cp -n` 会保留已有文件，复用部署目录时先确认旧配置属于本柜。

```bash
cd /opt/gb300_accept
umask 077
cp -n configs/hosts.txt.example configs/hosts.txt
cp -n configs/site.example.json configs/site.json
export SSH_USER="$(id -un)"  # 本例假定远端执行账号与当前账号同名
```

### 托盘清单与运行路径

编辑 [hosts.txt 模板](configs/hosts.txt.example)的副本 `configs/hosts.txt`。每行一个管理 IP 或主机名，按 T01～T18 物理顺序填满 18 行。首行必须指向当前 T01。替换所有 `192.0.2.x` 示例地址，不要追加 `slots=` 或用户名。与 IMEX、DCGM 输出使用一致的主机标识。18 台的 `hostname -s` 也要各不相同，MPI 会核对实际进程所在的主机。

在 [site.json 模板](configs/site.example.json)的副本中填写本柜的 `rack_id`、`power_modules`、`firmware`、`manual_evidence`、管理接口、`fio_dirs`、`network` 和 `meters`。保留 `baseline` 为空字符串。网卡和 NVMe 设备名、盘位、挂载目录应在 18 台上一致。

下面这些环境变量由 [common.sh](scripts/common.sh) 读取，通常可保留默认值。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `HOSTS_FILE` / `ACCEPT_CONFIG` | `configs/hosts.txt` / `configs/site.json` | 可改为受控目录中的外部配置 |
| `HPC_BENCH_DIR` / `DCGM_LOG_DIR` | `/opt/hpc-benchmarks` / `/var/log/nvidia-dcgm` | 原生 HPC 套件及 DCGM 多机日志 |
| `LOG_BASE` | `/var/log/gb300_acceptance` | T01 按会话和模块收集的原始工作日志 |
| `REPORT_DIR` | 仓库下的 `reports/` | 会话报告和最终压缩包 |
| `SESSION_ID` | 未指定时取启动时间 | 同一次验收的不同命令和重启前后必须沿用同一值 |

本文后续命令使用默认路径。若更改这些变量，复测、重启后和打包时均须恢复相同设置。

### 设备、固件与人工凭证

1. `rack_id` 填机柜唯一编号。`power_modules` 填全部整流模块序列号，按交付清册逐个登记。
2. `firmware` 填 `bios`、`bmc`、`driver`、`vbios`、`imex`、`ofed`、`cx8`、`bf3`、`nvlink`、`oob`、`psu`。每种 NVMe 型号再增加一个与 `nvme list -o json` 中 `ModelNumber` 同名的键，值为批准的固件版本。
3. 版本按完整字符串比较。`imex` 使用软件包版本且需包含驱动版本，`ofed` 对应 `ofed_info -s` 首行去掉冒号后的结果。`imex_channel` 默认为 0，核对各机 `/dev/nvidia-caps-imex-channels/channel0`。可选 `switches` 填 9 个唯一 NVOS 管理地址，额外检查版本、健康与平台信息。
4. `manual_evidence` 必须填写实际凭证编号。`backplane`、`cold_plates`、`manifold`、`boards`、`fru` 对应背板、冷板、歧管、计算板和 FRU 清册。`redundancy`、`leak_selftest`、`oob_failover`、`console` 对应供电冗余、漏液保护自检、带外切换和远程控制台。程序检查编号，现场仍需核实原件和签字。

### 机柜管理接口

交付前准备好一个实时数据入口。`rack_probe` 是 T01 上可执行程序的绝对路径，无参数，标准输出只写一个 JSON 对象。也可将 `rack_probe` 留空，填写 `nmx_url`，用 HTTPS GET 返回同一结构。两项都填时优先执行 `rack_probe`。现场程序需自行按 OEM 协议采集并映射字段，不能用静态示例或设备总数代替。

根对象含 `rack_id`、`redundancy`、`feeds`，分别对应本柜编号、`N+N`、`OK`，另有下列四个设备数组。每台设备都要有全柜唯一的 `serial`，并提供 `model`、`firmware` 和 `health`。健康、端口、风扇、服务等状态字段正常时返回 `"OK"`，缺失或未知的读数不得填为正常。

| 数组 | 数量 | 还需提供 |
|---|---|---|
| `nvlink` | 9 | `ports`、`fans`、`services` 和 `asics`。每台 2 颗 ASIC，每颗有柜内可定位的 `id`、`health`、`ports` |
| `oob` | 2 | `uplink`、`ports`、`management`、`redundancy`、`alarms` |
| `bf3` | 18 | `host` 一一对应托盘清单，型号含 B3240，`mode` 为 `DPU`，`port_count` 为 2，另有 `management`、`ports` |
| `psu` | 同 `power_modules` | `input`、`sharing`，序列号集合须与交付清单一致 |

字段校验见 [rack.py](gb300/rack.py)，实测响应归档为 `mut_headnode/rack_devices.json`。`switches` 的 SSH 查询不能替代上述管理数据。

### 盘位与测试文件

先在各托盘用 `nvme list -o json`、`lsblk` 和 `findmnt -T /` 核对物理盘与挂载点。`fio_dirs` 是三块不同控制器的命名空间及挂载目录。下例假设 `nvme0n1` 是系统盘，需按实际映射替换。

```json
[
  {"slot":"D0","device":"/dev/nvme1n1","path":"/data0/accept","allow_write":false},
  {"slot":"D1","device":"/dev/nvme2n1","path":"/data1/accept","allow_write":false},
  {"slot":"D2","device":"/dev/nvme0n1","path":"/var/lib/accept","allow_write":false}
]
```

- 交付准备时在每个目录预置可读的普通文件 `probe.bin`，实际写满至少 4 GiB。整柜共 54 份。只读测试不会代建文件。软链接、稀疏文件和只预分配未真正写入的文件均不符合要求。
- 预检核对长度与分配块数。测试时用 `findmnt` 和 `lsblk` 核对底层盘，还检查该命名空间的读取扇区增量至少 4 GiB。
- 仅获明确授权、可用空间至少 8 GiB 的 D0 或 D1 可设 `"allow_write": true`。07 在新临时目录中写入并校验。**D2、03、04、09 的 fio 始终只读。**

若交付系统尚未提供测试文件，先逐台确认挂载正确、目标目录存在、剩余空间充足并获准初始化文件。以下示例在**一块已核对的盘**上创建新文件，按实际情况逐盘替换目录。`conv=excl` 遇到同名文件会停止。已有合格文件直接复用。

```bash
probe_dir=/data0/accept
findmnt -T "$probe_dir"
df -h "$probe_dir"
```

确认上面显示的盘位与配置一致后，再在同一终端执行文件初始化。此步骤会写入 4 GiB，属于测试前的文件准备。

```bash
dd if=/dev/urandom of="$probe_dir/probe.bin" bs=4M count=1024 conv=excl,fsync status=progress
```

### 外部网络

用 `rdma link show`、`ip address`、`lspci -nn`、`nvidia-smi topo -m` 核实每台机器的网卡、接口名、端口、IP 和 GPU 所属 NUMA。`network` 共 6 个对象，每个对象表示整柜同一轨道。

| 类型 | 对象数 | 配置要求 |
|---|---|---|
| `rdma` | 4 | 4 个不同的 CX-8 设备，`use_cuda` 分别为数字 0、1、2、3。RoCE 按现场指定 `gid_index`，启用 `use_cuda_dmabuf` 前确认两个 perftest 程序均支持 |
| `tcp` | 2 | BF3 的两个物理端口，不填 `use_cuda` |

每个对象都填 `device`、`interface`、`port` 和 `addresses`。`device` 使用 `mlx5_数字`，`port` 为数字 1 或 2。六个接口名和六组设备/端口组合必须唯一。每个地址数组恰好 18 个同协议族 IP，首项为 T01，末项为 T18。**全柜 108 个测试 IP 不得重复**。下例仅展示一轨的字段和地址顺序，示例地址须替换。

```json
{
  "kind": "rdma",
  "device": "mlx5_0",
  "interface": "enp1s0f0",
  "port": 1,
  "use_cuda": 0,
  "addresses": [
    "198.51.100.1", "198.51.100.2", "198.51.100.3", "198.51.100.4", "198.51.100.5", "198.51.100.6",
    "198.51.100.7", "198.51.100.8", "198.51.100.9", "198.51.100.10", "198.51.100.11", "198.51.100.12",
    "198.51.100.13", "198.51.100.14", "198.51.100.15", "198.51.100.16", "198.51.100.17", "198.51.100.18"
  ]
}
```

### 供电液冷与告警

将 PDU、CDU 和告警数据接入 `meters`。该字段为 HTTPS 接口对象数组，可将数据分在多台仪表。每项的 `url` 不得包含用户名、密码、查询参数或片段。`fields` 的键为下表逻辑名，值为响应 JSON 中的点分路径，例如 `"rack_w": "Members.0.PowerWatts"`。

| 逻辑名 | 单位及默认正常状态 |
|---|---|
| `rack_w` | 整柜输入功率 W，包括计算、交换及其他机柜负载 |
| `in_c` / `out_c` | 供液和回液温度 °C |
| `flow` / `dp` | 流量 L/min 和压差 kPa |
| `health` / `redundancy` / `leak` | 分别为字符串 `"OK"`、`"OK"` 和布尔值 `false` |

五个数值字段各由唯一的数据源提供，在对应仪表的 `ranges` 中填写同名的 `[下限, 上限]`，使用覆盖空载至峰值的批准区间。项目不预设通用机房限值。状态编码不同时用 `expected` 指定。私有 CA 文件路径填入 `site.json` 顶层的 `ca_file`。

下例展示 `meters` 数组中一项的结构，假设一个接口返回全部读数。按现场响应替换 URL 和字段路径。将每个 `null` 换成实际批准的数值，保留占位符会导致配置检查失败。若分多个接口，分别填写各自的字段和区间。

```json
{
  "url": "https://telemetry.example.com/rack/measurements",
  "use_auth": true,
  "fields": {
    "rack_w": "Power.Watts",
    "in_c": "Cooling.SupplyC",
    "out_c": "Cooling.ReturnC",
    "flow": "Cooling.FlowLpm",
    "dp": "Cooling.DifferentialKpa",
    "health": "Status.Health",
    "redundancy": "Power.Redundancy",
    "leak": "Cooling.Leak"
  },
  "ranges": {
    "rack_w": [null, null],
    "in_c": [null, null],
    "out_c": [null, null],
    "flow": [null, null],
    "dp": [null, null]
  }
}
```

仪表需要 HTTPS Basic 认证时设置 `"use_auth": true`。`nmx_url` 和仪表共用 T01 环境中的一组凭证，勿写入 JSON、命令历史或交付包。需要时在当前 Bash 会话交互输入，重启后重新设置。

```bash
read -r -p 'REDFISH_USER > ' REDFISH_USER
read -r -s -p 'REDFISH_PASS > ' REDFISH_PASS
printf '\n'
export REDFISH_USER REDFISH_PASS
```

## 整柜执行

### 在 T01 新建一次验收会话

使用已配置好权限和仪表凭证的 Bash 会话。下列命令只在**开始新一轮验收**时执行一次。记下打印的编号，和机柜编号、代码提交号一起保存在重启后可查的值班记录中。`SESSION` 是下文命令用到的目录变量。

```bash
cd /opt/gb300_accept
export SESSION_ID="$(date +%Y%m%d_%H%M%S)"
SESSION="reports/session_$SESSION_ID"
mkdir -p "$SESSION"
printf 'SESSION_ID=%s\n' "$SESSION_ID"
```

### 预检整柜

```bash
python3 -m json.tool configs/site.json >/dev/null &&
bash run_gb300.sh --check --mode cluster --json-out "$SESSION/preflight.json"
```

同时满足以下三项再开始测试。修改配置或补装软件后，在同一会话重做预检。

- 命令退出码为 0，范围为全部 18 台计算托盘，连通托盘显示 `18/18`。仅显示 `localhost` 时检查清单路径和示例地址。
- 10 个模块均为 `READY`。若出现 `BLOCKED`，按提示检查缺项。预检覆盖托盘身份、命令、服务、镜像、辅助程序、盘和仪表首样。`00` 还会实际启动 MPI、DCGM 多机诊断和 torchrun。
- 再次确认独占机柜，监护、供电、液冷与告警处于工作状态。预检只判断启动条件，无法代替实测。

### 执行重启前的九个模块

```bash
bash run_gb300.sh --full
```

顺序为 **00 → 01 → 02 → 05 → 06 → 07 → 08 → 03 → 04**。默认 04 连续满载 12 小时。任一模块返回非零就会停止后续队列。保持终端会话，另开终端可在会话目录查看 `batch_execution_<编号>.log`，它记录批次和模块结果。正在运行的采样日志在 `/var/log/gb300_acceptance/session_<编号>/` 下。

结束后在原终端检查批次和总结，确认上述九项均为 `PASS`。此时总结缺少 09，整柜验收尚未完成。若有其他缺项或异常，按[失败后续测](#失败后续测)处理，暂缓重启。

```bash
cat "$SESSION/batch_execution_$SESSION_ID.log"
cat "$SESSION/GB300_NVL72_验收总结报告_$SESSION_ID.txt"
```

若维护窗口需分两段安排，可用 `bash run_gb300.sh --all-perf` 运行至 03，通过后在同一会话执行 `bash run_gb300.sh 04 43200`。这两条合起来与上面的 `--full` 覆盖相同，选择一条流程即可。

## 重启复验

1. 确认本轮 00 和 04 的 `run_data.json` 已保存，备份整个会话目录及实际配置。T01 的仓库、报告及日志目录必须能跨重启保留。
2. 经现场批准，按整柜操作规程完成重启，确保 **18 台计算托盘全部重启**。等待管理面、网络、挂载点、Fabric 和 IMEX 恢复。重启由现场执行，套件仅验证恢复结果。
3. 回到 T01，以原账号登录。按下面的提示输入记录的编号，例如 `20261229_083000`，不带 `session_` 前缀。恢复自定义路径、SSH 账号和[仪表认证](#供电液冷与告警)。

```bash
cd /opt/gb300_accept
read -r -p '重启前的 SESSION_ID > ' SESSION_ID
export SESSION_ID
export SSH_USER="$(id -un)"
SESSION="reports/session_$SESSION_ID"
ls "$SESSION"/00_env_inventory_*/run_data.json "$SESSION"/04_burnin_stability_*/run_data.json
```

核对两个目录属于本柜同一轮验收。文件找不到时先排查路径、挂载和编号。`baseline` 保持为空，由 09 自动读取当前会话最新的 00。**此处不要执行 `00`、`--all-perf` 或 `--full`**，否则会覆盖汇总使用的重启前基线。

```bash
bash run_gb300.sh --check --mode cluster --json-out "$SESSION/preflight_after_reboot.json" &&
bash run_gb300.sh 09
```

检查 09 的 `summary_report.txt`，确认 18 个启动 ID 均已更新，72 个 GPU UUID 和其余设备身份与重启前一致，复测全部通过。若 09 失败，保留该轮日志，按[故障定位](#故障定位)排查。

## 结果与交付

### 先复核报告

```bash
bash run_gb300.sh --report "$SESSION" &&
cat "$SESSION/GB300_NVL72_验收总结报告_$SESSION_ID.txt"
```

| 核对顺序 | 在 `reports/session_<编号>/` 下打开 | 核对内容 |
|---|---|---|
| 1 | `GB300_NVL72_验收总结报告_<编号>.md` 或 `.txt` | 范围为整柜验收，最新基线下 00～09 十项齐全，逐项看状态、缺项及关注项 |
| 2 | `GB300_NVL72_软硬件配置与版本清册_<编号>.md` 和 `.json` | 核对本柜资产、序列号、版本与人工凭证，确认重启后无丢失或替换 |
| 3 | `auto_workbook.txt` 指向的 `GB300_NVL72_验收记录表_<编号>.xlsx` 或自动更新版 | 核对硬件覆盖和红黄标记，保留签字和人工项。已被人工修改的 Excel 会保留，自动版可能另起文件名 |
| 4 | 各模块的 `summary_report.txt`、`check_details.csv`、`metrics.csv`、`run_data.json` | 分别查看初筛、逐项状态与证据路径、逐设备数值及结构化结果。空白表示缺测或不可读，不能按零处理 |
| 5 | 各模块的 `raw_logs_archive.tar.gz` | 包内模块目录下的 `mut_headnode/` 是整柜证据，`trays/*.tar.gz` 是逐托盘日志。按主机和设备编号追溯异常 |

**通过条件**为十个模块均通过，覆盖数量与实物清单一致，性能偏差和人工凭证已复核。`PASS` 只表示该模块自动初筛通过。`FAIL` 表示实测异常，`ERROR` 表示执行或采集出错，`INCOMPLETE` 表示证据不足，`SKIP` 表示跳过。必测跳过、缺项及选测明确失败都会影响通过。报告中的覆盖数仅统计取得测量值的设备。

### 重新打包并校验

在 09 和最后一次复测完成后，显式指定当前会话。`--pack` 会重新汇总并替换同一编号的旧包。以下命令全部成功才可交付。

```bash
pkg="GB300_NVL72_交付结果包_$SESSION_ID.tar.gz"
bash run_gb300.sh --pack "$SESSION" &&
(
  cd reports &&
  sha256sum -c "$pkg.sha256" &&
  tar -tzf "$pkg" >/dev/null &&
  ls -lh "$pkg" "$pkg.sha256"
)
```

**回传 T01 的以下两个文件**，保留原文件名。默认在 `/opt/gb300_accept/reports/`，与会话目录同级。

```text
GB300_NVL72_交付结果包_<编号>.tar.gz
GB300_NVL72_交付结果包_<编号>.tar.gz.sha256
```

包中含设备序列号、主机地址和运行日志，使用获批的传输渠道。同步注明机柜编号、会话编号、代码提交号和未关闭的异常。接收方将两个文件放在同一目录，对收到的 `.sha256` 文件执行 `sha256sum -c`，显示 `OK` 后再解包归档。确认接收前保留原始目录。

> **生成压缩包不代表验收通过。** `--full` 和 `--all-perf` 在普通失败后也可能自动打包。需要协助排查时，可用同一命令打包现有结果，并注明“未完成”、失败模块和现场现象。若中断时模块尚未归档，还需保留对应的原始工作日志。

## 各模块测什么

以下按执行顺序列出测试方法与项目默认值。运行参数见 [site.example.json](configs/site.example.json)，报告对照值见 [gb300_theoretical_specs.json](configs/gb300_theoretical_specs.json)。理论峰值供对照，模块是否通过以实测、完整性校验和项目阈值为准。

### 00　环境清点与多机启动

先核实清单中的 18 个地址确实对应不同托盘，再验证整柜能启动跨机任务。保留本轮硬件快照，作为后续测试和重启复验的依据。

- 核对 18 个不同的启动 ID、每台 144 个 CPU 核和至少 840 GiB 可见主存。每台 4 张 GPU，每卡至少 260,000 MiB 显存。全柜 72 个 UUID 唯一，驱动一致。
- 检查每卡 18 条 NVLink、同一非零 ClusterUUID 和相同 Clique、Fabric 状态及 IMEX 节点。检查 BMC、固件、NVMe、网卡、交换设备、电源和人工凭证。
- 在设备空闲时实际启动 72 个 MPI 进程，核对主机、本地进程号和 GPU。DCGM 调用 MNNVBandwidth 做启动抽测，目标 72 对。torchrun 每卡一个进程，校验 1～72 的 AllReduce 求和为 2,628。全量通信矩阵在 02 完成。

### 01　GPU、HBM、C2C 与整柜计算

逐卡绑定 UUID，验证算力、结果正确性和卡间一致性。再用 HPL-MxP 检查 72 卡联合求解能力。

| 测项 | 方法与默认判据 |
|---|---|
| GPU 健康 | DCGM L1 和 L4。对照测前、测后 ECC、Xid、链路和 PCIe 错误记录 |
| 稠密 GEMM | 每卡 16,384³，三轮取中位数。BF16 ≥1,250、FP8 ≥2,500、FP4 ≥6,500 TFLOP/s。BF16、FP8 另做 CPU 高精度抽样比对 |
| FP4 正确性 | 先用同一 SM103a 内核跑 1,024 × 1,024 × 1,536 的主机参考校验。核验内核名、校验状态和性能轮次。自备 profiler 需填入验证过的 `kernels.fp4` |
| 其他精度 | HPC `fp64emu2` 做正确性与性能测试，128 次迭代。另选测 TF32、原生 FP64 |
| HBM | 每卡 nvbandwidth SM copy ≥2.6 TB/s，GPU STREAM Triad ≥5.6 TB/s，分别记录 |
| Grace 与 GPU 的 C2C | GPU0、1 对应 NUMA 0，GPU2、3 对应 NUMA 1。核对主机到卡和卡到主机的 CE 带宽，单向下限 150 GB/s。另测每颗 Grace 所连双卡并发 |
| HPL-MxP | 必测 72 卡，默认 FP16、8 × 9、N=1,327,104、NB=2,048。模板还开启 18 次单托盘 2 × 2、N=294,912 和整柜 FP8 选测。复核参数、进程映射、数值残差及性能摘要 |

对必测稠密算力和 HBM copy 等逐卡指标，还检查 `(最大值 − 最小值) / 均值 ≤ 3%` 及 `最小值 / 中位数 ≥ 95%`。排查时根据 `inventory.csv` 找到主机、GPU 编号及 UUID，再看相应的逐卡日志。

### 02　NVLink 与集合通信

先找慢链路和慢卡对，再看跨托盘集合通信的正确性和带宽。四种规模分别统计，4 卡结果覆盖全部 18 台，Excel 取最慢托盘。

- 每托盘 4 卡单向 P2P 共 12 个有向对，CE 均值须 >800 GB/s。整柜 MNNVBandwidth 覆盖 5,112 个有向对，均值须 >650 GB/s。任一对低于同组中位数的 90% 都需排查。
- 4 卡逐托盘、8 卡用 T01～T02、64 卡用 T01～T16、72 卡用全柜。每种规模运行 AllReduce、AllGather、ReduceScatter、AllToAll，消息从 8 B 倍增至 16 GiB，开启正确性校验。
- 对照实际 rank、主机和 GPU 映射。跨托盘须有 MNNVL 启用证据，跨托盘 AllReduce 还需确认 NVLS 通道。8 GiB 和 16 GiB 的 AllReduce 非原地 `busbw` 须达到[对应规模参考值](gb300/modules.py)的 90%。
- 另测 NVSHMEM AlltoAll 和 NVLoom 的 `gpu-to-rack`、`pairwise`、`fabric-stress`、`all-to-one`、`multicast` 五组负载，每组默认 600 秒。

### 05　Grace CPU

每颗 Grace 先取一个核执行 5 秒 FP64 SIMD FMA，单核峰值下限 44 Gop/s。随后每台启动 144 个进程，逐核绑定并行运行 30 秒，检查核号覆盖和各通道计算结果。全柜应有 36 个单核峰值和 2,592 个逐核结果。最后运行 900 秒全核 stress-ng 矩阵运算，检查退出状态和硬件报错。

### 06　LPDDR5X 主存

每个 NUMA 节点须有 72 核和至少 420 GiB 可见内存。先用 144 线程测整托盘 STREAM，再按路用 72 线程分别访问本地和对侧内存。每路本地 Triad 至少 250 GB/s。每托盘再启动 36 个 VM 工作者，合计使用 80% 内存，以 gray 模式写入、读回校验 900 秒，核对 EDAC 不可纠正错误增量和内核 RAS 记录。

### 07　NVMe 存储

按盘位、序列号、容量和固件逐盘核对，每盘须协商到 PCIe 32 GT/s ×4，SMART 无严重告警和介质错误。默认只读模式下，对 `probe.bin` 做 1 MiB、QD32 顺序读和 4 KiB、QD64 随机读。顺序读数据盘至少 5.2 GB/s，系统盘至少 4.8 GB/s。记录随机 IOPS、平均及 P99 完成延迟。获授权的数据盘使用独立临时文件，增加顺序写、CRC32C 校验和随机写。

### 08　CX-8 与 BF3 外部网络

按清单配成 T01 ↔ T02 至 T17 ↔ T18 共 9 对。每个方向先测单端口，再同时加载四条 RDMA 或两个 TCP 端口。检查各轨实际设备、IP、GPU 亲和性、ACTIVE 状态、协商速率、掉链及不可纠正 FEC 增量。

| 端口 | 负载 | 默认判据 |
|---|---|---|
| CX-8 | GPU 缓冲区 `ib_write_bw`，默认 1 MiB | 单轨 ≥720 Gb/s，四轨合计 ≥2,880 Gb/s |
| CX-8 | `ib_read_lat`，8 B，2,000 次 | 平均延迟 ≤10 μs，记录 P99 |
| BF3 | 两口分别跑 iperf3，再并发 | 单口 ≥180 Gb/s，双口合计 ≥360 Gb/s |

`scaleout_nccl` 默认关闭。启用后增加 72 卡外部 RDMA AllReduce，需确认 NCCL 使用四条指定 IB 设备路径，走 MNNVL 或 Socket 会判失败。

### 03 和 04　峰值功耗与长稳

03 先在各托盘做 DCGM `targeted_power`，再做整柜 `mnubergemm` 120 秒脉冲，随后要求连续满载至少 600 秒。04 要求连续满载至少 43,200 秒。两项都要求当前会话的 00 已通过，启动 ID 与 UUID 未变，仪表和每台托盘的遥测正常。

- **GPU 与互联**。72 个进程每卡一个，持续执行 FP8/BF16 大矩阵 GEMM，穿插 64 MiB AllReduce。各托盘校验轮次一致，每轮检查归约结果与矩阵数值，首轮、每 256 轮和末轮做 CPU 双精度抽样比对。
- **CPU、主存和盘**。每托盘同时运行 120 个 CPU 工作者、16 个 VM 工作者和三路只读 fio。VM 合计使用 75% 内存并做 gray 校验。核对工作进程退出状态、实际时长和 I/O。
- **有效满载时间**。主控按单调时钟约每秒收集一次完整四卡帧。每卡每帧利用率 ≥80%，最近 10 个样本的平均功率达到 `gpu_min_w`，默认 1,300 W。默认和强制功率上限均按 `gpu_limit_w` 核对，默认 1,400 W。还会检查高负载平均功率。单卡空闲、无效帧、明显堆积或帧过期都会打断计时，取整柜最长连续窗口。前置诊断时间不计入。
- **看功率曲线**。`power_met_pct` 是高利用率时单样本功率达标比例，备注包含最低十样本均值和滑动均值最长连续未达标样本数。GPU 合计功率取同一时间窗口，整柜输入功率查 PDU 的 `rack_w`。
- **故障处理**。模板中 GPU、HBM、CPU 温度上限依次为 85、95、95 °C，开测前按现场批准值复核。温度或仪表越界、漏液、冗余异常、遥测失联或联合任务失败会请求停载。现场需确认负载确已停止，按现场规程处理。硬件保护和人工监护须全程有效。

04 结束后再做逐卡 GEMM 和 72 卡通信校验，检查长时间负载后能否继续正确计算与通信。

### 09　重启恢复

逐台比对新旧启动 ID、GPU UUID、网卡、盘、固件、Fabric、交换与管理设备序列号、端口映射，确认 IMEX 恢复。通过身份与空闲检查后，依次复验逐卡 GEMM、72 卡 AllReduce 和 AllToAll（至 1 GiB）、三盘只读 fio 及外部网络。任一阶段异常，先处理该阶段，后续未测项不能算通过。

## 失败后续测

**先确认人身和设备安全，并查明停止原因。** 保护停载、SSH 中断或负载状态不明时，逐台确认相关 GPU 进程、容器、DCGM 诊断、CPU 压力和 fio 已结束，检查 BMC 与仪表告警。确认允许继续后再恢复执行。

| 情况 | 处理 |
|---|---|
| 预检失败或 00 未通过 | 纠正环境和配置，重新预检，再从 00 开始 |
| 00 已通过，后续某项失败 | 使用原编号，保持托盘顺序、机柜编号、启动 ID 和 GPU UUID 不变。排除故障后从失败模块继续，复核此前结果是否仍适用 |
| 重做了 00 | 汇总只采用新 00 对应的成绩。旧目录会保留，后续各项要重新测试。更换机柜、硬件或托盘顺序时另开会话 |
| 04 后重启，09 未通过 | 对照原 00 定位未重启或设备变化的托盘，恢复后再测 09。若重新执行了 04，须在最新 04 之后完成重启复验 |
| 报告缺少模块 | 核对 `SESSION_ID`、目录、基线和各模块的 `run_data.json`。同一模块汇总取最新记录。`--report` 仅从结构化结果汇总，不会重新解析原始日志 |

例如 07 因挂载异常停止，在设备身份和基线未变的情况下修正挂载，在原终端执行下列命令。若已重新登录，先用 `export SESSION_ID=原编号` 恢复编号，设置 `SESSION="reports/session_$SESSION_ID"`，并恢复 SSH 账号、路径和仪表凭证。通过后按正常流程重启、执行 09 并打包。

```bash
bash run_gb300.sh --check --mode cluster &&
bash run_gb300.sh --run 07,08,03,04
```

单个模块脚本的返回码为 `0` 通过、`1` 未通过、`2` 初始化或参数错误、`130` 中断或保护停载。批量入口遇到普通模块失败返回 `1`，具体返回码看批次日志。遇 `130` 时直接中断，可能没有自动打包。

### 常用命令

| 在仓库根目录运行 | 用途 |
|---|---|
| `bash run_gb300.sh` | 打开交互菜单 |
| `bash run_gb300.sh --list` | 列出模块编号和结果目录前缀 |
| `bash run_gb300.sh --check-local` | 检查当前机器及离线包，不验证其他托盘 |
| `bash run_gb300.sh --check-bundle ./offline_bundle` | 仅核验离线物料及哈希 |
| `bash run_gb300.sh --check --mode cluster` | 核对主控、现场配置和全部托盘 |
| `bash run_gb300.sh 01` 或 `bash run_gb300.sh --run 05,06` | 单项测试或依次执行指定模块 |
| `bash run_gb300.sh 03 600` 或 `bash run_gb300.sh 04 43200` | 单独指定负载时长，正式验收仍需满足连续满载下限 |
| `bash run_gb300.sh --unit-test` | 运行离线回归，用模拟数据检查解析、映射、计时、归档和报告 |

## 故障定位

先读失败模块的 `summary_report.txt`，在 `check_details.csv` 找到主机、检查项及证据文件名，再到该模块原始归档中查看。主控联合任务和各托盘任务分开记录，单机通过仍要核对 `mut_headnode`。

| 现象 | 优先检查 |
|---|---|
| 下载缺包、哈希或平台不符 | 核对固定版本和目标文件名。DCGM 放在 `debs/dcgm/`，keyring 放在 `debs/`。核对 Ubuntu Ports 的 noble、noble-updates 和 noble-security 签名索引。镜像必须能按完整标签导入且为 ARM64 |
| 离线安装卡在编译或模拟装包 | 核对主机 `nvcc`、CUDA 头文件、stubs、可用内存和空间、DOCA 依赖。保留 APT 冲突信息。FP4 检查编译输出和内核全名 |
| SSH 可登录但预检失败 | 在非交互 SSH 中检查 PATH、Docker 权限和辅助程序路径。确认 IMEX、DCGM、persistenced 已启动，T01 自身也可免密连接 |
| 00 多机任务无法启动 | `mpi_ranks.log` 查主机映射和 SSH，`dcgm_launch.json` 查插件与服务账号，逐托盘 `torch_probe.log` 查端口 29500、四张卡的 UUID 和 `PROBE_OK` |
| 算力、显存或 CPU 缺数 | `gpu_diag_r4.json`、`bf16_gpu0.log`、`fp4_gpu0.log`、`HBM_stream_gpu.log` 查逐卡证据。`cpu_fma.log` 和 `core_fp64_fma_gops` 按主机与核号查遗漏 |
| 02 带宽或通信异常 | 查看 `comm_nccl_72_allreduce.log` 和同名 `.stderr`，核对进程、MNNVL、NVLS 及错误计数。全对矩阵按慢对的行列定位两端 GPU |
| 07 或 08 未通过 | `fio_D0.json` 及 `.stderr` 查底层盘和实际读扇区增量。`gpu_nic_topology.log` 和 `port_*.log` 查网卡、接口、地址、路由及 NUMA 亲和性 |
| 03 或 04 运行够久仍未通过 | 对齐 `power_dmon.log` 或 `burnin_dmon.log`、`rack_burn.log` 和 `meter_*.jsonl`，优先找首个断帧、低负载、功率不足或仪表越界时间点 |
| 09 找不到基线 | 核对 T01 的原会话编号、重启前的 00 目录、机柜编号和托盘顺序。若手填 `baseline`，它必须指向本会话最后一次通过的 00 原始 `run_data.json` |

### 原始日志判读

- NCCL 支持独立程序 `_perf` 和 HPC-Benchmarks 的 `_perf_mpi`。启动和结束记录中的算子须与任务一致。检查适用的两列错误计数，只有 AllToAll 的原地校验列允许 `N/A`。AllGather、ReduceScatter 和 AllToAll 的实际消息长度允许按进程数 × 16 字节向下对齐。
- NCCL、HPL-MxP 和 NVSHMEM 都要同时看标准输出和 `.stderr`。HPL-MxP 的 `PASSED` 必须对应带数值的残差记录，仅有性能摘要无法确认正确性。
- nvbandwidth 双向 GPU 拷贝可在同一 JSON 数组中依次给出正向、反向和合计三块矩阵。逐对核对合计后，按第三块统计双向带宽。单向 P2P 仍按有向对数量和单向阈值检查。

## 仓库目录

| 路径 | 内容 |
|---|---|
| [run_gb300.sh](run_gb300.sh) | 总入口、队列、报告与交付打包 |
| [configs/](configs/) | 托盘与现场配置模板、固定哈希、FP4 内核名、理论规格和 [Excel 模板](configs/gb300_acceptance_checklist_template.xlsx) |
| [scripts/](scripts/) | 离线下载与安装、预检、环境变量和 00～09 入口 |
| [gb300/](gb300/) | 调度、清点、诊断、压力、结果判读、清册和报表 |
| [tools/](tools/) | CPU 逐核 FMA、GPU GEMM 和整柜联合负载程序 |
| [tests/](tests/) | 离线回归测试与模拟数据 |
| `offline_bundle/`、`reports/` | 下载或执行后生成的离线物料及会话结果 |

### 工具命令参考

[DCGM diag](https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgmi/dcgmi-diag.html) · [mndiag 的 JSON 与退出码](https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgmi/dcgmi-mndiag.html) · [MNNVBandwidth](https://docs.nvidia.com/datacenter/dcgm/latest/reference/multi-node-diagnostics/mnnvbandwidth.html) · [NVLoom](https://docs.nvidia.com/datacenter/dcgm/latest/reference/multi-node-diagnostics/nvloom.html) · [mnubergemm](https://docs.nvidia.com/datacenter/dcgm/latest/reference/multi-node-diagnostics/mnubergemm.html) · [HPC Microbenchmarks](https://docs.nvidia.com/nvidia-hpc-benchmarks/Microbenchmarks.html) · [HPL-MxP](https://docs.nvidia.com/nvidia-hpc-benchmarks/HPL_MxP_benchmark.html) · [NVLink 计数器](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [NVDebug](https://docs.nvidia.com/multi-node-nvlink-systems/nvdebug-guide/command-reference.html)
