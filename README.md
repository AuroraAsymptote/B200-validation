# gb300-test · GB300 NVL72 整柜验收

**现场只登录第一台计算托盘（T01）。** 其他 17 台由 T01 统一部署和调度。下表只看顺序。首次操作从第 1 节开始，已有本版离线包和校验文件的从第 2 节开始。遇到问题看[按现象排查](docs/测试详细手册.md#故障定位)。

| 在哪里 | 执行什么 | 什么时候继续 |
|---|---|---|
| 联网电脑 | `bash run_gb300.sh --prepare` | 看到“离线包已就绪”，把列出的两个文件带到 T01 |
| T01 解压并填好托盘地址后 | `bash run_gb300.sh --deploy` | 看到“整柜部署完成 18/18” |
| T01 填好现场配置、获准开测后 | `bash run_gb300.sh --start` | 00～08 全部通过，记下测试编号，再按批准的流程重启 18 台 |
| 重启后回到 T01 | `bash run_gb300.sh --finish` | 输入原编号。复验通过后核对报告，回传结果包和校验文件 |

**预计用时**　部署完成后，从 `--start` 到 `--finish` 预计 **16～20 小时**，含 12 小时长稳、整柜重启和复验。建议预留 **24 小时**。这是按[默认测试时长](docs/测试详细手册.md#硬件覆盖和时间安排)估算的，下载、安装、等待审批和故障补测另计。

## 1. 提前下载和打包

**首次下载约 26 GB**，其中 3 个 ARM64 镜像约 24.5 GB，软件、源码和依赖约 1.5 GB。整柜只需下载一次。联网电脑建议预留 **100 GB** 可用空间，用于镜像导出、压缩和打包。

用一台能上网的 Ubuntu 24.04 电脑（x86_64 或 ARM64）。新建一个空文件夹，只放收到的那一个 ZIP。在这个文件夹里打开 Bash，首次执行下面这段。

```bash
sudo apt-get update &&
sudo apt-get install -y libarchive-tools ca-certificates curl python3 apt-utils ubuntu-keyring openssh-client skopeo &&
mkdir ~/gb300-test &&
bsdtar -xf ./*.zip --strip-components 1 -C ~/gb300-test &&
cd ~/gb300-test &&
bash run_gb300.sh --prepare
```

程序解压到 `~/gb300-test/`。脚本会下载全部镜像和软件，自动校验，再打成离线包。**看到“离线包已就绪”后，把下面两个文件复制到 T01 的 `/srv/gb300-media/`。** [目录不存在时先创建](docs/测试详细手册.md#离线包解压问题)。

- `~/gb300-test-offline.tar`
- `~/gb300-test-offline.tar.sha256`

已解压过同一版程序或下载中断，直接回到 `~/gb300-test/` 执行 `bash run_gb300.sh --prepare`。如果 NGC 要求登录，先执行 `skopeo login nvcr.io`。仍有报错见[下载失败或中断](docs/测试详细手册.md#下载失败或中断)。

**现场预装项不在下载包里。** 18 台都要提前装好 Ubuntu 24.04 ARM64（64 KiB 页）、GPU 驱动及配套 IMEX、CUDA 13 开发工具、DOCA/OFED、Docker、NVIDIA Container Toolkit、SSH 和批准的固件。版本和获取方式见[预装清单](docs/测试详细手册.md#离线依赖清单)。

**断网前还要备好本柜资料。** 配置模板里的现场信息需要自行填写。请提前拿到 18 台管理地址、盘位和网络清单、固件版本、人工凭证编号，以及[机柜实时采集接口](docs/测试详细手册.md#机柜管理接口)和[仪表接口、证书及批准的限值](docs/测试详细手册.md#供电液冷与告警)。这些信息无法通过下载脚本获取。

<details>
<summary>下载核对表（3 个镜像、软件和源码，脚本已自动检查）</summary>

下载目录是 `~/gb300-test/offline_bundle/`。**备用项也要下载，无需单独运行。** 缺文件时按[手动下载与补包](docs/测试详细手册.md#手动下载与补包)处理。

**容器镜像**　共 3 个，全部为 `linux/arm64`。

| 名称与版本 | 类型 | 预计下载量 | 文件名（在 `images/` 下） |
| --- | --- | ---: | --- |
| HPC-Benchmarks `26.11` | 计算与通信测试镜像 | 8.8 GB | `hpc-benchmarks_26.11_arm64.tar.gz` |
| PyTorch `26.12-py3` | GPU 算力与长稳镜像 | 12.8 GB | `pytorch_26.12-py3_arm64.tar.gz` |
| DCGM `4.8.0-ubuntu24.04` | 诊断工具备用镜像 | 2.9 GB | `dcgm_4.8.0-ubuntu24.04_arm64.tar.gz` |

**软件**　共 1 个密钥包、23 个 DCGM 安装包、10 份源码和 28 个 Ubuntu 工具包及其依赖。下方可展开查看包名。

| 名称 | 类型 | 目录或文件名 |
| --- | --- | --- |
| CUDA keyring | 软件源密钥包 | `debs/cuda-keyring_1.1-1_all.deb` |
| DCGM 4.8.0-2 | ARM64 安装包 | `debs/dcgm/` 下 23 个 `.deb` |
| Ubuntu 24.04 工具 | ARM64 或通用安装包 | `apt_arm64/` 下 28 个工具包及其依赖 |
| STREAM | 主存带宽源码 | `sources/STREAM-6703f75.tar.gz` |
| nvbandwidth | 显存和互联带宽源码 | `sources/nvbandwidth-v1.0.0.tar.gz` |
| argparse | nvbandwidth 编译依赖 | `sources/argparse-v3.2.tar.gz` |
| perftest | RDMA 测试源码 | `sources/perftest-24.01.0.tar.gz` |
| CUTLASS | FP4 测试源码 | `sources/cutlass-v4.9.1.tar.gz` |
| NVLoom | 互联压力测试备用源码 | `sources/nvloom-v2.3.0.tar.gz` |
| nccl-tests | 集合通信备用源码 | `sources/nccl-tests-v2.22.0.tar.gz` |
| GDRCopy | GPU 数据拷贝备用源码 | `sources/gdrcopy-v2.7.tar.gz` |
| open-nvdebug | 诊断工具备用源码 | `sources/open-nvdebug-v2.2.0.tar.gz` |
| CUDA Samples | CUDA 示例备用源码 | `sources/cuda-samples-v13.5.tar.gz` |

<details>
<summary>展开核对 23 个 DCGM 安装包</summary>

| 文件名（在 `debs/dcgm/` 下） | 类型 |
| --- | --- |
| `dcgmi_4.8.0-2_arm64.deb` | DCGM 命令行 |
| `libdcgm_4.8.0-2_arm64.deb` | DCGM 运行库 |
| `nv-hostengine_4.8.0-2_arm64.deb` | DCGM 主机服务 |
| `datacenter-gpu-manager-4-python3_4.8.0-2_arm64.deb` | Python 绑定 |
| `datacenter-gpu-manager-4-core_4.8.0-2_arm64.deb` | 核心组件 |
| `datacenter-gpu-manager-4-cuda13_4.8.0-2_arm64.deb` | CUDA 13 诊断 |
| `datacenter-gpu-manager-4-proprietary_4.8.0-2_arm64.deb` | 专有诊断组件 |
| `datacenter-gpu-manager-4-proprietary-cuda13_4.8.0-2_arm64.deb` | CUDA 13 专有诊断 |
| `datacenter-gpu-manager-4-multinode_4.8.0-2_arm64.deb` | 多节点诊断 |
| `datacenter-gpu-manager-4-multinode-cuda13_4.8.0-2_arm64.deb` | CUDA 13 多节点诊断 |
| `datacenter-gpu-manager-4-dcgmproftesterkernels_4.8.0-2_arm64.deb` | 性能分析测试内核 |
| `datacenter-gpu-manager-4-cuda13-cublas_4.8.0-2_arm64.deb` | cuBLAS 运行库 |
| `datacenter-gpu-manager-4-cuda13-curand_4.8.0-2_arm64.deb` | cuRAND 运行库 |
| `datacenter-gpu-manager-4-cuda13-cusparselt_4.8.0-2_arm64.deb` | cuSPARSELt 运行库 |
| `datacenter-gpu-manager-4-cuda13-nccl_4.8.0-2_arm64.deb` | NCCL 运行库 |
| `datacenter-gpu-manager-4-cuda13-ubergemm2_4.8.0-2_arm64.deb` | UberGEMM2 负载 |
| `datacenter-gpu-manager-4-module-config_4.8.0-2_arm64.deb` | 配置模块 |
| `datacenter-gpu-manager-4-module-diag_4.8.0-2_arm64.deb` | 诊断模块 |
| `datacenter-gpu-manager-4-module-health_4.8.0-2_arm64.deb` | 健康检查模块 |
| `datacenter-gpu-manager-4-module-introspect_4.8.0-2_arm64.deb` | 运行状态监控模块 |
| `datacenter-gpu-manager-4-module-nvswitch_4.8.0-2_arm64.deb` | NVSwitch 模块 |
| `datacenter-gpu-manager-4-module-policy_4.8.0-2_arm64.deb` | 策略模块 |
| `datacenter-gpu-manager-4-module-sysmon_4.8.0-2_arm64.deb` | 系统监控模块 |

</details>

<details>
<summary>展开核对 28 个 Ubuntu 工具包</summary>

在 `apt_arm64/` 按包名查找。例如 `fio` 对应 `fio_版本_arm64.deb`。关联依赖也在这个目录，文件总数随 Ubuntu 更新而变化。校验输出中的 `21/21` 只统计重点包，是否齐全以整条命令最后的通过提示为准。

| 软件包名 | 类型 |
| --- | --- |
| `fio` | 磁盘读写测试 |
| `stress-ng` | CPU 和内存压测 |
| `iperf3` | TCP 吞吐测试 |
| `nvme-cli` | NVMe 清点和 SMART |
| `ipmitool` | BMC 与传感器 |
| `numactl` | NUMA 拓扑和绑核 |
| `rdma-core` | RDMA 运行组件 |
| `ibverbs-utils` | IB 设备查询 |
| `ethtool` | 网卡和链路状态 |
| `pciutils` | PCIe 设备查询 |
| `dmidecode` | 主板与固件清点 |
| `openmpi-bin` | MPI 启动器 |
| `libopenmpi-dev` | MPI 开发文件 |
| `gcc` | C 编译器 |
| `g++` | C++ 编译器 |
| `make` | 构建工具 |
| `cmake` | 构建配置工具 |
| `iproute2` | 网络接口与路由 |
| `iputils-ping` | 网络连通性 |
| `libnuma-dev` | NUMA 开发文件 |
| `libibverbs-dev` | IB Verbs 开发文件 |
| `librdmacm-dev` | RDMA 连接管理开发文件 |
| `libpci-dev` | PCI 开发文件 |
| `libibumad-dev` | IB 管理报文开发文件 |
| `python3` | Python 运行环境 |
| `openssh-client` | SSH 客户端 |
| `lshw` | 硬件清点 |
| `kmod` | 内核模块工具 |

</details>

</details>

## 2. 安装、测试和回传结果

### 第一步 在 T01 部署整柜

先排空整柜任务。以下命令用**同一个普通账号**操作，解压和安装需要 `sudo`。T01 要能免密 SSH 到 18 台（含自己），已核对主机指纹，每台都能用 `sudo -n` 安装。使用 root 或无法批量授权时，见[部署与权限](docs/测试详细手册.md#现场安装与权限)。

首次解压时，确认 `/opt/gb300-test/` 尚未创建。复制整段执行，看到“解压完成”再继续。[找不到目录、校验失败或已解压过](docs/测试详细手册.md#离线包解压问题)时先看手册。

```bash
cd /srv/gb300-media &&
sha256sum -c gb300-test-offline.tar.sha256 &&
sudo mkdir /opt/gb300-test &&
sudo chown "$(id -un)" /opt/gb300-test &&
tar -xf gb300-test-offline.tar --strip-components=1 -C /opt/gb300-test &&
cd /opt/gb300-test &&
{ test -d /var/log/gb300_acceptance || sudo install -d -m 700 -o "$(id -un)" /var/log/gb300_acceptance; } &&
umask 077 &&
cp -n configs/hosts.txt.example configs/hosts.txt &&
cp -n configs/site.example.json configs/site.json &&
echo "解压完成"
```

打开 `/opt/gb300-test/configs/hosts.txt`，把示例地址换成真实管理 IP。**按 T01 到 T18 的顺序，一行一个，第一行是本机。** 保存后用当前账号执行，入口命令前不用加 `sudo`。

```bash
cd /opt/gb300-test &&
bash run_gb300.sh --deploy
```

脚本先检查 18 台，只给缺软件、镜像或工具的托盘补装。**看到“整柜部署完成 18/18”再继续。** 有失败时按托盘号查看[部署日志](docs/测试详细手册.md#部署失败或无法批量安装)，处理后重跑 `--deploy` 即可，不用重新解压。

### 第二步 填好现场配置并开测

在 T01 编辑 `/opt/gb300-test/configs/site.json`。已有本柜配置的，核对后放在这个路径。首次填写按下表逐项准备，`baseline` 留空。

| 要填哪项 | 填什么 |
|---|---|
| [设备与凭证](docs/测试详细手册.md#设备固件与人工凭证) | `rack_id` 填机柜编号，`power_modules` 填整流模块序列号，`firmware` 填批准版本并补上每种 NVMe 型号对应的固件，`manual_evidence` 填 9 项凭证编号 |
| [盘位](docs/测试详细手册.md#盘位与测试文件) | `fio_dirs` 填每台 3 块盘的设备和目录。54 块盘每块都要有实际写满至少 4 GiB 的 `probe.bin`，测试不会自动创建 |
| [网络](docs/测试详细手册.md#外部网络) | `network` 填 4 条 RDMA 和 2 条 TCP 链路，每条按 T01～T18 顺序填 18 个测试 IP，共 108 个 |
| [机柜管理](docs/测试详细手册.md#机柜管理接口) | `rack_probe` 填现场采集程序的绝对路径，或在 `nmx_url` 填实时接口地址 |
| [供电、液冷和告警](docs/测试详细手册.md#供电液冷与告警) | `meters` 填接口、字段和批准的限值。用私有证书时填写 `ca_file` |

接口需要登录时，在运行测试的终端[输入凭证](docs/测试详细手册.md#供电液冷与告警)。确认测试账号有[硬件、日志和 Docker 权限](docs/测试详细手册.md#账号和内网)。

**预检通过后会立即加压。** 确认整柜空闲、供电和液冷正常，安排好监护。长稳需要连续满载 12 小时，全程保持终端运行。

```bash
cd /opt/gb300-test &&
bash run_gb300.sh --start
```

预检出现 `BLOCKED` 时不会开测，按[预检报错](docs/测试详细手册.md#预检报错)处理后重跑 `--start`。开测后遇到普通 `[WARN]` 让队列跑完。结束时屏幕会列出每项结果、测试编号和批次返回码。

| 返回码 | 接下来做什么 |
|---|---|
| `0` | 确认 00～08 都是 `PASS`，只有 09 是 `NOT_RUN`。此时总评为 `INCOMPLETE`（9/10）。**记下测试编号或复制屏幕上的复验命令**，再安排重启 |
| `1` | 暂缓重启。查看总结报告，按[失败后续测](docs/测试详细手册.md#失败后续测)排查和补测 |
| `130` | 立即确认负载已停，检查供电、液冷及告警。排除风险、确认获准后再继续 |

### 第三步 重启后复验，回传两个文件

脚本不会自动重启。**按获批流程重启全部 18 台**，等网络、存储和 GPU 服务恢复。用原账号重新登录 T01，按需恢复[仪表凭证](docs/测试详细手册.md#供电液冷与告警)。保留整个 `reports/` 目录，不要重新跑 `--start` 或 00。

```bash
cd /opt/gb300-test &&
bash run_gb300.sh --finish
```

按提示输入重启前的测试编号，例如 `20261229_083000`。[忘了编号时先查原记录](docs/测试详细手册.md#找回测试编号)。脚本自动核对原记录、预检、执行 09、生成报告、打包并校验。

**确认“整柜自动总评”为 `PASS`、已执行 `10/10`、批次返回码为 `0`，并看到“压缩包校验通过”。** 按[结果与交付](docs/测试详细手册.md#结果与交付)核对人工凭证和报告提示后，把打印出的 `.tar.gz` 和 `.tar.gz.sha256` 两个文件一起回传。默认都在 `/opt/gb300-test/reports/`，包内已有报告、Excel 和原始日志。

若 09 未通过，按[失败后续测](docs/测试详细手册.md#失败后续测)处理。若 09 已通过，只有打包或校验失败，[单独重新打包](docs/测试详细手册.md#重新打包并校验)即可。

## 3. 注意事项

- **磁盘默认只读。** 只有明确授权的数据盘可以加测写入。
- **中途停止**时先确认负载已停，保留测试编号和报错。按[故障定位](docs/测试详细手册.md#故障定位)处理。即使失败也可能生成压缩包，不能据此判断通过。
- **备用命令不用跟着跑。** `--deploy --check-only` 只查缺项，`--check --mode cluster` 只预检。`--full`、`09` 和 `--pack` 是分步执行的备用入口，不要和上面的流程重复跑。详见[命令速查](docs/测试详细手册.md#常用命令)。

## 4. 测试覆盖范围

| 执行顺序 | 测试对象 | 主要检查内容 |
|---|---|---|
| 00 | 整柜清点 | 设备和固件是否齐全，交换托盘、管理设备和供电是否正常，72 卡能否一起启动 |
| 01 | 72 张 GPU | 逐卡诊断，测 BF16、FP8、FP4 算力、显存带宽、CPU 与 GPU 互联和整柜计算 |
| 02 | GPU 互联 | 每张卡都和其余 71 张卡通信，检查 4、8、64、72 卡的通信速度和数据正确性 |
| 05 | 36 颗 Grace CPU | 测每颗 CPU 的单核速度，逐一校验 2,592 个核，再做全核压测 |
| 06 | 主存 | 测本地和跨 CPU 内存带宽，读写校验 80% 的内存 |
| 07 | 54 块 NVMe | 查盘位、健康和链路速度，测顺序读、随机读，仅获授权的数据盘加测写入 |
| 08 | 外部网络 | 测 72 条 CX-8 链路和 36 个 BF3 端口的双向、并发吞吐，另测 RDMA 延迟 |
| 03 | 供电与液冷 | 在峰值负载下监测功耗、温度、流量、压差、漏液和供电冗余 |
| 04 | 12 小时长稳 | GPU、CPU、内存、磁盘和通信同时加压，结束后复查计算和通信 |
| 09 | 重启恢复 | 确认每台都重启过，检查设备是否丢失，复测计算、通信、磁盘和网络 |
