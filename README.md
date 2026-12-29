# gb300-test · GB300 NVL72 整柜验收

**联网电脑下载一次 → 只在第一台托盘（T01）批量部署 18 台 → 启动整柜测试 → 重启后复验 → 回传两个文件。**

正常验收按第 1、2 节从上到下做。重启前跑 `--full`，重启后跑 `09`。第 4 节列出的测试会自动执行，无需逐项启动。配置和排障可查[测试详细手册](docs/测试详细手册.md)。

## 1. 提前下载和打包

### 在联网电脑上解压程序

用一台能上网的 Ubuntu 24.04 电脑（x86_64 或 ARM64）。新建一个空文件夹，**只放收到的那一个 ZIP**，在这个文件夹里打开 Bash，执行下面这段。

```bash
sudo apt-get update &&
sudo apt-get install -y libarchive-tools ca-certificates curl python3 apt-utils ubuntu-keyring openssh-client skopeo &&
mkdir ~/gb300-test &&
bsdtar -xf ./*.zip --strip-components 1 -C ~/gb300-test &&
cd ~/gb300-test &&
bash run_gb300.sh --list
```

看到 00～09 共 10 项，说明程序已解压到 **`~/gb300-test/`**。不管 ZIP 最外层的文件夹叫什么，入口都是 `~/gb300-test/run_gb300.sh`。已解压好同一版程序的，直接从下一步开始。

### 下载镜像和软件

在这台电脑上执行下面的命令。如果 NGC 要求登录，先执行 `skopeo login nvcr.io`。

```bash
cd ~/gb300-test &&
bash run_gb300.sh --download --all-with-images &&
echo "下载完成，校验通过"
```

**看到最后一行“下载完成，校验通过”再打包。** 脚本会自动检查文件、镜像和依赖。没看到这句话，先看报错，按[下载失败或中断](docs/测试详细手册.md#下载失败或中断)处理。不用重新解压。

### 下载核对表

下载目录是 `~/gb300-test/offline_bundle/`。上面的命令会下载表内所有文件。**备用项也要下载，无需单独运行。** 缺文件时按[手动下载与补包](docs/测试详细手册.md#手动下载与补包)处理。

**容器镜像**　共 3 个，全部为 `linux/arm64`。

| 名称与版本 | 类型 | 文件名（在 `images/` 下） |
| --- | --- | --- |
| HPC-Benchmarks `26.11` | 计算与通信测试镜像 | `hpc-benchmarks_26.11_arm64.tar.gz` |
| PyTorch `26.12-py3` | GPU 算力与长稳镜像 | `pytorch_26.12-py3_arm64.tar.gz` |
| DCGM `4.8.0-ubuntu24.04` | 诊断工具备用镜像 | `dcgm_4.8.0-ubuntu24.04_arm64.tar.gz` |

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

在 `apt_arm64/` 按包名查找。例如 `fio` 对应 `fio_版本_arm64.deb`。关联依赖也在这个目录，文件总数随 Ubuntu 更新而变化。 校验输出中的 `21/21` 只统计重点包，是否齐全以整条命令最后的通过提示为准。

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

**现场预装项不在下载包里。** 18 台都要提前装好 Ubuntu 24.04 ARM64（64 KiB 页）、GPU 驱动及配套 IMEX、CUDA 13 开发工具、DOCA/OFED、Docker、NVIDIA Container Toolkit、SSH 和批准的固件。版本和获取方式见[预装清单](docs/测试详细手册.md#离线依赖清单)。

**单独复查（备用）**　完整下载已经自动校验过。若不确定是否下齐，运行下面这段，看到“离线包复核通过”即可。

```bash
cd ~/gb300-test &&
bash run_gb300.sh --check-bundle ./offline_bundle &&
echo "离线包复核通过"
```

### 把程序和依赖一起带到现场

下载校验通过后，在联网电脑执行下面这段。它会把整个 `gb300-test/` 目录打成一个离线包。

```bash
cd ~ &&
tar -cf gb300-test-offline.tar gb300-test &&
sha256sum gb300-test-offline.tar > gb300-test-offline.tar.sha256 &&
ls -lh gb300-test-offline.tar gb300-test-offline.tar.sha256
```

把 **`gb300-test-offline.tar` 和 `gb300-test-offline.tar.sha256`** 复制到第一台计算托盘（T01）的 `/srv/gb300-media/`。**只给 T01 传这一份，其他 17 台由 T01 自动分发。**

## 2. 安装、测试和回传结果

### 第一步 在 T01 部署整柜

**只登录 T01。** 先排空整柜任务。下例使用同名普通账号，要求从 T01 免密 SSH 到 18 台（含自己），已核对主机指纹，且每台都能免密执行安装所需的 `sudo` 命令。用 root 跑测试或无法批量授权时，见[部署与权限](docs/测试详细手册.md#现场安装与权限)。

首次部署，确认 T01 的 `/opt/gb300-test/` 为空或尚未创建。执行下面这段，看到 `OK` 和“解压完成”再继续。

```bash
cd /srv/gb300-media &&
sha256sum -c gb300-test-offline.tar.sha256 &&
sudo mkdir -p /opt &&
sudo tar --no-same-owner -xf gb300-test-offline.tar -C /opt &&
cd /opt/gb300-test &&
test -f run_gb300.sh &&
echo "解压完成"
```

在同一个终端准备配置文件。以下命令给当前账号开通 T01 配置和报告目录的写权限。

```bash
cd /opt/gb300-test &&
sudo mkdir -p reports &&
sudo chown "$(id -un)" configs reports &&
umask 077 &&
cp -n configs/hosts.txt.example configs/hosts.txt &&
cp -n configs/site.example.json configs/site.json
```

打开 `configs/hosts.txt`，把示例地址全部替换成实际管理 IP。**按 T01 到 T18 的顺序，一行一个，第一行是本机。** 保存后执行下面这段。

```bash
cd /opt/gb300-test
export SSH_USER="$(id -un)"
bash run_gb300.sh --deploy
```

程序先检查 18 台，再补装缺少的软件、镜像和工具。**已就绪的托盘自动跳过。** 看到 **“整柜部署完成 18/18”** 再继续。若报错，按屏幕上的托盘号查看 `reports/deploy_*/` 下的日志，处理后重跑上面这段即可，无需重新解压。

只想先看缺什么时，用 `bash run_gb300.sh --deploy --check-only`。正常部署已包含检查，无需单独跑。

### 第二步　在 T01 填现场配置，检查能不能开跑

继续使用同一账号。测试账号要能运行 Docker、读取硬件信息和系统日志，并能写入 `/var/log/gb300_acceptance/`，详见[账号和内网](docs/测试详细手册.md#账号和内网)。

打开 `configs/site.json`，按[配置示例](docs/测试详细手册.md#现场配置)填机柜和固件信息、凭证编号、盘位、网络、管理接口和仪表。需要登录仪表时先[输入账号和密码](docs/测试详细手册.md#供电液冷与告警)。

预检前备好 108 个测试 IP、实时管理和仪表接口。54 块盘每块放一份[实际写满至少 4 GiB 的 `probe.bin`](docs/测试详细手册.md#盘位与测试文件)。

```bash
bash run_gb300.sh --check --mode cluster && echo "整柜预检通过"
```

应看到 **18/18 台连通、10 个模块均为 `READY`、最后一行“整柜预检通过”**。有 `BLOCKED` 就按该行提示补齐，再跑这段预检。

### 第三步　T01 一次跑完重启前的 9 项

确认整柜空闲、供电和液冷正常，并安排好监护。在刚才的终端执行，**记下屏幕上的测试编号**，重启后要用。长稳测试需要连续满载 12 小时，请保持终端运行。

```bash
export SESSION_ID="$(date +%Y%m%d_%H%M%S)"
echo "本次测试编号 $SESSION_ID"
rc=0
bash run_gb300.sh --full || rc=$?
echo "批次返回码 $rc"
sed -n '/模块完成情况/,+10p' "reports/session_$SESSION_ID/GB300_NVL72_验收总结报告_$SESSION_ID.txt"
```

**普通失败会继续跑。** 遇到 `[WARN]` 让队列跑完。前置条件不满足的项目记为 `SKIP`，不受影响的测试继续。例如 07 失败仍会执行 08，03 和 04 会分别检查整柜基线、仪表和联合负载条件。安全保护或人工中断会停止后续队列。

| 返回码 | 接下来做什么 |
|---|---|
| `0` | 核对 00～08 都是 `PASS`，只有 09 是 `NOT_RUN`，再安排重启。此时总评仍为 `INCOMPLETE` |
| `1` | 在总结报告中查看失败、缺测和跳过的项目、托盘及原因。按[失败后续测](docs/测试详细手册.md#失败后续测)排查和补测，暂缓重启 |
| `130` | 立即确认负载已停，检查供电、液冷及告警。排除风险、确认获准后再继续 |

保留整个 `reports/` 目录。即使批次未通过，也可能生成压缩包。先不要回传重启前的包。

### 第四步　重启全部 18 台，回到 T01 做最后一项

脚本不会重启机器。按获批流程完成重启，等网络、存储和 GPU 服务恢复。用原账号登录 T01，按需重新输入[仪表凭证](docs/测试详细手册.md#供电液冷与告警)。**不要再跑 `--full` 或 00**，否则要从头测。

```bash
cd /opt/gb300-test
export SSH_USER="$(id -un)"
read -r -p '输入重启前的测试编号，例如 20261229_083000 > ' SESSION_ID
export SESSION_ID
SESSION="reports/session_$SESSION_ID"
ls "$SESSION"/00_env_inventory_*/run_data.json "$SESSION"/04_burnin_stability_*/run_data.json
```

确认列出了 00 和 04 的记录。若提示找不到文件，先核对编号和目录。找到后在同一终端执行。

```bash
bash run_gb300.sh --check --mode cluster &&
bash run_gb300.sh 09 &&
grep '整柜自动总评' "$SESSION/GB300_NVL72_验收总结报告_$SESSION_ID.txt"
```

### 第五步　T01 打包，回传两个文件

查看“整柜自动总评”这一行。确认 **`PASS` 且已执行 `10/10` 模块**，按[结果与交付](docs/测试详细手册.md#结果与交付)核对人工凭证和报告提示后，在同一终端执行。

```bash
pkg="GB300_NVL72_交付结果包_$SESSION_ID.tar.gz"
bash run_gb300.sh --pack "$SESSION" &&
(cd reports && sha256sum -c "$pkg.sha256" && tar -tzf "$pkg" >/dev/null &&
echo "校验通过，请回传以下两个文件" && realpath "$pkg" "$pkg.sha256")
```

最后会打印两个完整路径，默认都在 **`/opt/gb300-test/reports/`**。把列出的 `.tar.gz` 结果包和 `.tar.gz.sha256` 校验文件一起回传。报告、Excel 和原始日志已装在包里。

## 3. 注意事项

- **留足时间。** 12 小时只算长稳，其他测试和重启另计。磁盘默认只读，只有明确授权的数据盘可以加测写入。
- **中途停止**时先确认负载已停，保留测试编号和报错。按[故障定位](docs/测试详细手册.md#故障定位)和[失败后续测](docs/测试详细手册.md#失败后续测)处理。即使失败也可能生成压缩包，不能据此判断通过。
- **备用命令不用跟着跑。** `--check-bundle` 只用于单独复查下载，`--run` 用于补测，`--report` 用于重新生成报告。`--all-perf` 只跑到 03，不能代替 `--full`。其他用法见[命令速查](docs/测试详细手册.md#常用命令)。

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
