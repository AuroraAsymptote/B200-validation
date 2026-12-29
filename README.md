# GB300 NVL72 整柜验收

一柜 **18 台计算托盘、36 颗 Grace CPU、72 张 GPU**。第一台托盘 **T01** 兼任主控。每台安装一次，之后从 T01 启动整柜测试。完整配置、验收标准和排障见[测试详细手册](docs/测试详细手册.md)。

## 1. 提前下载与存放位置

| 类别 | 准备内容 | 存放位置 |
|---|---|---|
| 镜像，脚本下载 | ARM64 版 HPC-Benchmarks 26.11、PyTorch 26.12-py3、DCGM 4.8.0-ubuntu24.04 | `offline_bundle/images/` |
| 软件，脚本下载 | DCGM 4.8.0-2、Ubuntu 工具及依赖、STREAM、nvbandwidth、perftest、CUTLASS 等源码 | `offline_bundle/` 下的 `debs/`、`apt_arm64/`、`sources/` |
| 系统软件，提前预装 | Ubuntu 24.04 ARM64（64 KiB 页）、GPU 驱动及配套 IMEX、CUDA 13 开发工具、DOCA/OFED、Docker、NVIDIA Container Toolkit、SSH 和批准的固件 | 全部 18 台托盘 |

在**联网的 Ubuntu 24.04 准备机**（x86_64 或 ARM64）执行。如 NGC 需要认证，安装 skopeo 后先用 `skopeo login nvcr.io` 登录，再运行下载脚本。完整版本和下载地址见[离线依赖清单](docs/测试详细手册.md#离线依赖清单)。

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates curl python3 apt-utils ubuntu-keyring openssh-client skopeo
git clone https://github.com/AuroraAsymptote/B200-validation.git gb300_accept
cd gb300_accept
bash run_gb300.sh --download --all-with-images &&
bash run_gb300.sh --check-bundle ./offline_bundle
```

校验通过后，在同一目录打包。将上级目录生成的 **`gb300_code.tar.gz`、`gb300_offline.tar`、`gb300_install.sha256`** 放到每台托盘的 `/srv/gb300-media/`。

```bash
git archive --format=tar.gz --output=../gb300_code.tar.gz HEAD &&
tar -cf ../gb300_offline.tar offline_bundle &&
(cd .. && sha256sum gb300_code.tar.gz gb300_offline.tar > gb300_install.sha256)
```

## 2. 安装、运行与权限

- **安装需要 root 或 sudo**。安装脚本会重启 DCGM 服务。
- **测试可以用非 root 账号**。须能运行 Docker 和 GPU 测试，读取 BMC、NVMe、内核及 DCGM 日志，写入配置、报告及日志目录。
- **T01 必须能免密 SSH 到全部 18 台，含自身**。下例假设各机执行账号同名，详见[账号和内网](docs/测试详细手册.md#账号和内网)。

### 每台托盘安装一次

排空任务后执行。若获准用 root 发起测试，**仅在 T01** 将最后一条命令改为 `sudo bash offline_bundle/install_on_gb300.sh --dcgm-root`。

```bash
cd /srv/gb300-media &&
sha256sum -c gb300_install.sha256 &&
sudo mkdir -p /opt/gb300_accept &&
sudo tar -xzf gb300_code.tar.gz -C /opt/gb300_accept &&
sudo tar -xf gb300_offline.tar -C /opt/gb300_accept &&
cd /opt/gb300_accept &&
sudo bash offline_bundle/install_on_gb300.sh
```

### 在 T01 配置并预检

```bash
cd /opt/gb300_accept
umask 077
cp -n configs/hosts.txt.example configs/hosts.txt
cp -n configs/site.example.json configs/site.json
```

按[现场配置](docs/测试详细手册.md#现场配置)填写两个文件。`hosts.txt` 按 T01～T18 顺序每行一个管理地址。`site.json` 填本柜资产、固件、凭证编号、盘位、网络、管理接口和仪表。需要认证时按[仪表说明](docs/测试详细手册.md#供电液冷与告警)设置环境变量。

```bash
export SSH_USER="$(id -un)"
export SESSION_ID="$(date +%Y%m%d_%H%M%S)"
echo "请记录本次 SESSION_ID=$SESSION_ID"
bash run_gb300.sh --check --mode cluster
```

### 在 T01 启动整柜测试

记下 `SESSION_ID`。预检通过且显示 **18/18 台连通、10 个模块均为 `READY`** 后，在同一终端运行总入口，无需逐个启动子脚本。

```bash
bash run_gb300.sh --full
```

### 重启后复验并回传结果

`--full` 跑到 04 为止。确认 `reports/session_<编号>/` 的总结报告中 **00～08 九项均为 `PASS`**，保存会话目录，再按获批流程重启全部 18 台。脚本不会自动重启。

恢复后用原账号登录 T01，重新设置所需的仪表凭证。输入重启前记录的编号，**不要重跑 00 或 `--full`**。

```bash
cd /opt/gb300_accept
export SSH_USER="$(id -un)"
read -r -p '重启前的 SESSION_ID（不带 session_）> ' SESSION_ID
export SESSION_ID
SESSION="reports/session_$SESSION_ID"
bash run_gb300.sh --check --mode cluster &&
bash run_gb300.sh 09 &&
cat "$SESSION/GB300_NVL72_验收总结报告_$SESSION_ID.txt"
```

确认十项全部通过、硬件无缺测并复核人工凭证后，在同一终端[重新打包并校验](docs/测试详细手册.md#结果与交付)。

```bash
pkg="GB300_NVL72_交付结果包_$SESSION_ID.tar.gz"
bash run_gb300.sh --pack "$SESSION" &&
(cd reports && sha256sum -c "$pkg.sha256" && tar -tzf "$pkg" >/dev/null && ls -lh "$pkg" "$pkg.sha256")
```

**回传 T01 上 `/opt/gb300_accept/reports/` 中最后列出的两个文件**，即结果包 `.tar.gz` 和校验文件 `.tar.gz.sha256`。重启前自动生成的包缺少 09。

## 3. 注意事项

- 提前安排整柜独占和现场监护，核准供电、液冷、温度及保护阈值。长稳需连续满载 **12 小时**，其他测试、安装和重启另留时间。
- 开测前为 54 块盘各准备一份[实际写满至少 4 GiB 的测试文件](docs/测试详细手册.md#盘位与测试文件) `probe.bin`，配好 108 个测试 IP 和实时管理、供电、液冷接口。磁盘测试默认只读，系统盘不做写入测试。
- 发现告警、失联或保护停载时，先确认负载停止。保留原会话，按[故障定位](docs/测试详细手册.md#故障定位)和[失败后续测](docs/测试详细手册.md#失败后续测)处理。压缩包生成成功不代表测试通过，回传故障包时注明未完成项。

## 4. 测试覆盖范围

| 执行顺序 | 测试对象 | 主要检查内容 |
|---|---|---|
| 00 | 整柜清点与多机启动 | 硬件、固件、交换托盘、BMC、供电和管理设备，实际启动 MPI、DCGM 和 72 卡 torchrun |
| 01 | 72 张 GPU | 逐卡健康、BF16/FP8/FP4 算力、HBM 显存、CPU 与 GPU 互联、整柜 HPL-MxP |
| 02 | NVLink 与集合通信 | 5,112 个有向卡对，4/8/64/72 卡 NCCL、NVSHMEM 和 NVLoom 压力 |
| 05 | 36 颗 Grace CPU | 每颗单核峰值、2,592 核逐核验算、全核矩阵压测 |
| 06 | LPDDR5X 主存 | 本地、跨路和双路带宽，80% 内存读写校验及硬件错误 |
| 07 | 54 块 NVMe | 盘位、SMART、PCIe、顺序读与随机读，仅获授权的数据盘增加写测 |
| 08 | 外部网络 | 72 条 CX-8 RDMA 链路的吞吐与延迟、36 个 BF3 端口的 TCP 吞吐、双向及并发测试 |
| 03 | 峰值功耗与液冷 | 脉冲和持续满载，监测功率、温度、流量、压差、漏液及冗余 |
| 04 | 12 小时整柜长稳 | GPU、通信、CPU、内存和磁盘同时加压，结束后复验计算和通信 |
| 09 | 重启恢复 | 逐台确认已重启，核对设备、Fabric、IMEX，复测计算、通信、磁盘和网络 |
