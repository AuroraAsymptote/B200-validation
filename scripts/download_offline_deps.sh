#!/usr/bin/env bash
# 在有外网的准备机（支持 x86_64 或 arm64 Linux）一键下载 GB300 NVL72 (Ubuntu 24.04 ARM64/SBSA) 离线测试依赖包与镜像
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OFFLINE_BUNDLE_DIR:-${REPO_ROOT}/offline_bundle}"

DO_DEBS=0
DO_SOURCES=0
DO_IMAGES=0
DO_APT=0
DRY_RUN=0

# 1. 官方联网核验直链：Ubuntu 24.04 ARM64 (SBSA) CUDA Keyring 与 DCGM 4.8.0-2 (含 multinode-cuda13) 全套离线 deb 包
SBSA_REPO="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa"
URL_CUDA_KEYRING="${SBSA_REPO}/cuda-keyring_1.1-1_all.deb"

DCGM_ARM64_DEBS=(
  "datacenter-gpu-manager-4-core_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-cuda13_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-proprietary_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-proprietary-cuda13_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-multinode_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-multinode-cuda13_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-dcgmproftesterkernels_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-cuda13-cublas_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-cuda13-curand_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-cuda13-cusparselt_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-cuda13-nccl_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-cuda13-ubergemm2_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-module-config_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-module-diag_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-module-health_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-module-introspect_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-module-nvswitch_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-module-policy_4.8.0-2_arm64.deb"
  "datacenter-gpu-manager-4-module-sysmon_4.8.0-2_arm64.deb"
)

# 2. 官方联网核验 NGC linux/arm64 镜像标签（支持 Blackwell Ultra sm_103 / CUDA 13.5 / NCCL 2.32 / NVSHMEM 3.8）
IMG_HPCB="nvcr.io/nvidia/hpc-benchmarks:26.11"
IMG_PYTORCH="nvcr.io/nvidia/pytorch:26.12-py3"
IMG_DCGM="nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04"

# 3. 官方联网核验 GitHub Release 固定版本源码包
declare -A SOURCE_URLS=(
  ["nvbandwidth-v1.0.0.tar.gz"]="https://github.com/NVIDIA/nvbandwidth/archive/refs/tags/v1.0.0.tar.gz"
  ["nvloom-v2.3.0.tar.gz"]="https://github.com/NVIDIA/nvloom/archive/refs/tags/v2.3.0.tar.gz"
  ["cutlass-v4.9.1.tar.gz"]="https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.9.1.tar.gz"
  ["nccl-tests-v2.22.0.tar.gz"]="https://github.com/NVIDIA/nccl-tests/archive/refs/tags/v2.22.0.tar.gz"
  ["STREAM-master.tar.gz"]="https://github.com/jeffhammond/STREAM/archive/refs/heads/master.tar.gz"
  ["gdrcopy-v2.7.tar.gz"]="https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v2.7.tar.gz"
  ["open-nvdebug-v2.2.0.tar.gz"]="https://github.com/NVIDIA/open-nvdebug/archive/refs/tags/nvdebug-v2.2.0-release.tar.gz"
  ["cuda-samples-v13.5.tar.gz"]="https://github.com/NVIDIA/cuda-samples/archive/refs/tags/v13.5.tar.gz"
)

APT_PACKAGES=(
  fio libaio1t64 stress-ng iperf3 nvme-cli ipmitool numactl
  perftest rdma-core ibverbs-utils ethtool pciutils dmidecode
  openmpi-bin libopenmpi-dev pdsh rasdaemon rsync tmux
  gcc g++ make cmake ninja-build libboost-program-options-dev iproute2 iputils-ping libnuma-dev
)

usage() {
  cat <<EOF
用法:
  bash scripts/download_offline_deps.sh [选项]

选项:
  --all                 下载宿主机离线 deb 包(DCGM 4.8.0-2 全套) + 全部开源基准源码 + Ubuntu 24.04 ARM64 工具包
  --all-with-images     推荐：在 --all 基础上，一并拉取并导出 3 个 NGC linux/arm64 核心测试镜像（完整物料校验）
  --debs                仅下载 CUDA ARM64 Keyring 与 DCGM 4.8.0-2 (含 multinode-cuda13) ARM64 离线 deb 包
  --sources             仅下载开源基准源码包 (nvbandwidth v1.0.0 / nvloom v2.3.0 / CUTLASS v4.9.1 / STREAM 等)
  --images              仅拉取并导出 NGC linux/arm64 容器镜像 (hpc-benchmarks:26.11 / pytorch:26.12-py3 / dcgm:4.8.0)
  --apt                 仅缓存 Ubuntu 24.04 (noble) arm64 宿主机系统工具离线 .deb 包
  --out <DIR>           指定离线包输出目录 (默认: ./offline_bundle)
  --dry-run             仅打印将要下载的链接与命令，不实际下载
  -h, --help            显示本帮助说明
EOF
}

if (( $# == 0 )); then
  DO_DEBS=1; DO_SOURCES=1; DO_APT=1
fi

while (( $# > 0 )); do
  case "$1" in
    --all) DO_DEBS=1; DO_SOURCES=1; DO_APT=1 ;;
    --all-with-images) DO_DEBS=1; DO_SOURCES=1; DO_APT=1; DO_IMAGES=1 ;;
    --debs) DO_DEBS=1 ;;
    --sources) DO_SOURCES=1 ;;
    --images) DO_IMAGES=1 ;;
    --apt) DO_APT=1 ;;
    --out)
      [[ $# -ge 2 ]] || { echo "缺少 --out 目录参数" >&2; exit 2; }
      OUT_DIR="$2"; shift ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知选项: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

fetch_url() {
  local url=$1
  local dest=$2
  echo "  -> 下载: $url"
  echo "     目标: $dest"
  if (( DRY_RUN == 1 )); then
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --retry-delay 2 -C - -o "$dest" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -c -O "$dest" "$url"
  else
    echo "错误: 需要安装 curl 或 wget" >&2
    exit 1
  fi
}

pull_arm64_image() {
  local img=$1
  local out_tar=$2
  echo "  -> 拉取 linux/arm64 容器镜像: $img"
  echo "     导出: $out_tar"
  if (( DRY_RUN == 1 )); then
    return 0
  fi
  mkdir -p "$(dirname "$out_tar")"
  if command -v crane >/dev/null 2>&1; then
    local raw_tar="${out_tar%.gz}"
    crane pull --platform linux/arm64 "$img" "$raw_tar"
    [[ "$out_tar" == *.gz ]] && gzip -f "$raw_tar"
  elif command -v skopeo >/dev/null 2>&1; then
    local raw_tar="${out_tar%.gz}"
    rm -f "$raw_tar"
    skopeo copy --override-os linux --override-arch arm64 "docker://${img}" "docker-archive:${raw_tar}:${img}"
    [[ "$out_tar" == *.gz ]] && gzip -f "$raw_tar"
  elif command -v docker >/dev/null 2>&1; then
    docker pull --platform linux/arm64 "$img"
    if [[ "$out_tar" == *.gz ]]; then
      docker save "$img" | gzip -c > "$out_tar"
    else
      docker save -o "$out_tar" "$img"
    fi
  else
    echo "错误: 拉取跨架构镜像需要 docker、crane 或 skopeo 之一" >&2
    return 1
  fi
}

write_helper_scripts() {
  (( DRY_RUN == 1 )) && return 0
  mkdir -p "$OUT_DIR"
  cat > "$OUT_DIR/VENDOR_PORTAL_CHECKLIST.txt" <<'EOF'
以下底层驱动与固件基线由整机交付方随柜预装（或从 NVIDIA 官方门户离线获取），开测前由 00_run_env.sh 自动清点核验：

1. Ubuntu Server 24.04 LTS (arm64, 64 KiB 页内核) / NVIDIA DGX OS 7+
   - https://ubuntu.com/download/server/arm

2. NVIDIA Datacenter GPU Driver R580 LTS (>= 580.95.05) 或 R595 (595.112.13) + 同版本 nvidia-imex
   - https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/

3. NVIDIA DOCA-Host / DOCA-OFED 3.6.1 LTS (arm64-sbsa, 含 CX-8/BF3 mlx5 驱动、GPUDirect RDMA、perftest)
   - https://linux.mellanox.com/public/repo/doca/latest-3.6-LTS/ubuntu24.04/arm64-sbsa/

4. NVLink Switch Tray NVOS (>= 25.02.2579 / 25.08 / 26.x，9 台交换托盘版本一致)
   - https://enterprise-support.nvidia.com/s/
EOF

  cat > "$OUT_DIR/install_on_gb300.sh" <<'EOF'
#!/usr/bin/env bash
# 在离线 GB300 计算托盘（Ubuntu 24.04 ARM64，需 sudo / root 权限）上离线安装工具包、DCGM 4.8 多节点包与容器镜像
set -euo pipefail
if [[ $EUID -ne 0 ]]; then
  echo "请使用 sudo 运行本离线安装脚本: sudo bash $0" >&2
  exit 1
fi
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$BUNDLE_DIR"
[[ $(dpkg --print-architecture) == arm64 ]] || { echo "需使用 arm64 主机"; exit 1; }
sha256sum -c SHA256SUMS
command -v docker
command -v nvcc
echo "[1/4] 核对依赖并安装系统工具及 DCGM"
packages=(./apt_arm64/*.deb ./debs/dcgm/*.deb)
apt-get --no-download --no-remove -s install "${packages[@]}"
apt-get --no-download --no-remove -y install "${packages[@]}"
systemctl enable --now nvidia-dcgm
systemctl is-active --quiet nvidia-dcgm
echo "[2/4] 导入本地容器镜像"
for img in images/*.tar*; do
  docker load -i "$img"
done
echo "[3/4] 构建 STREAM 和 nvbandwidth"
tmpdir=$(mktemp -d)
trap 'rm -rf -- "$tmpdir"' EXIT
tar -xzf sources/STREAM-master.tar.gz -C "$tmpdir"
gcc -O3 -fopenmp -DSTREAM_ARRAY_SIZE=200000000 -DNTIMES=20 "$tmpdir/STREAM-master/stream.c" -o /usr/local/bin/stream
mkdir "$tmpdir/nvb"
tar -xzf sources/nvbandwidth-v1.0.0.tar.gz --strip-components=1 -C "$tmpdir/nvb"
cmake -S "$tmpdir/nvb" -B "$tmpdir/nvb-build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$tmpdir/nvb-build" --parallel 4
install -m 755 "$tmpdir/nvb-build/nvbandwidth" /usr/local/bin/nvbandwidth
/usr/local/bin/nvbandwidth --help >/dev/null
echo "[4/4] 核对 FP4 profiler"
if ! command -v cutlass_profiler >/dev/null; then
  echo "请按手册使用离线 CUTLASS 源码构建 SM103a profiler，再运行预检" >&2
  exit 1
fi
echo "基础依赖导入完成。请逐托盘检查 helper 路径并运行 --check。"
EOF
  chmod +x "$OUT_DIR/install_on_gb300.sh"
}

echo "=========================================================================="
echo "  GB300 NVL72 离线依赖与容器镜像下载打包器 (Ubuntu 24.04 ARM64 / SBSA)"
echo "  输出目录: ${OUT_DIR}"
echo "=========================================================================="

if (( DO_DEBS == 1 )); then
  echo ""
  echo "[阶段 1] 下载 NVIDIA Ubuntu 24.04 ARM64 (SBSA) Keyring 与 DCGM 4.8.0-2 全套离线 deb 包..."
  fetch_url "$URL_CUDA_KEYRING" "${OUT_DIR}/debs/cuda-keyring_1.1-1_all.deb"
  for deb_name in "${DCGM_ARM64_DEBS[@]}"; do
    fetch_url "${SBSA_REPO}/${deb_name}" "${OUT_DIR}/debs/dcgm/${deb_name}"
  done
fi

if (( DO_SOURCES == 1 )); then
  echo ""
  echo "[阶段 2] 下载开源基准与诊断源码归档包 (固定 Release 标签)..."
  for fname in $(printf '%s\n' "${!SOURCE_URLS[@]}" | sort); do
    fetch_url "${SOURCE_URLS[$fname]}" "${OUT_DIR}/sources/${fname}"
  done
fi

if (( DO_APT == 1 )); then
  echo ""
  echo "[阶段 3] 缓存 Ubuntu 24.04 (noble) arm64 宿主机工具 .deb 包..."
  if (( DRY_RUN == 1 )); then
    echo "  -> [DRY-RUN] 将缓存 arm64 APT 包: ${APT_PACKAGES[*]}"
  else
    mkdir -p "${OUT_DIR}/apt_arm64"
    host_arch=$(uname -m)
    if command -v docker >/dev/null 2>&1; then
      echo "  当前主机为 ${host_arch}，通过 Docker (ubuntu:24.04 linux/arm64) 递归下载 ARM64 deb 依赖..."
      docker run --rm --platform linux/arm64 -v "${OUT_DIR}/apt_arm64:/out" ubuntu:24.04 bash -c "
        set -e
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -y
        apt-get install -y --download-only -o Dir::Cache::archives=/out ${APT_PACKAGES[*]}
        rm -f /out/lock /out/partial/* 2>/dev/null || true
        rmdir /out/partial 2>/dev/null || true
      "
    else
      echo "递归下载依赖需可运行 linux/arm64 Ubuntu 24.04 的 Docker" >&2
      exit 1
    fi
  fi
fi

if (( DO_IMAGES == 1 )); then
  echo ""
  echo "[阶段 4] 拉取并导出 NGC linux/arm64 容器镜像..."
  pull_arm64_image "$IMG_HPCB" "${OUT_DIR}/images/hpc-benchmarks_26.11_arm64.tar.gz"
  pull_arm64_image "$IMG_PYTORCH" "${OUT_DIR}/images/pytorch_26.12-py3_arm64.tar.gz"
  pull_arm64_image "$IMG_DCGM" "${OUT_DIR}/images/dcgm_4.8.0-ubuntu24.04_arm64.tar.gz"
fi

write_helper_scripts

if (( DRY_RUN == 0 )); then
  echo ""
  echo "[阶段 5] 生成 SHA256SUMS 校验清单并执行齐套性核验..."
  (
    cd "$OUT_DIR"
    rm -f SHA256SUMS
    mkdir -p debs sources images apt_arm64
    find debs sources images apt_arm64 install_on_gb300.sh -type f -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS
  )
  if (( DO_DEBS && DO_SOURCES && DO_IMAGES && DO_APT )); then
    bash "${SCRIPT_DIR}/check_env.sh" --mode bundle --bundle-dir "$OUT_DIR" --verify-hash
  else
    echo "仅完成选定部分，不能作为齐套交付。请用 --check-bundle 复核。"
  fi
fi
