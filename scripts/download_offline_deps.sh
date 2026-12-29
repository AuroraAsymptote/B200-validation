#!/usr/bin/env bash
# 在有外网的准备机（支持 x86_64 或 arm64 Linux）一键下载 GB300 NVL72 (Ubuntu 24.04 ARM64/SBSA) 离线测试依赖包
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OFFLINE_BUNDLE_DIR:-${REPO_ROOT}/offline_bundle}"

DO_DEBS=0
DO_SOURCES=0
DO_IMAGES=0
DO_APT=0
DRY_RUN=0

# 官方直链（全部面向 GB300 Grace-Blackwell Ubuntu 24.04 ARM64 / SBSA）
URL_CUDA_KEYRING="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb"
URL_HPCB_DEB="https://developer.download.nvidia.com/compute/hpc-benchmarks/26.11/local_installers/nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb"
URL_HPCB_MD5="https://developer.download.nvidia.com/compute/hpc-benchmarks/26.11/local_installers/nvidia-hpc-benchmarks-26.11.md5sum.txt"

IMG_HPCB="nvcr.io/nvidia/hpc-benchmarks:26.11"
IMG_DCGM="nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04"

declare -A SOURCE_URLS=(
  ["nvbandwidth-v1.0.0.tar.gz"]="https://github.com/NVIDIA/nvbandwidth/archive/refs/tags/v1.0.0.tar.gz"
  ["STREAM-master.tar.gz"]="https://github.com/jeffhammond/STREAM/archive/refs/heads/master.tar.gz"
  ["cutlass-main.tar.gz"]="https://github.com/NVIDIA/cutlass/archive/refs/heads/main.tar.gz"
  ["gdrcopy-v2.7.tar.gz"]="https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v2.7.tar.gz"
  ["open-nvdebug-v2.2.0.tar.gz"]="https://github.com/NVIDIA/open-nvdebug/archive/refs/tags/nvdebug-v2.2.0-release.tar.gz"
  ["cuda-samples-v13.5.tar.gz"]="https://github.com/NVIDIA/cuda-samples/archive/refs/tags/v13.5.tar.gz"
  ["nccl-tests-master.tar.gz"]="https://github.com/NVIDIA/nccl-tests/archive/refs/heads/master.tar.gz"
)

APT_PACKAGES=(
  fio libaio1t64 stress-ng iperf3 nvme-cli ipmitool numactl
  perftest rdma-core ibverbs-utils ethtool pciutils
  openmpi-bin libopenmpi-dev pdsh rasdaemon rsync tmux
  gcc g++ make cmake ninja-build libboost-program-options-dev
)

usage() {
  cat <<EOF
用法:
  bash scripts/download_offline_deps.sh [选项]

选项:
  --all                 下载 NVIDIA ARM64 离线 deb 包 + 全部开源基准源码 + Ubuntu 24.04 ARM64 工具包（默认）
  --all-with-images     在 --all 基础上，额外拉取并导出 NGC linux/arm64 容器镜像（约 10+ GB）
  --debs                仅下载 CUDA ARM64 Keyring 与 HPC-Benchmarks 26.11 ARM64 裸机离线包 (1.85 GB)
  --sources             仅下载开源基准与诊断工具源码包 (STREAM / nvbandwidth / CUTLASS / GDRCopy / NVDebug 等)
  --images              仅拉取并导出 NGC linux/arm64 容器镜像 (支持 crane / skopeo / docker)
  --apt                 仅缓存 Ubuntu 24.04 (noble) arm64 系统工具离线 .deb 包 (本机 arm64 或通过 docker)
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
以下系统/固件组件通常由整机交付方预装，或需登录 NVIDIA 企业支持门户 / 开发者门户按精确版本下载：

1. Ubuntu Server 24.04 LTS (ARM64, 64KB 页 HWE 内核) / NVIDIA DGX OS
   - https://ubuntu.com/download/server/arm
   - https://enterprise-support.nvidia.com/s/

2. NVIDIA Datacenter GPU Driver R580+ & nvidia-imex (arm64-sbsa, 推荐 >= 580.167.08, 18 托盘一致)
   - https://developer.nvidia.com/datacenter-driver-downloads
   - CUDA APT 源:https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/

3. CUDA Toolkit 13.0.2+ & DCGM 4.8+ (含 datacenter-gpu-manager-4-cuda13 与 datacenter-gpu-manager-4-multinode-cuda13)
   - https://developer.nvidia.com/cuda-downloads
   - https://docs.nvidia.com/datacenter/dcgm/latest/installation.html

4. NVIDIA DOCA-Host / DOCA-OFED >= 3.2.1 LTS (arm64-sbsa, 含 CX-8/BF3 驱动、mlxfwmanager、perftest)
   - https://developer.nvidia.com/doca-downloads
   - https://linux.mellanox.com/public/repo/doca/latest/ubuntu24.04/arm64-sbsa/

5. NVSwitch OS (NVOS >= 25.02.4354, 运行于 9 台 NVLink Switch 托盘)
   - https://enterprise-support.nvidia.com/s/
EOF

  cat > "$OUT_DIR/install_on_gb300.sh" <<'EOF'
#!/usr/bin/env bash
# 在离线 GB300 计算托盘（Ubuntu 24.04 ARM64）上安装已下载的离线包与编译 STREAM / nvbandwidth
set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/4] 安装 Ubuntu 24.04 ARM64 离线工具包 (apt_arm64/*.deb)..."
if compgen -G "${BUNDLE_DIR}/apt_arm64/*.deb" >/dev/null 2>&1; then
  dpkg -i "${BUNDLE_DIR}"/apt_arm64/*.deb || apt-get -f install -y --no-download || true
fi

echo "[2/4] 安装 HPC-Benchmarks 26.11 ARM64 本地离线仓库..."
if compgen -G "${BUNDLE_DIR}/debs/nvidia-hpc-benchmarks-local-repo-*.deb" >/dev/null 2>&1; then
  dpkg -i "${BUNDLE_DIR}"/debs/nvidia-hpc-benchmarks-local-repo-*.deb
  cp -f /var/nvidia-hpc-benchmarks-local-repo-*/nvidia-hpc-benchmarks-*-keyring.gpg /usr/share/keyrings/ 2>/dev/null || true
  apt-get update -o Dir::Etc::sourcelist="sources.list.d/nvidia-hpc-benchmarks-local.list" \
                 -o Dir::Etc::sourceparts="-" -o APT::Get::List-Cleanup="0" || true
  apt-get install -y --no-download nvidia-hpc-benchmarks || true
fi

echo "[3/4] 导入可选容器镜像 (images/*.tar*)..."
if command -v docker >/dev/null 2>&1 && compgen -G "${BUNDLE_DIR}/images/*.tar*" >/dev/null 2>&1; then
  for img in "${BUNDLE_DIR}"/images/*.tar*; do
    echo "  docker load < $img"
    if [[ "$img" == *.gz ]]; then gunzip -c "$img" | docker load; else docker load -i "$img"; fi
  done
fi

echo "[4/4] 编译安装 OpenMP STREAM (/usr/local/bin/stream)..."
if [[ -f "${BUNDLE_DIR}/sources/STREAM-master.tar.gz" ]] && command -v gcc >/dev/null 2>&1; then
  tmpdir=$(mktemp -d)
  tar -xzf "${BUNDLE_DIR}/sources/STREAM-master.tar.gz" -C "$tmpdir"
  src=$(find "$tmpdir" -name "stream.c" | head -n1)
  if [[ -n "$src" ]]; then
    gcc -O3 -fopenmp -DSTREAM_ARRAY_SIZE=200000000 -DNTIMES=20 "$src" -o /usr/local/bin/stream
    chmod +x /usr/local/bin/stream
    echo "  已生成 /usr/local/bin/stream"
  fi
  rm -rf "$tmpdir"
fi
echo "离线包安装完成。"
EOF
  chmod +x "$OUT_DIR/install_on_gb300.sh"
}

echo "=========================================================================="
echo "  GB300 NVL72 离线依赖与镜像下载打包器"
echo "  输出目录: ${OUT_DIR}"
echo "=========================================================================="

if (( DO_DEBS == 1 )); then
  echo ""
  echo "[阶段 1] 下载 NVIDIA ARM64 (SBSA) 官方离线安装包..."
  fetch_url "$URL_CUDA_KEYRING" "${OUT_DIR}/debs/cuda-keyring_1.1-1_all.deb"
  fetch_url "$URL_HPCB_MD5" "${OUT_DIR}/debs/nvidia-hpc-benchmarks-26.11.md5sum.txt"
  fetch_url "$URL_HPCB_DEB" "${OUT_DIR}/debs/nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb"
  if (( DRY_RUN == 0 )) && command -v md5sum >/dev/null 2>&1; then
    expected_md5=$(awk '/ubuntu2404-26\.11.*_arm64\.deb/ {print $1}' "${OUT_DIR}/debs/nvidia-hpc-benchmarks-26.11.md5sum.txt" | head -n1)
    actual_md5=$(md5sum "${OUT_DIR}/debs/nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb" | awk '{print $1}')
    if [[ -n "$expected_md5" && "$expected_md5" != "$actual_md5" ]]; then
      echo "错误: HPC-Benchmarks ARM64 deb MD5 校验失败 (预期 $expected_md5, 实际 $actual_md5)" >&2
      exit 1
    fi
    echo "  [MD5 OK] nvidia-hpc-benchmarks-local-repo-ubuntu2404-26.11_1.0-1_arm64.deb ($actual_md5)"
  fi
fi

if (( DO_SOURCES == 1 )); then
  echo ""
  echo "[阶段 2] 下载开源基准与诊断源码归档包..."
  for fname in $(printf '%s\n' "${!SOURCE_URLS[@]}" | sort); do
    fetch_url "${SOURCE_URLS[$fname]}" "${OUT_DIR}/sources/${fname}"
  done
fi

if (( DO_APT == 1 )); then
  echo ""
  echo "[阶段 3] 缓存 Ubuntu 24.04 (noble) arm64 系统工具 .deb 包..."
  if (( DRY_RUN == 1 )); then
    echo "  -> [DRY-RUN] 将缓存 arm64 APT 包: ${APT_PACKAGES[*]}"
  else
    mkdir -p "${OUT_DIR}/apt_arm64"
    host_arch=$(uname -m 2>/dev/null || echo unknown)
    if [[ "$host_arch" == "aarch64" || "$host_arch" == "arm64" ]] && command -v apt-get >/dev/null 2>&1; then
      (
        cd "${OUT_DIR}/apt_arm64"
        apt-get update -y || true
        apt-get download "${APT_PACKAGES[@]}" || true
      )
    elif command -v docker >/dev/null 2>&1; then
      echo "  当前主机为 ${host_arch}，尝试通过 Docker (ubuntu:24.04 linux/arm64) 递归下载 ARM64 deb 依赖..."
      docker run --rm --platform linux/arm64 -v "${OUT_DIR}/apt_arm64:/out" ubuntu:24.04 bash -c "
        set -e
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -y
        apt-get install -y --download-only -o Dir::Cache::archives=/out ${APT_PACKAGES[*]}
        rm -f /out/lock /out/partial/* 2>/dev/null || true
        rmdir /out/partial 2>/dev/null || true
      " || echo "  [提示] Docker 跨架构拉取 Ubuntu 24.04 arm64 包未成功，可在 Ubuntu 24.04 arm64 环境执行 --apt 补齐。"
    else
      echo "  [提示] 当前非 Ubuntu arm64 且无 Docker，已跳过 apt_arm64 缓存（可在 arm64 准备机运行 --apt）。"
    fi
  fi
fi

if (( DO_IMAGES == 1 )); then
  echo ""
  echo "[阶段 4] 拉取并导出 NGC linux/arm64 容器镜像..."
  pull_arm64_image "$IMG_HPCB" "${OUT_DIR}/images/hpc-benchmarks_26.11_arm64.tar.gz"
  pull_arm64_image "$IMG_DCGM" "${OUT_DIR}/images/dcgm_4.8.0-ubuntu24.04_arm64.tar.gz"
fi

write_helper_scripts

if (( DRY_RUN == 0 )); then
  echo ""
  echo "[阶段 5] 生成 SHA256SUMS 校验清单并执行齐套性核验..."
  (
    cd "$OUT_DIR"
    rm -f SHA256SUMS
    find debs sources images apt_arm64 -type f 2>/dev/null | sort | xargs -r sha256sum > SHA256SUMS || true
  )
  bash "${SCRIPT_DIR}/check_env.sh" --mode bundle --bundle-dir "$OUT_DIR" --verify-hash || true
fi
