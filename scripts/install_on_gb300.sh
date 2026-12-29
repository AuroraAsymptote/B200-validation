#!/usr/bin/env bash
# Run on a drained tray. The controller sends just the APT index for --check-only.
set -euo pipefail
cd "$(dirname "$0")"
fail() { echo "$*" >&2; exit 1; }
check_only=0
dcgm_root=0
for arg in "$@"; do
  case "$arg" in
    --check-only) check_only=1 ;;
    --dcgm-root) dcgm_root=1 ;;
    *) fail "未知安装参数 $arg" ;;
  esac
done
[[ $EUID == 0 && $(dpkg --print-architecture) == arm64 ]] || fail "需要 ARM64 root"
if (( ! check_only )); then sha256sum --quiet -c SHA256SUMS; fi
. /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(getconf PAGESIZE) == 65536 ]] || fail "需要 Ubuntu 24.04、64 KiB 页"
export PATH="/usr/local/bin:/usr/local/cuda/bin:$PATH"
docker info >/dev/null || fail "Docker 不可用"
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -c '^GPU-') == 4 ]] || fail "应识别到 4 张 GPU"
command -v nvcc >/dev/null || fail "缺少预装 CUDA Toolkit"
cuda=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
[[ -r "$cuda/include/cuda.h" ]] || fail "缺少 CUDA 开发头文件"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
declare -A missing=()
need() { missing[$1]=1; echo "NEED $1"; }
packages=$(bash apt_offline.sh plan "$PWD")
if [[ -n $packages ]]; then
  need apt
  while read -r pkg; do echo "DEB ${pkg%:arm64}"; done <<< "$packages"
elif ! command -v dcgmi >/dev/null; then
  fail "DCGM 已登记安装，但找不到 dcgmi"
fi
root_change=0
root_enabled() {
  local pid
  pid=$(systemctl show nvidia-dcgm -p MainPID --value)
  [[ $pid =~ ^[1-9][0-9]*$ ]] && grep -azqx 'DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1' "/proc/$pid/environ"
}
if (( dcgm_root )) && ! root_enabled; then
  root_change=1
fi
if (( root_change )) || ! systemctl is-active --quiet nvidia-dcgm || ! systemctl is-enabled --quiet nvidia-dcgm; then
  need service
elif [[ -z $packages ]]; then
  dcgmi -v >/dev/null || fail "DCGM 已安装但不可用"
fi

declare -A images=(
  [hpc-benchmarks_26.11_arm64.tar.gz]=nvcr.io/nvidia/hpc-benchmarks:26.11
  [pytorch_26.12-py3_arm64.tar.gz]=nvcr.io/nvidia/pytorch:26.12-py3
  [dcgm_4.8.0-ubuntu24.04_arm64.tar.gz]=nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04
)
platform() { docker image inspect -f '{{.Os}}/{{.Architecture}}' "$1"; }
for file in "${!images[@]}"; do
  tag=${images[$file]}
  if arch=$(platform "$tag" 2>/dev/null); then
    [[ $arch == linux/arm64 ]] || fail "$tag 已有同名镜像为 $arch，请先核对"
  else
    need "$file"
  fi
done

check_stream() {
  OMP_NUM_THREADS=8 timeout 60 stream </dev/null > "$tmp/stream.log" 2>&1 &&
    grep -Eq 'Array size *= *200000000 ' "$tmp/stream.log" &&
    grep -q 'executed 20 times' "$tmp/stream.log" && grep -q 'Solution Validates' "$tmp/stream.log"
}
check_nvbandwidth() {
  nvbandwidth --help > "$tmp/nvb.log" 2>&1 || :
  grep -q -- '--format' "$tmp/nvb.log"
}
check_rdma() {
  local cmd
  for cmd in ib_write_bw ib_read_lat; do
    "$1/$cmd" --help > "$tmp/help" 2>&1 || :
    grep -q -- '--use_cuda=' "$tmp/help" || return 1
  done
}
kernel=$(cat fp4_kernel.txt)
check_cutlass_profiler() {
  timeout 90 cutlass_profiler --operation=block_scaled_gemm --kernels="$kernel" --m=1024 --n=1024 --k=1536 \
    --verification-enabled=false --warmup-iterations=1 --profiling-iterations=1 > "$tmp/float4.log" &&
    grep -Fq "$kernel" "$tmp/float4.log" && grep -q 'GFLOP/s' "$tmp/float4.log"
}
for tool in stream nvbandwidth cutlass_profiler; do
  if command -v "$tool" >/dev/null && "check_$tool"; then continue; fi
  [[ ! -e /usr/local/bin/$tool && ! -L /usr/local/bin/$tool ]] || fail "/usr/local/bin/$tool 已有版本试跑不通过，请先核对"
  need "$tool"
done
if ! check_rdma /opt/gb300/bin; then
  if check_rdma /usr/local/bin; then rdma_dir=/usr/local/bin
  elif check_rdma /usr/bin; then rdma_dir=/usr/bin
  fi
  if [[ ${rdma_dir:-} ]]; then need rdma_links; else need perftest; fi
fi
if (( check_only )); then
  echo "安装检查完成"
  exit 0
fi
if [[ ${missing[apt]:-} ]]; then bash apt_offline.sh install "$PWD"; fi
if (( root_change )); then
  mkdir -p /etc/systemd/system/nvidia-dcgm.service.d
  printf '[Service]\nEnvironment=DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1\n' > /etc/systemd/system/nvidia-dcgm.service.d/gb300.conf
  systemctl daemon-reload
  systemctl restart nvidia-dcgm
fi
systemctl is-enabled --quiet nvidia-dcgm || systemctl enable nvidia-dcgm
systemctl is-active --quiet nvidia-dcgm || systemctl start nvidia-dcgm
systemctl is-active --quiet nvidia-dcgm
if (( dcgm_root )); then root_enabled || fail "主控 DCGM 未启用 root MPI"; fi
dcgmi -v
for file in "${!images[@]}"; do
  [[ ${missing[$file]:-} ]] || continue
  docker load -i "images/$file"
  [[ $(platform "${images[$file]}") == linux/arm64 ]] || fail "镜像标签或架构不符 $file"
done

unpack() {
  mkdir "$tmp/$1"
  tar -xzf "sources/$2.tar.gz" --strip-components=1 -C "$tmp/$1"
}
if [[ ${missing[stream]:-} ]]; then
  unpack stream STREAM-6703f75
  gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=200000000 -DNTIMES=20 "$tmp/stream/stream.c" -o /usr/local/bin/stream
  check_stream || fail "STREAM 试跑失败"
fi
if [[ ${missing[nvbandwidth]:-} ]]; then
  unpack argparse argparse-v3.2
  unpack nvb nvbandwidth-v1.0.0
  cmake -S "$tmp/nvb" -B "$tmp/nb" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=103 \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_SOURCE_DIR_ARGPARSE="$tmp/argparse"
  cmake --build "$tmp/nb" --parallel 4
  install -m 755 "$tmp/nb/nvbandwidth" /usr/local/bin/
  check_nvbandwidth || fail "nvbandwidth 缺少 --format"
fi
if [[ ${missing[rdma_links]:-} ]]; then
  install -d /opt/gb300/bin
  for cmd in ib_write_bw ib_read_lat; do ln -sf "$rdma_dir/$cmd" "/opt/gb300/bin/$cmd"; done
elif [[ ${missing[perftest]:-} ]]; then
  unpack perftest perftest-24.01.0
  (
    cd "$tmp/perftest"
    # The pinned release predates the CUDA 13 cuCtxCreate parameters argument.
    sed -i 's/cuContext, CU_CTX_MAP_HOST/cuContext, NULL, CU_CTX_MAP_HOST/' src/cuda_memory.c
    ./configure CUDA_H_PATH="$cuda/include/cuda.h" LDFLAGS="-L$cuda/lib64/stubs"
    make -j4 ib_read_lat ib_write_bw
    install -d /opt/gb300/bin
    install -m 755 ib_read_lat ib_write_bw /opt/gb300/bin/
  )
fi
check_rdma /opt/gb300/bin || fail "perftest 缺少 CUDA 支持"
if [[ ${missing[cutlass_profiler]:-} ]]; then
  unpack cutlass cutlass-v4.9.1
  # v4.9.1 filters timed kernels only. Keep the matching NVFP4 host reference
  # and its registration, without compiling unrelated FP6/INT/conv references.
  lib="$tmp/cutlass/tools/library"
  sed -i -E '/^  src\/reference\//{ /block_scaled_gemm_fp4a_vs16|initialize_reference_operations/!d; }' "$lib/CMakeLists.txt"
  sed -i '/^  initialize_.*(manifest);/ { /block_scaled_gemm_reference_operations_fp4a_vs16/!d; }' \
    "$lib/src/reference/initialize_reference_operations.cu"
  cmake -S "$tmp/cutlass" -B "$tmp/build" -DCMAKE_BUILD_TYPE=Release \
    -DCUTLASS_NVCC_ARCHS=103a -DCUTLASS_LIBRARY_KERNELS="$kernel" \
    -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_EXAMPLES=OFF \
    -DCUTLASS_BUILD_SHARED_LIBS=ON -DCUTLASS_BUILD_STATIC_LIBS=OFF \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=/opt/gb300/lib \
    -DCUTLASS_ENABLE_PROFILER=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON
  cmake --build "$tmp/build" --target cutlass_profiler --parallel "${BUILD_JOBS:-8}"
  install -d /opt/gb300/lib
  find "$tmp/build" -name 'libcutlass*.so*' -exec cp -a -t /opt/gb300/lib {} +
  install -m 755 "$tmp/build/tools/profiler/cutlass_profiler" /usr/local/bin/
  check_cutlass_profiler || fail "FP4 固定内核试跑失败"
fi
echo "安装完成，请在主控执行整柜预检。"
