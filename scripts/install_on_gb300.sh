#!/usr/bin/env bash
# On a drained ARM64 tray. Drivers, IMEX, DOCA, Docker and CUDA are site prerequisites.
set -euo pipefail
cd "$(dirname "$0")"
[[ $EUID == 0 && $(dpkg --print-architecture) == arm64 ]] || { echo "需要 ARM64 root"; exit 1; }
sha256sum -c SHA256SUMS
export PATH="/usr/local/cuda/bin:$PATH"
command -v docker
images=(images/hpc-benchmarks_26.11_arm64.tar.gz images/pytorch_26.12-py3_arm64.tar.gz
        images/dcgm_4.8.0-ubuntu24.04_arm64.tar.gz)
for img in "${images[@]}"; do [[ -s "$img" ]] || { echo "缺少 $img"; exit 1; }; done
cuda=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
bash apt_offline.sh install "$PWD"
if [[ ${1:-} == --dcgm-root ]]; then
  # Only enable on T01 when the site explicitly runs mndiag as root.
  mkdir -p /etc/systemd/system/nvidia-dcgm.service.d
  printf '[Service]\nEnvironment=DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1\n' > /etc/systemd/system/nvidia-dcgm.service.d/gb300.conf
  systemctl daemon-reload
fi
systemctl enable nvidia-dcgm
systemctl restart nvidia-dcgm
systemctl is-active --quiet nvidia-dcgm
for img in "${images[@]}"; do docker load -i "$img"; done

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
unpack() {
  mkdir "$tmp/$1"
  tar -xzf "sources/$2.tar.gz" --strip-components=1 -C "$tmp/$1"
}
unpack stream STREAM-6703f75
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=200000000 -DNTIMES=20 "$tmp/stream/stream.c" -o /usr/local/bin/stream
unpack argparse argparse-v3.2
unpack nvb nvbandwidth-v1.0.0
cmake -S "$tmp/nvb" -B "$tmp/nb" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=103 \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_SOURCE_DIR_ARGPARSE="$tmp/argparse"
cmake --build "$tmp/nb" --parallel 4
install -m 755 "$tmp/nb/nvbandwidth" /usr/local/bin/
# Leave the vendor tools in place. Only the acceptance commands use this directory.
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
for cmd in ib_write_bw ib_read_lat; do
  "/opt/gb300/bin/$cmd" --help > "$tmp/help" 2>&1 || true
  grep -q -- '--use_cuda=' "$tmp/help"
done

kernel=$(cat fp4_kernel.txt)
check_fp4() {
  cutlass_profiler --operation=block_scaled_gemm --kernels="$kernel" --m=1024 --n=1024 --k=1536 \
    --verification-enabled=false --warmup-iterations=1 --profiling-iterations=1 > "$tmp/float4.log" &&
    grep -Fq "$kernel" "$tmp/float4.log" && grep -q 'GFLOP/s' "$tmp/float4.log"
}
if ! command -v cutlass_profiler >/dev/null || ! check_fp4; then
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
fi
check_fp4
echo "安装完成，请在主控执行整柜预检。"
