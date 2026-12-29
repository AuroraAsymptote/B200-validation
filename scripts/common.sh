#!/usr/bin/env bash
# 仅在主控托盘配置。可用同名环境变量覆盖默认值。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -z "${HOSTS_FILE:-}" ]]; then
  if [[ -f "${REPO_ROOT}/configs/hosts.txt" || ! -f "${REPO_ROOT}/hosts.txt" ]]; then
    export HOSTS_FILE="${REPO_ROOT}/configs/hosts.txt"
  else
    export HOSTS_FILE="${REPO_ROOT}/hosts.txt"
  fi
fi

if [[ -z "${ACCEPT_CONFIG:-}" ]]; then
  if [[ -f "${REPO_ROOT}/configs/site.json" || ! -f "${REPO_ROOT}/site.json" ]]; then
    export ACCEPT_CONFIG="${REPO_ROOT}/configs/site.json"
  else
    export ACCEPT_CONFIG="${REPO_ROOT}/site.json"
  fi
fi

export SSH_USER="${SSH_USER:-root}"
export HPC_BENCH_DIR="${HPC_BENCH_DIR:-/opt/hpc-benchmarks}"
export NVDEBUG_BIN="${NVDEBUG_BIN:-nvdebug}"
export LOG_BASE="${LOG_BASE:-/var/log/gb300_acceptance}"
export REPORT_DIR="${REPORT_DIR:-${REPO_ROOT}/reports}"
export SESSION_ID="${SESSION_ID:-$(date +%Y%m%d_%H%M%S)}"
export SESSION_DIR="${SESSION_DIR:-${REPORT_DIR}/session_${SESSION_ID}}"
export DCGM_LOG_DIR="${DCGM_LOG_DIR:-/var/log/nvidia-dcgm}"
export OFFLINE_BUNDLE_DIR="${OFFLINE_BUNDLE_DIR:-${REPO_ROOT}/offline_bundle}"

# 现场可选项见 docs/GB300测试手册.md。账号口令只从主控环境或受保护的本地文件加载。
export POWER_SHELF_IP="${POWER_SHELF_IP:-}"
export REDFISH_USER="${REDFISH_USER:-}"
export REDFISH_PASS="${REDFISH_PASS:-}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# 允许在 sudo / root 或容器 root 环境下安全运行 OpenMPI 与 DCGM 多节点任务
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1

# 零网络本地离线镜像自动探测（仅在实际启动测试模块 run_module 时调用本地 docker image inspect，绝不联网拉取）
_has_local_img() {
  command -v docker >/dev/null 2>&1 && docker image inspect "$1" >/dev/null 2>&1
}

detect_local_images() {
  if [[ -z "${GB300_HPC_IMAGE:-}" ]] && [[ ! -x "${HPC_BENCH_DIR}/hpl-mxp.sh" ]]; then
    for _cand in "${HPC_IMAGE:-}" "nvcr.io/nvidia/hpc-benchmarks:26.11" "nvcr.io/nvidia/hpc-benchmarks:26.02.01"; do
      if [[ -n "$_cand" ]] && _has_local_img "$_cand"; then
        export GB300_HPC_IMAGE="$_cand"
        break
      fi
    done
  fi

  if [[ -z "${GB300_PYTORCH_IMAGE:-}" ]] && ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    for _cand in "${PYTORCH_IMAGE:-}" "nvcr.io/nvidia/pytorch:26.12-py3" "nvcr.io/nvidia/pytorch:26.11-py3" "lmsysorg/sglang:v0.5.23"; do
      if [[ -n "$_cand" ]] && _has_local_img "$_cand"; then
        export GB300_PYTORCH_IMAGE="$_cand"
        break
      fi
    done
  fi

  if [[ -z "${GB300_DCGM_IMAGE:-}" ]] && ! command -v dcgmi >/dev/null 2>&1; then
    for _cand in "${DCGM_IMAGE:-}" "nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04" "nvcr.io/nvidia/cloud-native/dcgm:4.7.1-ubuntu24.04"; do
      if [[ -n "$_cand" ]] && _has_local_img "$_cand"; then
        export GB300_DCGM_IMAGE="$_cand"
        break
      fi
    done
  fi

  if [[ -z "${GB300_TOOLS_IMAGE:-}" ]]; then
    for _cand in "${TOOLS_IMAGE:-}" "gb300-tools:ubuntu24.04" "jwy/gb300-tools:ubuntu24.04"; do
      if [[ -n "$_cand" ]] && _has_local_img "$_cand"; then
        export GB300_TOOLS_IMAGE="$_cand"
        break
      fi
    done
  fi
}

run_module() {
  umask 077
  detect_local_images
  exec python3 -B -m gb300.acceptance "$@"
}
