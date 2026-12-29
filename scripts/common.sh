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

run_module() {
  umask 077
  exec python3 -B -m gb300.acceptance "$@"
}
