#!/usr/bin/env bash
# 仅在主控托盘配置。可用同名环境变量覆盖默认值。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOSTS_FILE="${HOSTS_FILE:-${SCRIPT_DIR}/hosts.txt}"
export SSH_USER="${SSH_USER:-root}"
export HPC_BENCH_DIR="${HPC_BENCH_DIR:-/opt/hpc-benchmarks}"
export NVDEBUG_BIN="${NVDEBUG_BIN:-nvdebug}"
export LOG_BASE="${LOG_BASE:-/var/log/gb300_acceptance}"
export REPORT_DIR="${REPORT_DIR:-${SCRIPT_DIR}/reports}"
export DCGM_LOG_DIR="${DCGM_LOG_DIR:-/var/log/nvidia-dcgm}"

# 现场可选项见手册。账号口令只从主控环境或受保护的本地文件加载。
export POWER_SHELF_IP="${POWER_SHELF_IP:-}"
export REDFISH_USER="${REDFISH_USER:-}"
export REDFISH_PASS="${REDFISH_PASS:-}"
export ACCEPT_CONFIG="${ACCEPT_CONFIG:-${SCRIPT_DIR}/site.json}"

run_module() {
  umask 077
  exec python3 -B "${SCRIPT_DIR}/acceptance.py" "$@"
}
