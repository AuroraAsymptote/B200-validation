#!/usr/bin/env bash
# NVIDIA GB300 NVL72 整柜验收测试总入口（支持终端交互式菜单与命令行直跑）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${REPO_ROOT}/scripts/common.sh"

declare -A MODULE_SCRIPT=(
  ["00"]="00_run_env.sh"
  ["01"]="01_run_gpu.sh"
  ["02"]="02_run_comm_nvlink.sh"
  ["03"]="03_run_power.sh"
  ["04"]="04_run_burnin_12h.sh"
  ["05"]="05_run_cpu.sh"
  ["06"]="06_run_memory.sh"
  ["07"]="07_run_storage.sh"
  ["08"]="08_run_network.sh"
  ["09"]="09_run_recovery.sh"
)

declare -A MODULE_TITLE=(
  ["00"]="环境、硬件清点、固件一致性与 Fabric/IMEX 基线"
  ["01"]="GPU 体检(DCGM L1/L4)、极限算力(fp64emu2/BF16/FP8/FP4)、HBM/C2C、HPL-MxP"
  ["02"]="NVLink 全互联(4卡P2P / 72卡mnnvbandwidth / NCCL / NVSHMEM / NVLoom)"
  ["03"]="峰值功耗、散热与外部 PDU/CDU 遥测 (默认 600s)"
  ["04"]="整柜长稳综合烤机 + 差分核查 + 烤机后恢复复验 (默认 43200s=12h)"
  ["05"]="Grace CPU 分路单核 FP64 FMA 与全核压力测试"
  ["06"]="LPDDR5X 主存本地/跨路 STREAM Triad 与 65% VM 校验"
  ["07"]="NVMe 容量、PCIe Gen5x4、SMART 与文件级 fio 读写"
  ["08"]="外部网络 CX-8 GPUDirect RDMA 吞吐/8B延迟与 BF3 TCP 双向压测"
  ["09"]="授权整柜重启后恢复核查 (boot_id / 72卡UUID / Fabric / IMEX)"
)

ALL_PERF_ORDER=("00" "01" "02" "05" "06" "07" "08" "03")

usage() {
  cat <<EOF
用法:
  ./run_gb300.sh                          启动终端交互式菜单
  ./run_gb300.sh --check                  检测主控/托盘运行环境与离线包齐套性
  ./run_gb300.sh --check-local            仅检测当前本机环境与离线包
  ./run_gb300.sh --check-bundle [DIR]     仅检测离线下载包目录是否齐全 (含 SHA256 校验)
  ./run_gb300.sh --unit-test              运行离线回归单元测试套件
  ./run_gb300.sh --download [ARGS...]     调用离线依赖/镜像一键下载脚本 (在有网机执行)
  ./run_gb300.sh --all-perf               按推荐顺序运行全部功能与极限性能测试 (00,01,02,05,06,07,08,03)
  ./run_gb300.sh --full [BURNIN_SECONDS]  运行全部功能与极限性能测试 + 04 长稳烤机 (默认 43200s)
  ./run_gb300.sh --run 01,02,05           按编号运行指定的一个或多个测试模块
  ./run_gb300.sh <编号> [秒数]            直接运行单个模块 (例如: ./run_gb300.sh 01 或 ./run_gb300.sh 04 43200)
  ./run_gb300.sh --list                   列出全部模块编号与说明
EOF
}

normalize_id() {
  local raw="${1,,}"
  case "$raw" in
    0|00|00_env|env) echo "00" ;;
    1|01|01_gpu|gpu) echo "01" ;;
    2|02|02_comm_nvlink|comm) echo "02" ;;
    3|03|03_power|power) echo "03" ;;
    4|04|04_burnin_12h|burnin) echo "04" ;;
    5|05|05_cpu|cpu) echo "05" ;;
    6|06|06_memory|memory) echo "06" ;;
    7|07|07_storage|storage) echo "07" ;;
    8|08|08_network|network) echo "08" ;;
    9|09|09_recovery|recovery) echo "09" ;;
    *) return 1 ;;
  esac
}

run_sequence() {
  local power_sec="${POWER_SECONDS:-600}"
  local burnin_sec="${BURNIN_SECONDS:-43200}"
  local mods=("$@")
  mkdir -p "${REPORT_DIR}"
  local batch_log="${REPORT_DIR}/batch_summary_$(date +%Y%m%d_%H%M%S).txt"
  local overall_rc=0

  echo "==========================================================================" | tee -a "$batch_log"
  echo "  开始执行 GB300 验收模块序列: ${mods[*]}  ($(date -Iseconds))" | tee -a "$batch_log"
  echo "==========================================================================" | tee -a "$batch_log"

  for m in "${mods[@]}"; do
    local script="${REPO_ROOT}/scripts/${MODULE_SCRIPT[$m]}"
    local extra_arg=()
    [[ "$m" == "03" && -n "$power_sec" ]] && extra_arg=("$power_sec")
    [[ "$m" == "04" && -n "$burnin_sec" ]] && extra_arg=("$burnin_sec")

    echo ""
    echo ">>> [${m}] ${MODULE_TITLE[$m]} (${MODULE_SCRIPT[$m]} ${extra_arg[*]:-})"
    local rc=0
    bash "$script" "${extra_arg[@]}" || rc=$?
    if (( rc == 130 )); then
      echo "  [中断] 模块 ${m} 被用户中断 (RC=130)，停止后续队列。" | tee -a "$batch_log"
      return 130
    elif (( rc == 0 )); then
      printf "  [PASS] 模块 %-2s | RC=0   | %s\n" "$m" "${MODULE_TITLE[$m]}" | tee -a "$batch_log"
    else
      # 单项存在 SKIP/未通过时不阻断后续模块继续采集
      printf "  [WARN] 模块 %-2s | RC=%-3d | 详见该模块初筛报告 (.txt) 及 [SKIP 汇总]\n" "$m" "$rc" | tee -a "$batch_log"
      overall_rc=1
    fi
  done

  echo "--------------------------------------------------------------------------" | tee -a "$batch_log"
  echo "  批次执行完成，汇总日志: ${batch_log}" | tee -a "$batch_log"
  echo "  分类报告目录: ${REPORT_DIR}/<模块名>/" | tee -a "$batch_log"
  echo "==========================================================================" | tee -a "$batch_log"
  return "$overall_rc"
}

print_banner() {
  local hosts_status="未配置 (模板: configs/hosts.txt.example)"
  if [[ -f "${HOSTS_FILE}" ]]; then
    local cnt
    cnt=$(grep -Ev '^[[:space:]]*(#|$)' "${HOSTS_FILE}" | wc -l | tr -d ' ')
    hosts_status="${HOSTS_FILE} (${cnt} 条记录)"
  fi
  local site_status="${ACCEPT_CONFIG}"
  [[ ! -f "${ACCEPT_CONFIG}" ]] && site_status="未创建 site.json (将使用内置 GB300 NVL72 默认参数)"

  cat <<EOF

==========================================================================
   NVIDIA GB300 NVL72 整柜验收测试总控台 (Offline Acceptance Suite)
==========================================================================
  托盘清单   : ${hosts_status}
  站点参数   : ${site_status}
  离线包目录 : ${OFFLINE_BUNDLE_DIR}
  原始日志   : ${LOG_BASE}/<模块>/
  分类报告   : ${REPORT_DIR}/<模块>/
--------------------------------------------------------------------------
  [环境检测与准备]
    c) 环境与离线依赖齐套性检测 (主控 / 18托盘SSH / 软件版本 / 离线包核验)
    b) 仅核验离线下载包目录是否齐全 (含 SHA256 完整性校验)
    u) 运行离线回归单元测试 (不接触硬件)
    d) 下载离线软件/镜像/源码包 (仅在联网准备机执行)

  [一键组合测试]
    a) 运行全部功能与极限性能测试 (00 -> 01 -> 02 -> 05 -> 06 -> 07 -> 08 -> 03)
    f) 运行全流程整柜验收 (全部功能与极限性能 + 04 长稳综合烤机)

  [单项或多项自选] (可直接输入编号，多项用空格或逗号分隔，如: 01 02 05)
    00) ${MODULE_TITLE["00"]}
    01) ${MODULE_TITLE["01"]}
    02) ${MODULE_TITLE["02"]}
    03) ${MODULE_TITLE["03"]}
    04) ${MODULE_TITLE["04"]}
    05) ${MODULE_TITLE["05"]}
    06) ${MODULE_TITLE["06"]}
    07) ${MODULE_TITLE["07"]}
    08) ${MODULE_TITLE["08"]}
    09) ${MODULE_TITLE["09"]}

    q) 退出
--------------------------------------------------------------------------
EOF
}

interactive_loop() {
  while true; do
    print_banner
    read -r -p "请选择操作 [c/b/u/d/a/f/00-09/q]: " choice || exit 0
    choice="${choice#"${choice%%[![:space:]]*}"}"
    choice="${choice%"${choice##*[![:space:]]}"}"
    [[ -z "$choice" ]] && continue

    case "${choice,,}" in
      q|quit|exit)
        echo "已退出。"
        exit 0
        ;;
      c|check)
        bash "${REPO_ROOT}/scripts/check_env.sh" --mode all || true
        ;;
      b|bundle)
        bash "${REPO_ROOT}/scripts/check_env.sh" --mode bundle --verify-hash || true
        ;;
      u|unit|test)
        (cd "${REPO_ROOT}" && python3 -B -m unittest -v) || true
        ;;
      d|download)
        bash "${REPO_ROOT}/scripts/download_offline_deps.sh" --help
        read -r -p "输入下载参数 (直接回车默认 --all，输入 n 取消): " dl_args || exit 0
        if [[ "${dl_args,,}" != "n" ]]; then
          # shellcheck disable=SC2086
          bash "${REPO_ROOT}/scripts/download_offline_deps.sh" ${dl_args:---all} || true
        fi
        ;;
      a|all)
        run_sequence "${ALL_PERF_ORDER[@]}" || true
        ;;
      f|full)
        read -r -p "请输入 04 烤机时长秒数 [默认 43200=12h, 24h 填 86400]: " b_sec || exit 0
        BURNIN_SECONDS="${b_sec:-43200}" run_sequence "${ALL_PERF_ORDER[@]}" "04" || true
        ;;
      *)
        local_mods=()
        valid=1
        for tok in ${choice//,/ }; do
          if mid=$(normalize_id "$tok"); then
            local_mods+=("$mid")
          else
            echo "无法识别的选项或模块编号: $tok"
            valid=0
            break
          fi
        done
        if (( valid == 1 && ${#local_mods[@]} > 0 )); then
          p_sec="600"
          b_sec="43200"
          for m in "${local_mods[@]}"; do
            if [[ "$m" == "03" ]]; then
              read -r -p "请输入 03 峰值功耗持续秒数 [默认 600]: " in_p || exit 0
              p_sec="${in_p:-600}"
            elif [[ "$m" == "04" ]]; then
              read -r -p "请输入 04 长稳烤机持续秒数 [默认 43200=12h]: " in_b || exit 0
              b_sec="${in_b:-43200}"
            fi
          done
          POWER_SECONDS="$p_sec" BURNIN_SECONDS="$b_sec" run_sequence "${local_mods[@]}" || true
        fi
        ;;
    esac
    echo ""
    read -r -p "按回车键返回主菜单..." _ || exit 0
  done
}

# CLI non-interactive dispatch
if (( $# == 0 )); then
  interactive_loop
  exit 0
fi

case "$1" in
  -h|--help|help)
    usage
    exit 0
    ;;
  -l|--list|list)
    for m in 00 01 02 03 04 05 06 07 08 09; do
      printf "  %s  %-24s %s\n" "$m" "${MODULE_SCRIPT[$m]}" "${MODULE_TITLE[$m]}"
    done
    exit 0
    ;;
  --check|check)
    shift
    exec bash "${REPO_ROOT}/scripts/check_env.sh" "$@"
    ;;
  --check-local)
    shift
    exec bash "${REPO_ROOT}/scripts/check_env.sh" --local "$@"
    ;;
  --check-bundle)
    shift
    bdir="${1:-${OFFLINE_BUNDLE_DIR}}"
    exec bash "${REPO_ROOT}/scripts/check_env.sh" --mode bundle --verify-hash --bundle-dir "$bdir"
    ;;
  --unit-test|--test|test)
    cd "${REPO_ROOT}"
    exec python3 -B -m unittest -v
    ;;
  --download|download)
    shift
    exec bash "${REPO_ROOT}/scripts/download_offline_deps.sh" "$@"
    ;;
  --all-perf|all-perf)
    run_sequence "${ALL_PERF_ORDER[@]}"
    exit $?
    ;;
  --full|full)
    BURNIN_SECONDS="${2:-43200}" run_sequence "${ALL_PERF_ORDER[@]}" "04"
    exit $?
    ;;
  --run)
    [[ $# -ge 2 ]] || { usage; exit 2; }
    shift
    mods=()
    for tok in ${*//,/ }; do
      mid=$(normalize_id "$tok") || { echo "未知模块: $tok" >&2; exit 2; }
      mods+=("$mid")
    done
    run_sequence "${mods[@]}"
    exit $?
    ;;
  *)
    # Support `./run_gb300.sh 04 43200` or `./run_gb300.sh 01 02 05`
    if mid=$(normalize_id "$1") && (( $# == 2 )) && [[ "$mid" =~ ^(03|04)$ && "$2" =~ ^[0-9]+$ ]]; then
      exec bash "${REPO_ROOT}/scripts/${MODULE_SCRIPT[$mid]}" "$2"
    fi
    mods=()
    for tok in ${*//,/ }; do
      mid=$(normalize_id "$tok") || { echo "未知选项或模块: $tok" >&2; usage; exit 2; }
      mods+=("$mid")
    done
    run_sequence "${mods[@]}"
    exit $?
    ;;
esac
