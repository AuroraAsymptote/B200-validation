#!/usr/bin/env bash
# NVIDIA GB300 NVL72 整柜验收测试总入口（支持终端交互式菜单、环境预检、自动填表出报告与结果一键打包）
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
  ["00"]="环境清点与固件基线 (00_env_inventory)"
  ["01"]="GPU体检、极限算力(16384^3)、HBM/C2C与HPL-MxP (01_gpu_compute_hbm)"
  ["02"]="NVLink全互联、NCCL(NVLS)、NVSHMEM与NVLoom (02_nvlink_collective)"
  ["03"]="整柜峰值功耗与液冷散热遥测 (03_peak_power_thermal, 默认600s)"
  ["04"]="整柜长稳综合压测(GPU+CPU+内存+NVMe)与恢复复验 (04_burnin_stability)"
  ["05"]="Grace CPU 分路单核、2592 核 FP64 FMA 校验与全核压测 (05_cpu_compute)"
  ["06"]="LPDDR5X 主存本地/跨路STREAM与80%容量校验 (06_memory_bandwidth)"
  ["07"]="NVMe Gen5x4 SMART健康与fio读写性能 (07_nvme_storage)"
  ["08"]="CX-8(800G)单轨/多轨并发GPUDirect RDMA与BF3外部网络 (08_external_network_rdma)"
  ["09"]="授权整柜重启后恢复核查 (09_reboot_recovery)"
)

ALL_PERF_ORDER=("00" "01" "02" "05" "06" "07" "08" "03")

usage() {
  cat <<EOF
用法:
  bash run_gb300.sh --prepare             联网准备机下载、校验并生成整套离线包
  bash run_gb300.sh --deploy              T01 检查 18 台并补装缺项
  bash run_gb300.sh --start               T01 新建测试，整柜预检通过后运行重启前的九项
  bash run_gb300.sh --finish [测试编号]   获批重启后在 T01 预检、执行 09、打包并校验

其他用法:
  ./run_gb300.sh                          启动终端交互式菜单
  ./run_gb300.sh --check                  检测主控/托盘运行环境与离线包齐套性
  ./run_gb300.sh --check-local            仅检测当前本机环境与离线包
  ./run_gb300.sh --check-bundle [DIR]     仅检测离线下载包目录是否齐全 (含 SHA256 校验)
  ./run_gb300.sh --unit-test              运行离线回归单元测试套件
  ./run_gb300.sh --download [ARGS...]     调用离线依赖/镜像一键下载脚本 (在有网机执行)
  ./run_gb300.sh --deploy [--check-only] [--dcgm-root]
                                          可只检查或授权 T01 的 root MPI
  ./run_gb300.sh --all-perf               按推荐顺序运行全部功能与极限性能测试 (00,01,02,05,06,07,08,03)
  ./run_gb300.sh --full [BURNIN_SECONDS]  运行全部功能与极限性能测试 + 04 长稳压测 (默认 43200s)
  ./run_gb300.sh --run 01,02,05           按编号运行指定的一个或多个测试模块
  ./run_gb300.sh <编号> [秒数]            直接运行单个模块 (如: ./run_gb300.sh 01 或 ./run_gb300.sh 04 43200)
  ./run_gb300.sh --report [SESSION_DIR]   重新生成指定(或最新)会话的自动填表 .xlsx 与验收总结报告
  ./run_gb300.sh --pack [SESSION_DIR]     将指定(或最新)会话的验收表、总结报告及全部日志打包为单一交付包
  ./run_gb300.sh --list                   列出全部模块编号与结果目录名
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

latest_session_dir() {
  if [[ -d "${SESSION_DIR}" ]] && compgen -G "${SESSION_DIR}/*/run_data.json" >/dev/null 2>&1; then
    echo "${SESSION_DIR}"
    return 0
  fi
  local latest
  latest=$(ls -1dt "${REPORT_DIR}"/session_* 2>/dev/null | head -n1 || true)
  if [[ -n "$latest" && -d "$latest" ]]; then
    echo "$latest"
    return 0
  fi
  return 1
}

prepare_media() {
  cd "$REPO_ROOT"
  OFFLINE_BUNDLE_DIR="$REPO_ROOT/offline_bundle" bash scripts/download_offline_deps.sh --all-with-images
  local out=gb300-test-offline.tar
  echo "下载完成，校验通过，正在打包"
  tar -cf "../$out" --transform='s,^,gb300-test/,' --exclude=__pycache__ \
    --exclude=configs/hosts.txt --exclude=configs/site.json \
    README.md run_gb300.sh configs docs gb300 scripts tests tools offline_bundle
  cd ..
  sha256sum "$out" > "$out.sha256"
  echo "离线包已就绪，请将下面两个文件复制到 T01 的 /srv/gb300-media/"
  realpath "$out" "$out.sha256"
}

pack_session() {
  local target="${1:-}"
  if [[ -z "$target" ]]; then
    target=$(latest_session_dir) || { echo "未找到可打包的测试会话目录 (位于 ${REPORT_DIR}/session_*)" >&2; return 1; }
  fi
  target="$(cd "$target" && pwd)" || return 1
  python3 -B -m gb300.report_gen "$target" || return 1

  local base_name
  base_name="$(basename "$target")"
  local ts_part="${base_name#session_}"
  local out_tar="${REPORT_DIR}/GB300_NVL72_交付结果包_${ts_part}.tar.gz"

  tar -czf "$out_tar.part" -C "$(dirname "$target")" "$base_name" || return 1
  mv -f -- "$out_tar.part" "$out_tar" || return 1
  local pkg
  pkg="$(basename "$out_tar")"
  (cd "${REPORT_DIR}" && sha256sum "$pkg" > "$pkg.sha256" &&
    sha256sum -c "$pkg.sha256" && tar -tzf "$pkg" >/dev/null) || return 1
  echo "=========================================================================="
  echo "  压缩包校验通过，请另行核对整柜自动总评"
  echo "  压缩包 : ${out_tar}"
  echo "  校验值 : ${out_tar}.sha256"
  echo "  包含会话报告和分项证据。正式整柜会话另含自动回填 Excel。"
  echo "=========================================================================="
}

run_sequence() {
  local power_sec="${POWER_SECONDS:-600}"
  local burnin_sec="${BURNIN_SECONDS:-43200}"
  local auto_pack="${AUTO_PACK:-0}"
  local mods=("$@")
  mkdir -p "${SESSION_DIR}"
  local batch_log="${SESSION_DIR}/batch_execution_${SESSION_ID}.log"
  local overall_rc=0 stopped_by="" state err

  echo "==========================================================================" | tee -a "$batch_log"
  echo "  GB300 验收会话: session_${SESSION_ID}" | tee -a "$batch_log"
  echo "  执行模块序列  : ${mods[*]}  ($(date -Iseconds))" | tee -a "$batch_log"
  echo "  结果存放目录  : ${SESSION_DIR}" | tee -a "$batch_log"
  echo "==========================================================================" | tee -a "$batch_log"

  for m in "${mods[@]}"; do
    state="${SESSION_DIR}/batch_${m}.status"
    if [[ -n "$stopped_by" ]]; then
      printf 'SKIP 模块 %s 因安全保护或人工中断停载，未启动 %s\n' "$stopped_by" "$m" | tee "$state" | tee -a "$batch_log"
      continue
    fi
    # The module removes this marker only after saving a fresh run_data.json.
    printf 'INCOMPLETE 模块 %s 尚未生成本次运行记录\n' "$m" > "$state"
    err="${SESSION_DIR}/batch_${m}.stderr"
    local script="${REPO_ROOT}/scripts/${MODULE_SCRIPT[$m]}"
    local extra_arg=()
    [[ "$m" == "03" && -n "$power_sec" ]] && extra_arg=("$power_sec")
    [[ "$m" == "04" && -n "$burnin_sec" ]] && extra_arg=("$burnin_sec")

    echo ""
    echo ">>> [${m}] ${MODULE_TITLE[$m]} (${MODULE_SCRIPT[$m]} ${extra_arg[*]:-})"
    local rc=0
    SESSION_ID="${SESSION_ID}" SESSION_DIR="${SESSION_DIR}" bash "$script" "${extra_arg[@]}" 2>"$err" || rc=$?
    if [[ -s "$err" ]]; then cat "$err" >&2; fi
    if (( rc == 130 || rc == 129 || rc == 143 )); then
      echo "  [中断] 模块 ${m} 中断或保护停载 (RC=$rc)，停止后续队列。" | tee -a "$batch_log"
      if [[ -e "$state" ]]; then
        printf 'INCOMPLETE 安全保护或人工中断 RC=%s %s\n' "$rc" "$(tail -n1 "$err")" > "$state"
      fi
      overall_rc=130
      stopped_by="$m"
    elif (( rc == 0 )) && [[ ! -e "$state" ]]; then
      printf "  [PASS] 模块 %-2s | RC=0   | %s\n" "$m" "${MODULE_TITLE[$m]}" | tee -a "$batch_log"
    else
      if [[ -e "$state" ]]; then
        printf 'ERROR 模块 %s 无本次结果 RC=%s %s\n' "$m" "$rc" "$(tail -n1 "$err")" > "$state"
      fi
      printf "  [WARN] 模块 %-2s | RC=%-3d | 记录异常，继续检查后续项目\n" "$m" "$rc" | tee -a "$batch_log"
      overall_rc=1
    fi
  done

  echo ""
  if (( overall_rc == 130 )); then
    python3 -B -m gb300.report_gen "${SESSION_DIR}" || true
    return 130
  elif (( auto_pack == 1 )); then
    pack_session "${SESSION_DIR}" || return 1
  else
    python3 -B -m gb300.report_gen "${SESSION_DIR}" || return 1
  fi
  return "$overall_rc"
}

run_stage() {
  umask 077
  local stage=$1 id=${2:-} preflight=preflight.json rc=0
  local mods=("${ALL_PERF_ORDER[@]}" "04")
  local AUTO_PACK=0 POWER_SECONDS=600 BURNIN_SECONDS=43200
  if [[ $stage == --start ]]; then
    id=$(date +%Y%m%d_%H%M%S)
  else
    [[ -n "$id" ]] || read -r -p "请输入重启前的测试编号 > " id
    if [[ ! $id =~ ^[a-zA-Z0-9_-]+$ ]] ||
       ! compgen -G "$REPORT_DIR/session_$id/00_env_inventory_*/run_data.json" >/dev/null ||
       ! compgen -G "$REPORT_DIR/session_$id/04_burnin_stability_*/run_data.json" >/dev/null; then
      echo "找不到同一轮的 00 和 04 记录，请核对测试编号和报告目录。" >&2
      return 2
    fi
    preflight=preflight_after_reboot.json
    mods=("09")
    AUTO_PACK=1
  fi
  export SESSION_ID="$id" SESSION_DIR="$REPORT_DIR/session_$id"
  echo "本次测试编号 $id"
  mkdir -p "$LOG_BASE" || { echo "请检查 T01 日志目录权限 $LOG_BASE" >&2; return 1; }
  [[ -w "$LOG_BASE" && -x "$LOG_BASE" ]] || { echo "T01 无法写入 $LOG_BASE" >&2; return 1; }
  bash "$REPO_ROOT/scripts/check_env.sh" --mode cluster --json-out "$SESSION_DIR/$preflight" || {
    echo "预检未通过，未启动测试。请按上方提示处理后重试。" >&2
    return 1
  }
  run_sequence "${mods[@]}" || rc=$?
  local report="$SESSION_DIR/GB300_NVL72_验收总结报告_$id.txt"
  if [[ -f "$report" ]]; then
    sed -n '/^整柜自动总评/p; /模块完成情况/,+10p' "$report"
  fi
  echo "本次测试编号 $id，批次返回码 $rc"
  if (( rc == 130 )); then
    echo "测试中断，请先确认负载已停止，检查供电、液冷和告警。" >&2
  elif (( rc != 0 )); then
    echo "本批次未通过，请保留编号，检查 $SESSION_DIR 下的报告和日志。" >&2
  elif [[ $stage == --start ]]; then
    echo "请核对九项全部 PASS。获批重启并恢复后，在 T01 执行 bash run_gb300.sh --finish $id"
  else
    echo "请核对整柜自动总评为 PASS、已执行 10/10，复核人工凭证后回传上面列出的两个文件。"
  fi
  return "$rc"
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
  本次会话目录: ${SESSION_DIR}
--------------------------------------------------------------------------
  [环境检测与准备]
    c) 环境与离线依赖齐套性检测 (主控 / 18托盘SSH / 软件版本 / 离线包核验)
    b) 仅核验离线下载包目录是否齐全 (含 SHA256 完整性校验)
    u) 运行离线回归单元测试 (不接触硬件)
    d) 下载离线软件/镜像/源码包 (仅在联网准备机执行)

  [一键组合测试] (完成后自动回填高亮 Excel 验收表、生成总结报告并打包)
    a) 运行全部功能与极限性能测试 (00 -> 01 -> 02 -> 05 -> 06 -> 07 -> 08 -> 03)
    f) 运行全流程整柜验收 (全部功能与极限性能 + 04 整柜综合长稳压测)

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

  [报告与结果导出]
    r) 重新生成/查看当前(或最新)会话的验收总结报告与自动回填 Excel 表
    p) 一键打包当前(或最新)会话全部结果供导出回传 (.tar.gz + .sha256)
    q) 退出
--------------------------------------------------------------------------
EOF
}

interactive_loop() {
  while true; do
    print_banner
    read -r -p "请选择操作 [c/b/u/d/a/f/00-09/r/p/q]: " choice || exit 0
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
      r|report)
        sdir=$(latest_session_dir 2>/dev/null || echo "")
        if [[ -n "$sdir" ]]; then
          python3 -B -m gb300.report_gen "$sdir" || true
        else
          echo "当前尚无已完成的测试会话记录。"
        fi
        ;;
      p|pack)
        pack_session "" || true
        ;;
      a|all)
        AUTO_PACK=1 run_sequence "${ALL_PERF_ORDER[@]}" || true
        ;;
      f|full)
        read -r -p "请输入 04 整柜综合长稳压测时长秒数 [默认 43200=12h, 24h 填 86400]: " b_sec || exit 0
        AUTO_PACK=1 BURNIN_SECONDS="${b_sec:-43200}" run_sequence "${ALL_PERF_ORDER[@]}" "04" || true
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
              read -r -p "请输入 04 长稳压测持续秒数 [默认 43200=12h]: " in_b || exit 0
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
  --prepare)
    [[ $# == 1 ]] || { usage; exit 2; }
    prepare_media
    ;;
  --start|--finish)
    [[ $# == 1 || ( $1 == --finish && $# == 2 ) ]] || { usage; exit 2; }
    run_stage "$@"
    ;;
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
  --deploy)
    shift
    cd "${REPO_ROOT}"
    exec python3 -B -m gb300.deploy "$@"
    ;;
  --report|report)
    shift
    exec python3 -B -m gb300.report_gen "$@"
    ;;
  --pack|pack)
    shift
    pack_session "${1:-}"
    exit $?
    ;;
  --all-perf|all-perf)
    AUTO_PACK=1 run_sequence "${ALL_PERF_ORDER[@]}"
    exit $?
    ;;
  --full|full)
    AUTO_PACK=1 BURNIN_SECONDS="${2:-43200}" run_sequence "${ALL_PERF_ORDER[@]}" "04"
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
    if mid=$(normalize_id "$1") && (( $# == 2 )) && [[ "$mid" =~ ^(03|04)$ && "$2" =~ ^[0-9]+$ ]]; then
      if [[ "$mid" == "03" ]]; then
        POWER_SECONDS="$2" run_sequence "$mid"
      else
        BURNIN_SECONDS="$2" run_sequence "$mid"
      fi
      exit $?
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
