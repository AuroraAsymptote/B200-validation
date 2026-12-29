"""Tests shared by the ten shell entry points. All host arguments are data."""
import csv
import json
import os
import re
import shutil
import statistics
import tarfile
import time

from gb300 import checks as ck
from gb300 import extras
from gb300 import power

HEAD = "mut_headnode"
AFFINITY = ["--cpu-affinity", "0-35:36-71:72-107:108-143",
            "--mem-affinity", "0:0:1:1", "--gpu-affinity", "0:1:2:3"]
SUT = ["device_to_device_memcpy_write_ce", "device_to_device_memcpy_read_ce"]
SUT_BIDIR = ["device_to_device_bidirectional_memcpy_write_ce",
             "device_to_device_bidirectional_memcpy_read_ce"]
SUT_SM = ["device_to_device_memcpy_write_sm", "device_to_device_memcpy_read_sm",
          "device_to_device_bidirectional_memcpy_write_sm",
          "device_to_device_bidirectional_memcpy_read_sm"]
C2C = ["host_to_device_memcpy_ce", "device_to_host_memcpy_ce",
       "host_to_device_bidirectional_memcpy_ce", "device_to_host_bidirectional_memcpy_ce"]
C2C_SM = ["host_to_device_memcpy_sm", "device_to_host_memcpy_sm",
          "host_to_device_bidirectional_memcpy_sm", "device_to_host_bidirectional_memcpy_sm"]
HBM_EXTRA = ["device_local_read_sm", "device_local_write_sm", "device_local_copy_tma"]
BOOT = ["cat", "/proc/sys/kernel/random/boot_id"]


def bash(script, *args):
    return ["bash", "-euo", "pipefail", "-c", script, "gb300", *args]


def stored(run, host, file):
    path = run.folder(host) / file
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _cfg_img(run, key, env_key):
    return (run.site.get(key) or os.environ.get(env_key, "")).strip()


def _nvbw_cmd(run, extra_args):
    timg = _cfg_img(run, "tools_image", "GB300_TOOLS_IMAGE")
    dimg = _cfg_img(run, "dcgm_image", "GB300_DCGM_IMAGE")
    base = ["nvbandwidth", "--format", "json", *extra_args]
    if not timg and not dimg:
        return base
    return bash('''
timg=$1; dimg=$2; shift 2
if command -v nvbandwidth >/dev/null 2>&1; then
    exec "$@"
fi
for p in /usr/libexec/datacenter-gpu-manager-4/plugins/cuda13/nvbandwidth \
         /usr/libexec/datacenter-gpu-manager-4/plugins/cuda12/nvbandwidth; do
    if [[ -x "$p" ]]; then shift; exec "$p" "$@"; fi
done
if [[ -n "$timg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$timg" >/dev/null 2>&1; then
    if docker run --pull=never --rm "$timg" bash -c "command -v nvbandwidth >/dev/null 2>&1" >/dev/null 2>&1; then
        exec docker run --pull=never --rm --gpus all --ipc=host --ulimit memlock=-1 "$timg" "$@"
    fi
fi
if [[ -n "$dimg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$dimg" >/dev/null 2>&1; then
    shift
    exec docker run --pull=never --rm --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash "$dimg" -c '
        for p in /usr/libexec/datacenter-gpu-manager-4/plugins/cuda13/nvbandwidth \
                 /usr/libexec/datacenter-gpu-manager-4/plugins/cuda12/nvbandwidth nvbandwidth; do
            if command -v "$p" >/dev/null 2>&1 || [[ -x "$p" ]]; then exec "$p" "$@"; fi
        done
        exit 77
    ' _ "$@"
fi
exit 77
''', timg, dimg, *base)


def _hpc_wrap(run, mpi_args, ranks):
    """Run bare-metal MPI directly when available, or via local offline hpc_image container."""
    himg = _cfg_img(run, "hpc_image", "GB300_HPC_IMAGE")
    if not himg:
        return mpi_args
    c_args = ["--allow-run-as-root" if a == "mpirun" else ("/workspace" if a == run.hpc else a)
              for a in mpi_args]
    if c_args and c_args[0] == "--allow-run-as-root":
        c_args = ["mpirun", "--allow-run-as-root", *[x for x in c_args[1:] if x != "--allow-run-as-root"]]
    multi = ranks > run.gpus_per_tray
    return bash('''
hpc_dir=$1; himg=$2; root_dir=$3; multi=$4; imex=$5; user=$6; shift 6
if [[ -x "$hpc_dir/hpl-mxp.sh" ]]; then
    cd "$hpc_dir"
    args=()
    for a in "$@"; do
        if [[ "$a" == /workspace ]]; then args+=("$hpc_dir"); else args+=("$a"); fi
    done
    exec "${args[@]}"
fi
command -v docker >/dev/null 2>&1 && docker image inspect "$himg" >/dev/null 2>&1 || exit 77
ib_arg=()
[[ -d /dev/infiniband ]] && ib_arg=(--device=/dev/infiniband)
if [[ "$multi" == "1" ]]; then
    rsh_script="$root_dir/docker_mpi_rsh.sh"
    cat > "$rsh_script" <<'EOS'
#!/usr/bin/env bash
set -eu
ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12 -l __USER__)
while [[ $# -gt 0 ]]; do
  case "$1" in
    -l|-p|-o|-F|-i) ssh_opts+=("$1" "$2"); shift 2 ;;
    -x|-q|-n|-T) ssh_opts+=("$1"); shift ;;
    -*) ssh_opts+=("$1"); shift ;;
    *) host="$1"; shift; break ;;
  esac
done
ib=()
[[ -d /dev/infiniband ]] && ib=(--device=/dev/infiniband)
# PRRTE supplies a remote shell command, possibly with exports and semicolons.
# Quote it as one argument so those commands run inside the worker container.
printf -v cmd '%q ' docker run --pull=never -i --rm --gpus all --net=host --ipc=host \
    -e NVIDIA_IMEX_CHANNELS=__CHANNEL__ --ulimit memlock=-1 --ulimit stack=67108864 \
    "${ib[@]}" --entrypoint /bin/bash "__HIMG__" -c "$*"
exec ssh "${ssh_opts[@]}" "$host" "$cmd"
EOS
    sed -i "s|__HIMG__|$himg|g;s|__CHANNEL__|$imex|g;s|__USER__|$user|g" "$rsh_script"
    chmod +x "$rsh_script"
    shift  # drop leading mpirun
    exec docker run --pull=never --rm --gpus all --net=host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
        -e NVIDIA_IMEX_CHANNELS="$imex" "${ib_arg[@]}" -v "$HOME/.ssh:/root/.ssh:ro" -v "$root_dir:$root_dir" -w /workspace "$himg" \
        mpirun --prtemca plm_ssh_no_tree_spawn 1 --prtemca plm_ssh_agent "$rsh_script" "$@"
else
    # Single-node container run: drop any --hostfile arg
    clean=()
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--hostfile" ]]; then shift 2; else clean+=("$1"); shift; fi
    done
    exec docker run --pull=never --rm --gpus all --net=host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
        "${ib_arg[@]}" -v "$root_dir:$root_dir" -w /workspace "$himg" "${clean[@]}"
fi
''', run.hpc, himg, str(run.root), "1" if multi else "0", str(run.site["imex_channel"]), run.user, *c_args)


def group_ready(run, item, hosts=None, reason=""):
    missing = [h for h in (hosts or run.hosts) if h not in run.online]
    if missing:
        reason = "以下托盘未就绪 " + "、".join(missing)
    elif not reason:
        reason = run.blocker(host=HEAD, items={"driver"})
    if reason:
        run.add(HEAD, item, ("SKIP", reason))
        return False
    return not run.cancel.is_set()


def execute(run):
    module = run.module[:2]
    g_cnt = run.gpus_per_tray
    boot = {}
    devices = {}
    def identify(h):
        value = run.cmd(h, "boot_pre.log", BOOT).strip()
        if not re.fullmatch(r"[0-9a-fA-F-]{36}", value):
            return
        boot[h] = value
        run.snapshot[h] = {"boot": value}
        if module in ("00", "01", "02", "03", "04", "08", "09"):
            text = run.cmd(
                h, "inventory.csv",
                ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version,vbios_version",
                 "--format=csv,noheader,nounits"],
                lambda t: ck.inventory(
                    t, gpus_per_tray=g_cnt, min_mem_mib=run.site["gpu_min_mem_mib"],
                    name_regex=run.site["gpu_name_regex"],
                    min_driver=run.site["min_driver_major"]))
            rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
            devices[h] = rows
            run.snapshot[h]["uuids"] = sorted(row[1] for row in rows if len(row) >= 2)
            for row in rows:
                if len(row) == 6:
                    run.metric("03_gpu_health", h, f"GPU{row[0]}", "gpu_uuid", row[1])
                    run.metric("03_gpu_health", h, f"GPU{row[0]}", "visible_mem_mib", row[3], "MiB")
    run.parallel("核对托盘身份与设备清单", identify, run.hosts)
    reachable = [h for h in run.hosts if h in boot]
    run.online = reachable
    for h in run.hosts:
        if h not in boot:
            run.add(h, "load", ("SKIP", "未取得有效启动 ID，检查 SSH 与 boot_pre.log"))
        elif list(boot.values()).count(boot[h]) != 1:
            run.add(h, "identity", ("FAIL", "启动 ID 重复，不能确认物理托盘"))
    complete = len(set(boot.values())) == run.trays
    if not complete:
        run.add(HEAD, "hosts", ("INCOMPLETE", "有托盘离线、身份重复或系统启动 ID 无法读取"))
    else:
        run.add(HEAD, "hosts", ("PASS", f"{run.trays} 个不同托盘"))
    if devices:
        rows = [row for group in devices.values() for row in group]
        if len(rows) != run.total_gpus or len({row[1] for row in rows if len(row) == 6}) != run.total_gpus:
            run.add(HEAD, "gpu_count", ("INCOMPLETE", f"未取得 {run.total_gpus} 个唯一 GPU UUID"))
            ids = [row[1] for row in rows if len(row) == 6]
            for h, cards in devices.items():
                if any(len(row) == 6 and ids.count(row[1]) > 1 for row in cards):
                    run.add(h, "identity", ("FAIL", "GPU UUID 在机柜内重复"))
        if len({row[4] for row in rows if len(row) == 6}) > 1:
            run.add(HEAD, "driver", ("FAIL", "托盘间驱动不一致"))
    if module not in ("00", "09") and run.baseline:
        for h in run.online:
            old = run.baseline["snapshot"].get(h, {})
            if any(old.get(key) and old[key] != val for key, val in run.snapshot[h].items()):
                run.add(h, "baseline", ("FAIL", "启动 ID 或 GPU UUID 已变化，请重做 00"))

    def select_ready(items=None):
        if run.cancel.is_set():
            return False
        if module in ("03", "04"):
            if reason := run.blocker():
                run.add(HEAD, "load", ("SKIP", reason))
                for h in run.online:
                    run.add(h, "load", ("SKIP", "整柜未启动负载 " + reason))
                return False
            return True
        # Local workloads can still run on the other identified trays. Never
        # renumber ranks or change the original host list for collective jobs.
        ready = []
        for h in run.online:
            reason = run.blocker(host=h, items=items)
            if reason:
                run.add(h, "load", ("SKIP", reason))
            else:
                ready.append(h)
        run.online = ready
        return bool(ready)

    try:
        if module in ("00", "09"):
            extras.environment(run, recovery=module == "09")
        elif not select_ready():
            return
        elif module in ("01", "02", "03", "04"):
            run.parallel("检查所有 GPU 计算进程", lambda h: run.cmd(
                h, "pre_procs.log", ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                     "--format=csv,noheader,nounits"], ck.idle))
            if not select_ready():
                return
            run.parallel("收集测前基线", lambda h: snapshot(run, h, "pre"))
            if not select_ready({"gpu_pre.xml", "gpu_xml_identity", "nvlink_pre.log", "收集测前基线"}):
                return
            if module == "01":
                gpu(run)
            elif module == "02":
                comm(run)
            else:
                power.stress(run, module == "03")
            run.parallel("复核测后状态", lambda h: snapshot(run, h, "post"))
            if module == "04":
                if not run.cancel.is_set() and run.status() == "PASS":
                    burnin_verify(run)
                else:
                    run.add(HEAD, "burnin_verify", ("SKIP", "长稳未完整通过 " + run.blocker()))
                run.parallel("收集 NVDebug", lambda h: debug(run, h))
        else:
            extras.execute(run, module)
    finally:
        run.online = reachable
        run.parallel("检查托盘是否失联或重启", lambda h: run.cmd(
            h, "boot_post.log", BOOT, lambda t: ck.verdict(t.strip() == boot[h], "启动 ID 复核")))


def snapshot(run, h, phase):
    module = run.module[:2]
    g_cnt = run.gpus_per_tray
    l_cnt = run.site["nvlinks_per_gpu"]
    after = phase == "post"
    if module in ("01", "04"):
        prev_xml = stored(run, h, "gpu_pre.xml") if after else None
        xml_raw = run.cmd(h, f"gpu_{phase}.xml", ["nvidia-smi", "-q", "-x"],
                          lambda t: ck.gpu_xml(t, fabric=False, gpus_per_tray=g_cnt, prev_text=prev_xml))
        if xml_raw:
            cards = list(csv.reader(stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True))
            expected = {r[1]: int(r[0]) for r in cards}
            parsed = ck.gpu_xml_metrics(xml_raw)
            if {row["uuid"] for row in parsed} != set(expected):
                run.add(h, "gpu_xml_identity", ("INCOMPLETE", "XML 逐卡 UUID 与本轮清单不符"))
                return
        if xml_raw and after:
            try:
                before = {a["uuid"]: a for a in ck.gpu_xml_metrics(prev_xml)} if prev_xml else {}
                for row in parsed:
                    ent = f"GPU{expected[row['uuid']]}"
                    reg = 1 if (row["fabric_state"] == "Completed" and row["fabric_status"] == "Success") else 0
                    remap_anom = 1 if (row["remap_failure"] == "Yes"
                                       or row["remap_pending"] == "Yes"
                                       or row["unrepairable_memory"] == "Yes") else 0
                    prev = before.get(row["uuid"], {}).get("vol_ue")
                    if row["uuid"] and prev is not None and row["vol_ue"] is not None:
                        if row["vol_ue"] < prev:
                            run.add(h, "ECC", ("INCOMPLETE", "不可纠正错误计数回退"))
                        else:
                            run.metric("03_gpu_health", h, ent, "volatile_ue_delta", row["vol_ue"] - prev)
                    run.metric("03_gpu_health", h, ent, "volatile_ue", row["vol_ue"])
                    run.metric("03_gpu_health", h, ent, "aggregate_ue", row["agg_ue"])
                    run.metric("03_gpu_health", h, ent, "remap_failure", row["remap_failure"])
                    if row["remap_failure"] in ("Yes", "No"):
                        run.metric("03_gpu_health", h, ent, "remap_anomaly", remap_anom)
                    run.metric("03_gpu_health", h, ent, "fabric_registered", reg)
            except (KeyError, TypeError, ValueError) as exc:
                run.add(h, "gpu_xml_delta", ("INCOMPLETE", str(exc)))
    if module == "04" and after:
        # Sheet 05: check for dropped GPUs during burn-in
        pre_inv = list(csv.reader(stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True))
        pre_uuids = sorted(r[1] for r in pre_inv if len(r) >= 2)
        post_raw = run.cmd(
            h, "inventory_post.csv",
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version,vbios_version",
             "--format=csv,noheader,nounits"])
        post_inv = list(csv.reader(post_raw.splitlines(), skipinitialspace=True))
        post_uuids = sorted(r[1] for r in post_inv if len(r) >= 2)
        dropped = len(set(pre_uuids) - set(post_uuids))
        run.add(h, "gpu_drop_check", ck.verdict(
            post_uuids == pre_uuids and len(post_uuids) == g_cnt,
            f"测后在位 {len(post_uuids)}/{g_cnt} 卡，掉卡 {dropped}"))
        if post_raw:
            run.metric("05_power_burnin", h, "tray", "dropped_gpus", dropped)
    if module in ("02", "04"):
        run.cmd(h, f"nvlink_{phase}.log", ["nvidia-smi", "nvlink", "-s"],
                lambda t: ck.links(t, gpus_per_tray=g_cnt, links_per_gpu=l_cnt))
        err = run.cmd(h, f"nvlink_err_{phase}.log", ["nvidia-smi", "nvlink", "-e"])
        if after:
            run.add(h, "nvlink_delta", ck.evaluate(
                lambda t: ck.counters(stored(run, h, "nvlink_err_pre.log"), t,
                                      gpus_per_tray=g_cnt, links_per_gpu=l_cnt), err))
        else:
            run.cmd(h, "topo.log", ["nvidia-smi", "topo", "-p2p", "n"])
    if module in ("03", "04"):
        power.snapshot(run, h, phase)
        if module == "04":
            edac_raw = run.cmd(h, f"edac_{phase}.log", bash('''
shopt -s nullglob
files=(/sys/devices/system/edac/mc/mc*/ue_count)
if (( ${#files[@]} == 0 )); then echo "NO_EDAC"; exit 0; fi
for f in "${files[@]}"; do echo "$f $(cat "$f")"; done
'''), optional=True, allow_skip=True)
            if after:
                pre_edac = stored(run, h, "edac_pre.log")
                extras.record_edac(run, h, pre_edac, edac_raw, burn=True)
                run.cmd(h, "bmc_sel_post.log", ["ipmitool", "sel", "elist", "last", "50"],
                        optional=True, allow_skip=True)
    kernel = run.cmd(h, f"dmesg_{phase}.log", ["dmesg"], allow_skip=True)
    if after and kernel and stored(run, h, "dmesg_pre.log"):
        pre_k = stored(run, h, "dmesg_pre.log")
        run.add(h, "Xid", ck.xid(pre_k, kernel))
        run.add(h, "PCIe_AER", ck.pcie_aer(pre_k, kernel))
        if module == "04":
            run.add(h, "RAS", ck.ras_errors(pre_k, kernel))
    elif after:
        run.add(h, "Xid", ("SKIP", "内核日志不可读，无法比对 Xid"))
        run.add(h, "PCIe_AER", ("SKIP", "内核日志不可读，无法比对 PCIe AER"))


def check_tar(path):
    try:
        with tarfile.open(path, "r:gz") as tf:
            files = [p for p in tf if p.isfile() and p.size]
            if files:
                return "PASS", f"回收 {len(files)} 个文件"
    except tarfile.TarError as e:
        return "INCOMPLETE", str(e)
    return "INCOMPLETE", "附件为空"


def diag(run, h, test, file):
    """Run dcgmi diag supporting both DCGM 4.8+ (--stats-prefix) and DCGM 4.7 (--statspath)."""
    g_cnt = run.gpus_per_tray
    prefix = f"{run.name}-{test}"
    base = f"/var/tmp/{prefix}-dcgm"
    extra_params = ["-p", "nvbandwidth.is_allowed=true"] if test == "4" else []
    dcgm_img = _cfg_img(run, "dcgm_image", "GB300_DCGM_IMAGE")
    raw_diag = run.cmd(h, file, bash('''
test_name=$1
prefix=$2
base=$3
dcgm_img=$4
shift 4
if command -v dcgmi >/dev/null 2>&1; then
    if dcgmi diag --help 2>&1 | grep -q -- '--stats-prefix'; then
        exec dcgmi diag -r "$test_name" -j --stats-prefix "$prefix" --log-filename "${prefix}.log" "$@"
    else
        mkdir -m 0750 -p -- "$base"
        if [[ $EUID == 0 ]] && id -u nvidia-dcgm >/dev/null 2>&1; then
            chown nvidia-dcgm -- "$base"
        fi
        exec dcgmi diag -r "$test_name" -j --statspath "$base" --log-filename "${prefix}.log" "$@"
    fi
elif [[ -n "$dcgm_img" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$dcgm_img" >/dev/null 2>&1; then
    exec docker run --pull=never --rm --gpus all --net=host --ipc=host --entrypoint bash "$dcgm_img" -c '
        started_he=0
        if ! dcgmi discovery -l </dev/null >/dev/null 2>&1; then
            nv-hostengine </dev/null >/dev/null 2>&1 || true
            started_he=1
            sleep 1
        fi
        trap "(( started_he == 1 )) && nv-hostengine -t </dev/null >/dev/null 2>&1 || true" EXIT
        tname=$1; pfx=$2; shift 2
        if dcgmi diag --help 2>&1 | grep -q -- "--stats-prefix"; then
            dcgmi diag -r "$tname" -j --stats-prefix "$pfx" "$@"
        else
            dcgmi diag -r "$tname" -j "$@"
        fi
    ' _ "$test_name" "$prefix" "$@"
else
    exit 77
fi
''', test, prefix, base, dcgm_img, *extra_params),
            lambda t: ck.dcgm(t, test, gpus_per_tray=g_cnt), 10800, allow_skip=True)
    if test == "4" and raw_diag and ck.evaluate(lambda s: ck.dcgm(s, "4", gpus_per_tray=g_cnt), raw_diag)[0] == "PASS":
        try:
            root = ck.dcgm_root(json.loads(raw_diag))
            bad_per_gpu = {g: 0 for g in range(g_cnt)}
            for cat in root.get("test_categories", []):
                for t_item in cat.get("tests", []):
                    for r in t_item.get("results", []):
                        gid = r.get("entity_id")
                        st = str(r.get("status", "")).strip().lower()
                        if gid in bad_per_gpu and st not in ("pass", "passed"):
                            bad_per_gpu[gid] += 1
            for gid, cnt in bad_per_gpu.items():
                run.metric("03_gpu_health", h, f"GPU{gid}", "dcgm_l4_fail_skip", cnt)
        except Exception:
            pass
    run.cmd(h, f"stats_{test}.tar.gz", bash('''
prefix=$1
base=$2
nvvs_dir=$3
if [[ -d "$base" ]] && ls -A "$base" >/dev/null 2>&1; then
    exec tar -czf - -C "$base" .
fi
for d in "$nvvs_dir" /var/log/nvvs; do
    if [[ -d "$d" ]]; then
        shopt -s nullglob
        matches=("$d"/*"${prefix}"*)
        if (( ${#matches[@]} > 0 )); then
            exec tar -czf - -C "$d" "${matches[@]##*/}"
        fi
    fi
done
exit 77
''', prefix, base, str(run.dcgm / "nvvs")), check_tar, limit=300, binary=True, optional=True)
    run.cmd(h, f"nvvs_{test}.log", bash('''
for f in "$1" /var/log/nvvs/"$2" /var/log/nvvs/nvvs.log; do
    [[ -s "$f" ]] && exec cat "$f"
done
exit 77
''', str(run.dcgm / "nvvs" / f"{prefix}.log"), f"{prefix}.log"),
            lambda p: ck.collected("x" if p.stat().st_size else ""), binary=True, optional=True)


def burnin_verify(run):
    """Post-burn or post-reboot GEMM check and NCCL allreduce/alltoall."""
    himg = _cfg_img(run, "hpc_image", "GB300_HPC_IMAGE")
    run.parallel("逐卡 GEMM 正确性复验", lambda h: gemm(run, h, "check", {}))
    checked_ops = 0
    for op in ("allreduce", "alltoall"):
        nccl_args = mpi(run, "microbenchmarks/nccl_tests.sh",
                        ["--op", op, "--test-params", "-b 8 -e 1G -f 2 -g 1 -c 1"],
                        run.total_gpus, with_gpu_affinity=False)
        nccl_args[1:1] = nccl_env(run, run.total_gpus)
        def post_nccl_check(t, op_name=op):
            nonlocal checked_ops
            status = score_collective(t, run.total_gpus, op_name, 2**30, run)
            if status[0] != "PASS":
                return status
            rows = ck.nccl_table(t)
            checked_ops += 1
            peak = max(max(r["oop_busbw"], r["ip_busbw"]) for r in rows)
            run.metric("05_power_burnin", HEAD, f"{run.total_gpus}GPU_post_nccl",
                       f"post_burnin_{op_name}_peak_busbw", round(peak, 2), "GB/s")
            return "PASS", f"烤机后 {run.total_gpus} 卡 NCCL {op_name} #wrong=0，峰值 {peak:.1f} GB/s"
        run.cmd(HEAD, f"post_burnin_nccl_{run.total_gpus}_{op}.log",
                _hpc_wrap(run, nccl_args, run.total_gpus)
                if himg else bash('[[ -x "$1/microbenchmarks/nccl_tests.sh" ]] || exit 77; cd "$1"; shift; exec "$@"',
                                  run.hpc, *nccl_args),
                post_nccl_check, 600, allow_skip=True, check_stderr=True)
    if checked_ops == 2:
        run.metric("05_power_burnin", HEAD, "rack", "burnin_collective_wrong_count", 0)


def debug(run, h):
    run.cmd(h, "nvdebug_final.tar.gz", bash('''
command -v "$1" >/dev/null || exit 77
mkdir -p -- "$2"
"$1" collect --local --dut-name "$(hostname)" -o "$2" >&2
tar -czf - -C "$2" .
''', os.environ["NVDEBUG_BIN"], str(run.root / "nvdebug_final")), check_tar, 3600,
            binary=True, optional=True)


def mndiag(run, plugin, tag, params, budget):
    if run.cancel.is_set():
        return
    g_cnt = run.gpus_per_tray
    expected_gpus = set(range(g_cnt))
    run.log(f"{tag}  {params}")
    def metadata(p):
        try:
            s = p.stat()
            return (s.st_ino, s.st_mtime_ns, s.st_size)
        except OSError:
            return None
    files = {k: run.dcgm / f"dcgm_mndiag_{plugin}_{k}.txt" for k in ("stdout", "stderr")}
    before = {k: metadata(p) for k, p in files.items()}
    start = time.monotonic()
    raw = run.cmd(HEAD, tag+".json", ["dcgmi", "mndiag", "--hostfile", str(run.hostfile),
            "--run", plugin, "--parameters", params, "-j"],
            lambda t: ck.dcgm(t, plugin, run.hosts, gpus_per_tray=g_cnt), budget+300)
    elapsed = time.monotonic()-start
    # Preserve the original head report and give each tray its own matching entity rows.
    try:
        doc = json.loads(raw)
        root = ck.dcgm_root(doc)
        test = root["test_categories"][0]["tests"][0]
        nodes = root.get("hosts") or doc["hosts"]
        by_name = {n["hostname"]: n["host_id"] for n in nodes}
        for h in run.hosts:
            rows = [r for r in test.get("results", []) if h in by_name and r["host_id"] == by_name[h]
                    and ck.dcgm_gpu(r)]
            file = tag+".entities.json"
            (run.folder(h)/file).write_text(json.dumps(rows, indent=2), encoding="utf-8")
            states = {int(r["entity_id"]): r["status"] for r in rows}
            state = ck.worst(ck.diag_status(r) for r in rows)
            if state not in ("FAIL", "ERROR") and (set(states) != expected_gpus or len(rows) != g_cnt):
                state = "INCOMPLETE"
            run.add(h, tag, (state, str(states)), evidence=file)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        for h in run.hosts:
            run.add(h, tag, ("INCOMPLETE", "未取得有效的逐卡结果"))
    if plugin == "mnubergemm":
        run.add(HEAD, "pulse_duration", ck.verdict(elapsed >= budget, f"脉冲压力 {elapsed:.2f}/{budget}s"))
    for stream, src in files.items():
        dest = run.head / f"{tag}.{stream}.txt"
        matrix = tag == "comm_mndiag_mnnvbandwidth" and stream == "stdout"
        try:
            if metadata(src) == before[stream]:
                raise OSError("未发现本轮更新")
            shutil.copyfile(src, dest)
            if matrix:
                text = dest.read_text(encoding="utf-8", errors="replace")
                result = ck.evaluate(lambda s: ck.bandwidth(s, ["multinode_"+n for n in SUT],
                                                             run.total_gpus, run.site["mut_gbs"],
                                                             run.site["min_pair_ratio"]), text)
                for mname in ["multinode_"+n for n in SUT]:
                    per_g = ck.bandwidth_per_gpu(text, mname, run.total_gpus)
                    for gid, stats in per_g.items():
                        run.metric("04_comm_interconnect", HEAD, f"RANK{gid}",
                                   f"{mname}_mean_gbs", stats["mean"], "GB/s",
                                   note=f"peers={stats['valid_peers']} min={stats['min']} p5={stats['p5']}")
                if result[0] == "PASS" and ck.evaluate(
                        lambda s: ck.dcgm(s, plugin, run.hosts, gpus_per_tray=g_cnt), raw)[0] == "PASS":
                    run.metric("01_rack_joint", HEAD, "rack", "mut_verified", 1)
                mat_sum = ck.bandwidth_matrix_summary(text, "multinode_" + SUT[0], run.total_gpus)
                if mat_sum:
                    run.metric("01_rack_joint", HEAD, "rack", "mut_valid_directed_pairs", mat_sum["valid_pairs"])
                    if mat_sum["failed_pairs"] or result[0] == "PASS":
                        run.metric("01_rack_joint", HEAD, "rack", "mut_failed_pairs", mat_sum["failed_pairs"])
                    run.metric("01_rack_joint", HEAD, "rack", "mut_all_pairs_mean_gbs", mat_sum["mean_gbs"], "GB/s")
            else:
                result = ("PASS", "已采集")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            result = ("INCOMPLETE", f"{src} {exc}")
        run.add(HEAD, dest.name, result, optional=not matrix)


# Every process records its physical device before entering an HPC launcher.
RANK_EXEC = r'''
g=$OMPI_COMM_WORLD_LOCAL_RANK
mapfile -t ids < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ ${#ids[@]} == 4 && $g -lt 4 ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${ids[*]}")
printf 'GB300_RANK %s %s %s %s %s\n' "$OMPI_COMM_WORLD_RANK" "$OMPI_COMM_WORLD_SIZE" \
    "$(hostname -s)" "$g" "${ids[g]}"
if [[ $OMPI_COMM_WORLD_RANK == 0 && $1 == ./hpl-mxp.sh ]]; then
    printf 'GB300_HPL %s\n' "$*"
fi
exec "$@"
'''


def rank_proof(text, run, n, host=HEAD):
    hosts = run.hosts[:n//4] if host == HEAD else [host]
    expected = {h: {int(row[0]): row[1] for row in csv.reader(
        stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True)} for h in hosts}
    rows = re.findall(r"(?m)^GB300_RANK (\d+) (\d+) (\S+) (\d+) (GPU-\S+)", text)
    if len(rows) != n or {int(row[0]) for row in rows} != set(range(n)):
        raise ValueError(f"MPI 实际 rank 不全或重复 {len(rows)}/{n}")
    mapping = {}
    for rank, size, name, gpu, uid in rows:
        i, g = int(rank), int(gpu)
        if int(size) != n or i % 4 != g or expected[hosts[i//4]].get(g) != uid:
            raise ValueError(f"rank {i} 的托盘、GPU 序号或 UUID 不符")
        mapping[i] = (name, g)
    if len(set(mapping.values())) != n or len({v[0] for v in mapping.values()}) != len(hosts):
        raise ValueError("MPI 主机名或设备重复")
    return mapping


def mpi(run, relative, params, ranks=None, with_gpu_affinity=True):
    g_cnt = run.gpus_per_tray
    if ranks is None:
        ranks = g_cnt
    args = ["mpirun"]
    if run.user == "root" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        args.append("--allow-run-as-root")
    if ranks > g_cnt:
        path = run.hostfile
        if ranks != run.total_gpus:
            path = run.head / f"hosts_{ranks}.txt"
            path.write_text("\n".join(run.hosts[:ranks//g_cnt]) + "\n", encoding="utf-8")
        args.extend(["--hostfile", str(path)])
    affinity = AFFINITY if with_gpu_affinity else AFFINITY[:4]
    command = [f"./{relative}", *params, *affinity] if relative else ["/bin/true"]
    command = bash(RANK_EXEC, *command)
    return [*args, "-np", str(ranks), "--map-by", f"ppr:{g_cnt}:node", "--rank-by", "slot",
            "--bind-to", "none", "--wdir", run.hpc, *command]


def hpl_args(site, tray=False, fp8=False):
    prefix = "hpl_single_" if tray else "hpl_"
    return ["--nprow", str(site[prefix+"nprow"]), "--npcol", str(site[prefix+"npcol"]),
            "--nporder", "row", "--n", str(site[prefix+"n"]), "--nb", str(site["hpl_nb"]),
            "--sloppy-type", "FP8" if fp8 else site["hpl_type"]]


def hpl_proof(text, run, host=HEAD, fp8=False):
    tray = host != HEAD
    rank_proof(text, run, 4 if tray else run.total_gpus, host)
    launch = "GB300_HPL ./hpl-mxp.sh " + " ".join(hpl_args(run.site, tray, fp8))
    if launch + " " not in text:
        raise ValueError("HPL-MxP 启动规模或精度不符")


def launch_check(run):
    """Use the exact same hosts and container launchers as the real workloads."""
    n = run.total_gpus
    if os.name == "posix":
        with open(BOOT[-1], encoding="utf-8") as f:
            if f.read().strip() != run.snapshot[run.hosts[0]]["boot"]:
                run.add(HEAD, "controller", ("FAIL", "请在清单第一台托盘 T01 执行"))
                run.add(HEAD, "MPI、DCGM、torchrun 启动验证", ("SKIP", "当前主控不是 T01"))
                return
    def verify(text):
        mapping = rank_proof(text, run, n)
        return "PASS", f"已核对 {len(mapping)} 个 MPI 进程的托盘和 GPU UUID"
    run.cmd(HEAD, "mpi_ranks.log", _hpc_wrap(run, mpi(run, "", [], n), n), verify, 240)
    mndiag(run, "mnnvbandwidth", "dcgm_launch",
           "mnnvbandwidth.targetNumPairs=72;mnnvbandwidth.bufferSize=8;mnnvbandwidth.testSamples=1", 300)
    run.parallel("72 卡 torchrun / AllReduce 启动验证", lambda h: power.sustained_gpu(run, h, probe=True))


def gemm(run, h, mode, values):
    g_cnt = run.gpus_per_tray
    file = f"gpu_gemm_{mode}"
    path = f"{run.root}/{file}"
    himg = _cfg_img(run, "hpc_image", "GB300_HPC_IMAGE")
    args = mpi(run, "microbenchmarks/gemm_tests.sh",
               ["--params", f"--type=fp64emu2 --mode={mode} --iter=128 --verbose"], ranks=g_cnt)
    wrapper = args.index("./microbenchmarks/gemm_tests.sh")
    args[wrapper:wrapper] = bash('''
out=$1
shift
exec "$@" > "$out.$OMPI_COMM_WORLD_LOCAL_RANK"
''', path)
    raw = run.cmd(h, file+".log", bash('''
out=$1; hpc_dir=$2; n_gpu=$3; himg=$4; shift 4
mkdir -p -- "$(dirname "$out")"
rc=0
if [[ -x "$hpc_dir/microbenchmarks/gemm_tests.sh" ]]; then
    cd "$hpc_dir"
    "$@" || rc=$?
elif [[ -n "$himg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$himg" >/dev/null 2>&1; then
    c_args=()
    for a in "$@"; do
        [[ "$a" == "$hpc_dir" ]] && c_args+=("/workspace") || c_args+=("$a")
    done
    if [[ "${c_args[0]}" == "mpirun" && "${c_args[1]}" != "--allow-run-as-root" ]]; then
        c_args=("mpirun" "--allow-run-as-root" "${c_args[@]:1}")
    fi
    docker run --pull=never --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
        -v "$(dirname "$out"):$(dirname "$out")" -w /workspace "$himg" "${c_args[@]}" || rc=$?
else
    exit 77
fi
for ((g=0; g<n_gpu; g++)); do
    echo "===== GPU $g ====="
    if [[ -s "$out.$g" ]]; then cat "$out.$g"; else rc=1; fi
done
exit "$rc"
''', path, run.hpc, str(g_cnt), himg, *args), limit=1800, allow_skip=True)
    if not raw:
        return
    def summary(t):
        rank_proof(raw, run, g_cnt, h)
        if re.search(r"\b(failed|incorrect|mismatch|not passed)\b|(?:errors?|drops?)\s*[:=]\s*[1-9]|\b[1-9]\d* errors?\b",
                     t+"\n"+raw, re.I):
            return "FAIL", "GEMM 错误或掉速"
        blocks = t.split("===== GPU ")[1:]
        if ([b.split()[0] for b in blocks] != [str(g) for g in range(g_cnt)]):
            return "INCOMPLETE", "逐卡摘要缺失或编号重复"
        steady_drop_gpus = []
        for g, block in enumerate(blocks):
            info = block.partition("\n")[2].strip()
            if mode == "check":
                if not info or not re.search(r"\b(passed|no errors?|0 errors?|errors?\s*[:=]\s*0)\b", info, re.I):
                    return "INCOMPLETE", f"GPU{g} 正确性摘要需复核"
            else:
                found = re.search(r"(?im)^\s*mean\s*[:=]\s*("+ck.NUM+r")(?=\s|$)", info)
                if not found:
                    return "INCOMPLETE", "未识别平均算力"
                val = ck.number(found[1], True)
                values[f"{h}/GPU{g}"] = val
                med_m = re.search(r"\bmedian\s*=\s*("+ck.NUM+r")", info, re.I)
                min_m = re.search(r"\bmin\s*=\s*("+ck.NUM+r")", info, re.I)
                max_m = re.search(r"\bmax\s*=\s*("+ck.NUM+r")", info, re.I)
                # Count instantaneous drop CSV rows after "perf drops below ...:"; ignore cold iter 0.
                drop_rows = []
                if "perf drops below" in info.lower():
                    after_hdr = re.split(r"perf drops below[^\n]*\n", info, maxsplit=1, flags=re.I)[-1]
                    for line in after_hdr.splitlines():
                        s = line.strip()
                        if not s or s.startswith("--"):
                            break
                        cols = [c.strip() for c in s.split(",")]
                        if len(cols) >= 4 and cols[3].isdigit():
                            drop_rows.append(int(cols[3]))
                steady_drops = [it for it in drop_rows if it > 0]
                if len(steady_drops) >= 3:
                    steady_drop_gpus.append(f"GPU{g}({len(steady_drops)}次)")
                note_parts = []
                if med_m:
                    note_parts.append(f"median={med_m[1]}")
                if min_m and max_m:
                    note_parts.append(f"min={min_m[1]} max={max_m[1]}")
                if drop_rows:
                    note_parts.append(f"drops={len(drop_rows)}(steady={len(steady_drops)})")
                run.metric("06_gpu_compute", h, f"GPU{g}", "fp64emu2_mean", val, "GFLOP/s",
                           note=" ".join(note_parts))
        if steady_drop_gpus:
            return "FAIL", f"GEMM 稳态掉速 {', '.join(steady_drop_gpus)}"
        return "PASS", f"{g_cnt} 卡 GEMM 结果见摘要"
    run.cmd(h, file+"_summary.log", bash('''
hpc_dir=$1; out=$2; n_gpu=$3; himg=$4; shift 4
if [[ -d "$hpc_dir" ]]; then
    cd "$hpc_dir"
    for parser in ./microbenchmarks/gemm_parse_results.sh ./gemm_tests/gemm_parse_results.sh ./gemm_parse_results.sh; do
        if [[ -x $parser ]]; then
            for ((g=0; g<n_gpu; g++)); do
                echo "===== GPU $g ====="
                "$parser" "$@" "$out.$g"
            done
            exit 0
        fi
    done
fi
if [[ -n "$himg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$himg" >/dev/null 2>&1; then
    exec docker run --pull=never --rm -v "$(dirname "$out"):$(dirname "$out"):ro" -w /workspace "$himg" bash -c '
        set -e
        out=$1; n_gpu=$2; shift 2
        for parser in ./microbenchmarks/gemm_parse_results.sh ./gemm_tests/gemm_parse_results.sh ./gemm_parse_results.sh; do
            if [[ -x $parser ]]; then
                for ((g=0; g<n_gpu; g++)); do
                    echo "===== GPU $g ====="
                    "$parser" "$@" "$out.$g"
                done
                exit 0
            fi
        done
        exit 127
    ' _ "$out" "$n_gpu" "$@"
fi
exit 127
''', run.hpc, path, str(g_cnt), himg,
            *(["--correctness"] if mode == "check" else ["--stats", "--drops"])), summary)


def spread(run, label, values, count, median_ratio=None):
    if len(values) != count:
        run.add(HEAD, label, ("INCOMPLETE", f"可用测量 {len(values)}/{count}"))
        return
    vals = list(values.values())
    mean = statistics.mean(vals)
    med = statistics.median(vals)
    min_key = min(values, key=values.get)
    min_val = values[min_key]
    deviation = (max(vals)-min_val)*100/mean
    ratio = min_val / med if med > 0 else 0.0
    ok = deviation <= run.site["spread_percent"]
    ratio_note = ""
    if median_ratio is not None:
        ok = ok and (ratio >= median_ratio)
        ratio_note = f"，最低/中位 {ratio*100:.2f}%（下限 {median_ratio*100:.0f}%）"
    run.add(HEAD, label, ck.verdict(
        ok, f"均值 {mean:.2f}，中位 {med:.2f}，极差/均值 {deviation:.2f}%（限值 {run.site['spread_percent']}%）"
            f"{ratio_note}，最低 {min_key}"))


def paired_c2c(run, h, affinity):
    """Launch two independently bound GPUs per Grace and retain overlap proof."""
    for node in (0, 1):
        ids = [g for g, cpu in affinity.items() if cpu == node]
        script = r'''
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
node=$1; shift
pids=()
for g in "$@"; do
    (
        date +%s%N > "$tmp/$g.start"
        id=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
        CUDA_VISIBLE_DEVICES="$id" numactl --cpunodebind="$node" --membind="$node" \
            nvbandwidth --format json -t host_to_device_memcpy_ce device_to_host_memcpy_ce > "$tmp/$g.json"
        date +%s%N > "$tmp/$g.end"
    ) &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for g in "$@"; do
    echo "=== $g $(cat "$tmp/$g.start") $(cat "$tmp/$g.end")"
    cat "$tmp/$g.json"
    echo
done
'''
        def check(t):
            spans = {}
            for block in re.split(r"(?m)^=== ", t)[1:]:
                header, _, payload = block.partition("\n")
                g, start, end = map(int, header.split())
                spans[g] = (start, end)
                result = ck.bandwidth(payload, C2C[:2], 1, run.site["minima"]["c2c"])
                if result[0] != "PASS":
                    return result
                for name in C2C[:2]:
                    val = ck.bandwidth_per_gpu(payload, name, 1)[0]["value"]
                    run.metric("04_comm_interconnect", h, f"GPU{g}", "paired_" + name, val, "GB/s")
            return ck.verdict(set(spans) == set(ids) and max(a for a, _ in spans.values()) <
                              min(b for _, b in spans.values()), f"NUMA{node} 双 GPU 并发窗口 {spans}")
        run.cmd(h, f"paired_c2c_{node}.log", bash(script, str(node), *map(str, ids)), check, 1800)


def gpu(run):
    g_cnt = run.gpus_per_tray
    run.parallel("DCGM Level 1", lambda h: diag(run, h, "1", "gpu_diag_r1.json"))
    fp64 = {}
    for mode in ("check", "perf"):
        run.parallel("GEMM fp64emu2 "+mode, lambda h: gemm(run, h, mode, fp64))
    if fp64:
        spread(run, "fp64emu2", fp64, run.total_gpus, run.site["median_ratio_gpu"])

    rounds = run.site["gemm_rounds"]
    mnk = str(run.site["gemm_mnk"])
    gemm_helper = str(run.script_dir / "tools" / "gpu_gemm_bench.py")
    fp4_kernel = run.site["kernels"].get("fp4") or (run.script_dir/"configs/fp4_kernel.txt").read_text().strip()
    for label in ("bf16", "fp8", "fp4", "tf32", "fp64"):
        values = {}
        is_opt = label in ("tf32", "fp64")
        def benchmark(h):
            uuids = {int(row[0]): row[1] for row in csv.reader(
                stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True)}
            from concurrent.futures import ThreadPoolExecutor
            def on_gpu(g):
                def score(t):
                    if label == "fp4":
                        per_round = ck.cutlass(t, fp4_kernel, rounds)
                    else:
                        doc = json.loads(t)
                        size = min(int(mnk), 8192) if label == "fp64" else int(mnk)
                        if (doc["uuid"] != uuids[g] or doc["dtype"] != label or doc["shape"] != [size]*3
                                or doc["verified"] is not True or len(doc["sample_max_abs_errors"]) != rounds+1
                                or any(ck.number(v) < 0 for v in doc["sample_max_abs_errors"])
                                or len(doc["round_tflops"]) != rounds):
                            return "FAIL", "GEMM 设备、规格或数值校验不符"
                        per_round = [ck.number(v, positive=True) for v in doc["round_tflops"]]
                    value = statistics.median(per_round)
                    values[f"{h}/GPU{g}"] = value
                    run.metric("06_gpu_compute", h, f"GPU{g}", f"{label}_median_tflops",
                               round(value, 2), "TFLOP/s",
                               note=f"mnk={mnk} rounds={[round(v, 2) for v in per_round]}")
                    return ck.threshold(value, run.site["minima"].get(label), "TFLOP/s")
                pimg = _cfg_img(run, "pytorch_image", "GB300_PYTORCH_IMAGE")
                run.cmd(h, f"{label}_gpu{g}.log", bash('''
uuid=$1; cbin=$2; kernel=$3; rounds=$4; helper=$5; label=$6; mnk=$7; pimg=$8
export CUDA_VISIBLE_DEVICES="$uuid"
if [[ "$label" == fp4 ]]; then
    args=(--operation=block_scaled_gemm --kernels="$kernel" --A=fe2m1 --B=fe2m1)
    "$cbin" "${args[@]}" --m=1024 --n=1024 --k=1536 --verification-enabled=true \
        --verification-required=true --verification-providers=host --warmup-iterations=1 --profiling-iterations=1
    for ((r=1; r<=rounds; r++)); do
        echo "===== ROUND $r ====="
        "$cbin" "${args[@]}" --m="$mnk" --n="$mnk" --k="$mnk" --verification-enabled=false \
            --warmup-iterations=20 --profiling-iterations=50
    done
else
    args=(--dtype "$label" --m "$mnk" --n "$mnk" --k "$mnk" --rounds "$rounds")
    if [[ -n "$pimg" ]]; then
        exec docker run --pull=never --rm --gpus all --ipc=host --ulimit memlock=-1 \
            -e CUDA_VISIBLE_DEVICES="$uuid" -v "$helper:/tmp/gpu_gemm_bench.py:ro" --entrypoint python3 \
            "$pimg" /tmp/gpu_gemm_bench.py "${args[@]}"
    fi
    exec python3 "$helper" "${args[@]}"
fi
''', uuids[g], run.site["cutlass_bin"], fp4_kernel, str(rounds),
                        gemm_helper, label, mnk, pimg), score, 2400, optional=is_opt, allow_skip=True)
            with ThreadPoolExecutor(max_workers=g_cnt) as pool:
                list(pool.map(on_gpu, range(g_cnt)))
        run.parallel(f"稠密 GEMM {label}（{mnk}^3, {rounds} 轮中位数）", benchmark)
        if values and not is_opt:
            spread(run, label, values, run.total_gpus, run.site["median_ratio_gpu"])

    # HBM (required copy_sm + optional read_sm/write_sm/copy_tma) & C2C
    hbm_values = {}
    himg = _cfg_img(run, "hpc_image", "GB300_HPC_IMAGE")
    def run_hbm(h):
        raw = run.cmd(h, "HBM.json", _nvbw_cmd(run, ["-t", "device_local_copy_sm"]),
                      lambda t: ck.bandwidth(t, ["device_local_copy_sm"], g_cnt,
                                             run.site["minima"].get("hbm"),
                                             run.site["median_ratio_gpu"]),
                      1800, allow_skip=True)
        if raw:
            per_g = ck.bandwidth_per_gpu(raw, "device_local_copy_sm", g_cnt)
            for gid, st in per_g.items():
                tb_s = round(st["value"] / 1000.0, 4)
                hbm_values[f"{h}/GPU{gid}"] = st["value"]
                run.metric("06_gpu_compute", h, f"GPU{gid}", "hbm_copy_sm_gbs", st["value"], "GB/s")
                run.metric("06_gpu_compute", h, f"GPU{gid}", "hbm_copy_sm_tbs", tb_s, "TB/s")
        run.cmd(h, "HBM_detail.json", _nvbw_cmd(run, ["-t", *HBM_EXTRA]),
                lambda t: ck.bandwidth(t, HBM_EXTRA, g_cnt), 1800, optional=True, allow_skip=True)
        # HPC-Benchmarks GPU STREAM measures true R+W HBM3e Triad (directly matching 8 TB/s spec)
        def parse_gpu_stream(t):
            blocks = re.findall(r"(?ms)^===== GPU (\d+) (GPU-\S+) =====\n(.*?)(?=^===== GPU |\Z)", t)
            uuids = {int(row[0]): row[1] for row in csv.reader(
                stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True)}
            if len(blocks) != g_cnt or {int(i): u for i, u, _ in blocks} != uuids:
                return "INCOMPLETE", "GPU STREAM 设备标识缺失或重复"
            vals = []
            for idx, _, body in blocks:
                triads = re.findall(r"(?im)^\s*Triad:\s*(" + ck.NUM + r")(?=\s|$)", body)
                if re.search(r"failed|validation error", body, re.I):
                    return "FAIL", f"GPU{idx} STREAM 校验失败"
                if len(triads) != 1:
                    return "INCOMPLETE", f"GPU{idx} STREAM Triad 缺失或重复"
                tbs = ck.number(triads[0], True) / 1e6
                vals.append(tbs)
                run.metric("06_gpu_compute", h, f"GPU{idx}", "hbm_stream_triad_tbs", round(tbs, 4), "TB/s")
            if min(vals) < run.site["minima"]["hbm_stream"]:
                return "FAIL", f"GPU STREAM 低于下限 {min(vals):.3f} TB/s"
            return "PASS", f"GPU STREAM Triad min={min(vals):.3f} max={max(vals):.3f} TB/s"
        run.cmd(h, "HBM_stream_gpu.log", bash('''
hpc_dir=$1; n_gpu=$2; himg=$3
if [[ -x "$hpc_dir/stream-gpu-test.sh" ]]; then
    for ((g=0; g<n_gpu; g++)); do
        id=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
        echo "===== GPU $g $id ====="
        CUDA_VISIBLE_DEVICES="$id" "$hpc_dir/stream-gpu-test.sh" --d 0
    done
elif [[ -n "$himg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$himg" >/dev/null 2>&1; then
    exec docker run --pull=never --rm --gpus all --ipc=host --ulimit memlock=-1 -w /workspace "$himg" bash -c '
        set -e
        for ((g=0; g<$1; g++)); do
            id=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
            echo "===== GPU $g $id ====="
            CUDA_VISIBLE_DEVICES="$id" ./stream-gpu-test.sh --d 0
        done
    ' _ "$n_gpu"
else
    exit 77
fi
''', run.hpc, str(g_cnt), himg), parse_gpu_stream, 900, optional=False, allow_skip=True)
    run.parallel("HBM 显存带宽", run_hbm)
    if hbm_values:
        spread(run, "HBM", hbm_values, run.total_gpus, run.site["median_ratio_gpu"])

    def run_c2c(h):
        from gb300.rack import gpu_affinity
        affinity = gpu_affinity(run.cmd(h, "c2c_topology.log", ["nvidia-smi", "topo", "-m"]))
        if affinity != {0: 0, 1: 0, 2: 1, 3: 1}:
            run.add(h, "c2c_affinity", ("INCOMPLETE", f"与 MPI 绑核布局不符 {affinity}"))
            run.add(h, "C2C", ("SKIP", "GPU 与 CPU 亲和性未确认"))
            return
        paired_c2c(run, h, affinity)
        raw = run.cmd(h, "C2C.json", _nvbw_cmd(run, ["-t", *C2C]),
                      lambda t: ck.bandwidth(t, C2C, g_cnt, run.site["minima"]["c2c"], 0.90), 1800, allow_skip=True)
        raw_sm = run.cmd(h, "C2C_sm.json", _nvbw_cmd(run, ["-t", *C2C_SM]),
                         lambda t: ck.bandwidth(t, C2C_SM, g_cnt, run.site["minima"]["c2c"], 0.90), 1800, optional=True, allow_skip=True)
        for src_raw, pairs in ((raw, (("host_to_device_memcpy_ce", "c2c_h2d_gbs"),
                                      ("device_to_host_memcpy_ce", "c2c_d2h_gbs"))),
                               (raw_sm, (("host_to_device_memcpy_sm", "c2c_h2d_sm_gbs"),
                                         ("device_to_host_memcpy_sm", "c2c_d2h_sm_gbs")))):
            if src_raw:
                for name, mkey in pairs:
                    for gid, st in ck.bandwidth_per_gpu(src_raw, name, g_cnt).items():
                        run.metric("04_comm_interconnect", h, f"GPU{gid}", mkey, st["value"], "GB/s")
    run.parallel("C2C / 主机互联带宽 (CE + SM)", run_c2c)

    if run.site.get("cuda_samples_dir"):
        def run_samples(h):
            sdir = run.site["cuda_samples_dir"]
            for sample in ("deviceQuery", "bandwidthTest", "p2pBandwidthLatencyTest"):
                run.cmd(h, f"cuda_sample_{sample}.log",
                        bash('[[ -x "$1/$2" ]] || exit 77; exec "$1/$2"', sdir, sample),
                        lambda t: ck.verdict("FAIL" not in t.upper() and "ERROR" not in t.upper(),
                                             "CUDA Sample 通过"),
                        300, optional=True, allow_skip=True)
        run.parallel("CUDA Samples 功能验证", run_samples)

    if run.site.get("hpl_single_tray"):
        tray_hpl = {}
        def run_tray_hpl(h):
            def score_tray_hpl(t):
                hpl_proof(t, run, h)
                error, mxp, _ = ck.hpl_summary(t)
                if error:
                    return error
                tf = mxp[0] / 1e3
                tray_hpl[h] = tf
                run.metric("06_gpu_compute", h, "tray", "hpl_mxp_tray_tflops", round(tf, 2), "TFLOP/s")
                return "PASS", f"单托盘 HPL-MxP {tf:.1f} TFLOP/s"
            hpl_tray_args = mpi(run, "hpl-mxp.sh", hpl_args(run.site, tray=True), g_cnt)
            run.cmd(h, f"gpu_{g_cnt}_hpl_mxp_tray.log",
                    _hpc_wrap(run, hpl_tray_args, g_cnt) if himg else
                    bash('[[ -x "$1/hpl-mxp.sh" ]] || exit 77; cd "$1"; shift; exec "$@"',
                         run.hpc, *hpl_tray_args),
                    score_tray_hpl, 3600, optional=True, allow_skip=True, check_stderr=True)
        run.parallel("单托盘 HPL-MxP 一致性核查", run_tray_hpl)
        if len(tray_hpl) == run.trays:
            spread(run, "HPL_MxP_Tray", tray_hpl, run.trays, run.site["median_ratio_gpu"])

    if not group_ready(run, "整柜 HPL-MxP"):
        run.parallel("DCGM Level 4", lambda h: diag(run, h, "4", "gpu_diag_r4.json"))
        return
    run.log("整柜 HPL-MxP")
    def hpl(t, tag_suffix=""):
        hpl_proof(t, run, fp8=bool(tag_suffix))
        error, mxp, lu = ck.hpl_summary(t)
        if error:
            return error
        if not tag_suffix:
            run.metric("01_rack_joint", HEAD, "rack", "hpl_mxp_residual_passed", 1)
        pf, pg = mxp[0] / 1e6, mxp[1] / 1e3
        run.metric("01_rack_joint", HEAD, "rack", f"hpl_mxp{tag_suffix}_pflops", round(pf, 4), "PFLOP/s",
                   note=f"per_gpu={pg:.2f} TFLOP/s")
        lu_note = ""
        if lu:
            lu_pf, lu_pg = lu[0] / 1e6, lu[1] / 1e3
            run.metric("01_rack_joint", HEAD, "rack", f"hpl_mxp{tag_suffix}_lu_pflops", round(lu_pf, 4),
                       "PFLOP/s", note=f"per_gpu={lu_pg:.2f} TFLOP/s")
            lu_note = f"，LU {lu_pf:.3f} PFLOP/s ({lu_pg:.1f} TFLOP/s/卡)"
        return "PASS", f"残差通过 HPL-MxP {pf:.3f} PFLOP/s ({pg:.1f} TFLOP/s/卡){lu_note}"
    run.cmd(HEAD, f"gpu_{run.total_gpus}_hpl_mxp.log",
            _hpc_wrap(run, mpi(run, "hpl-mxp.sh", hpl_args(run.site), run.total_gpus), run.total_gpus),
            lambda t: hpl(t, ""), 10800, cwd=run.hpc if os.path.isdir(run.hpc) else None,
            allow_skip=True, check_stderr=True)
    if run.site.get("hpl_extra_fp8") and run.site["hpl_type"] != "FP8":
        run.log("整柜 HPL-MxP (FP8 极限算力)")
        run.cmd(HEAD, f"gpu_{run.total_gpus}_hpl_mxp_fp8.log",
                _hpc_wrap(run, mpi(run, "hpl-mxp.sh", hpl_args(run.site, fp8=True), run.total_gpus), run.total_gpus),
                lambda t: hpl(t, "_fp8"), 10800, cwd=run.hpc if os.path.isdir(run.hpc) else None,
                optional=True, allow_skip=True, check_stderr=True)
    run.parallel("DCGM Level 4", lambda h: diag(run, h, "4", "gpu_diag_r4.json"))


def nccl_env(run, n):
    flags = ["-x", "NCCL_NVLS_ENABLE=1"]
    if n > 4:
        flags += ["-x", "NCCL_MNNVL_ENABLE=1", "-x", "NCCL_DEBUG=INFO",
                  "-x", "NCCL_DEBUG_SUBSYS=INIT,GRAPH,NVLS"]
    return flags


def score_collective(text, n, op, size, run=None, host=HEAD, scaleout=False):
    text = ck.strip_ansi(text)
    result = ck.nccl(text, n, max_bytes=size, op=op, min_bytes=2**23 if scaleout else 8)
    if result[0] != "PASS":
        return result
    ranks = re.findall(r"(?m)^#\s+Rank\s+(\d+).*?\bon\s+(\S+)\s+device\s+(\d+)", text)
    actual = {int(i): (h.split(".")[0], int(g)) for i, h, g in ranks}
    try:
        mapped = rank_proof(text, run, n, host) if run else {}
    except ValueError as exc:
        return "INCOMPLETE", str(exc)
    if len(ranks) != n or actual != mapped:
        return "INCOMPLETE", f"NCCL {n} 个 rank 与现场 GPU 映射不符"
    if scaleout:
        if re.search(r"\bMNNVL (?:1|enabled)\b|NET/Socket\s*:|Using network Socket\b", text, re.I):
            return "FAIL", "外部 RDMA 测试误用 MNNVL 或 Socket"
        devices = {r["device"] for r in run.site["network"] if r["kind"] == "rdma"}
        used = {dev for line in text.splitlines() if "NET/IB" in line
                for dev in re.findall(r"\b(mlx5_\d+):\d+", line)}
        if not devices <= used or not re.search(r"Using network IB\b", text):
            return "INCOMPLETE", "四轨 RDMA 或 NCCL IB 网络未确认"
        return result
    if n > 4:
        if re.search(rf"\bnRanks {n}\b.*\bMNNVL 0\b|\bMNNVL disabled\b", text, re.I):
            return "FAIL", "MNNVL 未启用"
        if not re.search(rf"\bnRanks {n}\b.*\bMNNVL 1\b|\bMNNVL enabled\b", text, re.I):
            return "INCOMPLETE", "缺少 NCCL MNNVL 启用证据"
        if op == "allreduce" and (not re.search(r"\b[1-9]\d* nvls channels\b", text, re.I)
                                  or re.search(r"\b0 nvls channels\b", text, re.I)):
            return "INCOMPLETE", "NVLS 通道未确认"
    if op == "allreduce":
        refs = {4: (681.03, 685.19), 8: (838.38, 841.63), 64: (897.52, 930.48), 72: (883.45, 918.77)}
        for row in ck.nccl_table(text):
            for target, ref in zip((2**33, 2**34), refs[n]):
                if 0 <= target - row["size_bytes"] < max(n*16, 256) and row["oop_busbw"] < ref * 0.9:
                    return "FAIL", f"{n}卡 AllReduce {target//2**30} GiB 低于 {ref*0.9:.2f} GB/s"
    return result


def comm(run):
    g_cnt = run.gpus_per_tray
    start = len(run.records)
    imex = run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"], lambda t: ck.imex(t, run.hosts))
    imex_error = run.blocker(start)

    tray_p2p_means = {}
    def run_p2p(h):
        raw = run.cmd(h, "p2p.json", _nvbw_cmd(run, ["-t", *SUT]),
                      lambda t: ck.bandwidth(t, SUT, g_cnt, run.site["sut_gbs"], run.site["min_pair_ratio"]),
                      1800, allow_skip=True)
        if raw:
            msum = ck.bandwidth_matrix_summary(raw, SUT[0], g_cnt)
            if msum and msum["mean_gbs"] > 0:
                tray_p2p_means[h] = msum["mean_gbs"]
            for name in SUT:
                for gid, st in ck.bandwidth_per_gpu(raw, name, g_cnt).items():
                    run.metric("04_comm_interconnect", h, f"GPU{gid}", f"{name}_mean_gbs",
                               st["mean"], "GB/s",
                               note=f"peers={st['valid_peers']} min={st['min']} p5={st['p5']}")
        run.cmd(h, "p2p_bidir.json", _nvbw_cmd(run, ["-t", *SUT_BIDIR]),
                lambda t: ck.bandwidth(t, SUT_BIDIR, g_cnt), 1800, optional=True, allow_skip=True)
        run.cmd(h, "p2p_sm.json", _nvbw_cmd(run, ["-t", *SUT_SM]),
                lambda t: ck.bandwidth(t, SUT_SM, g_cnt), 1800, optional=True, allow_skip=True)
    run.parallel("单托盘 P2P (CE + SM)", run_p2p)
    if tray_p2p_means:
        run.metric("01_rack_joint", HEAD, "rack", "sut_min_tray_mean_gbs",
                   min(tray_p2p_means.values()), "GB/s",
                   note=f"trays={len(tray_p2p_means)} max={max(tray_p2p_means.values())}")

    full = group_ready(run, "MNNVBandwidth", reason=imex_error)
    if full:
        mndiag(run, "mnnvbandwidth", "comm_mndiag_mnnvbandwidth", "mnnvbandwidth.targetNumPairs=-1", 3600)
    if full and run.site["pair_debug"]:
        mndiag(run, "mnnvbandwidth", "pair_debug",
               "mnnvbandwidth.gpuPairs=all;mnnvbandwidth.time_to_run=43200", 43200)

    from gb300.acceptance import parse_size_bytes
    max_size_str = run.site["nccl_max_size"]
    max_bytes = parse_size_bytes(max_size_str)
    scales = [g_cnt, *run.site["nccl_extra"], run.total_gpus]
    core_ops_ok = set()
    nccl_ver_seen = []
    for n in scales:
        if n > g_cnt:
            hosts = run.hosts[:n//g_cnt]
            reason = imex_error
            if reason and imex and n < run.total_gpus and ck.imex(imex, hosts)[0] == "PASS":
                reason = ""
            if not group_ready(run, f"NCCL {n} 卡", hosts, reason):
                continue
        for op in ("allreduce", "allgather", "reduce_scatter", "alltoall"):
            # nccl_tests.sh must NOT pass --gpu-affinity; pass -x NCCL_NVLS_ENABLE=1 for NVSwitch SHARP
            args = mpi(run, "microbenchmarks/nccl_tests.sh", ["--op", op,
                       "--test-params", f"-b 8 -e {max_size_str} -f 2 -g 1 -c 1"],
                       n, with_gpu_affinity=False)
            args[1:1] = nccl_env(run, n)
            wrapped_args = _hpc_wrap(run, args, n)
            def launch(h, op=op, n=n, args=wrapped_args):
                raw = run.cmd(h, f"comm_nccl_{n}_{op}.log", args,
                              lambda t: score_collective(t, n, op, max_bytes, run, h), 3600,
                              cwd=run.hpc if (h == HEAD and os.path.isdir(run.hpc)) else None,
                              allow_skip=True, check_stderr=True)
                if raw:
                    vm = re.search(r"NCCL version\s+([\d.]+[^\s,]*)", raw)
                    if vm and not nccl_ver_seen:
                        nccl_ver_seen.append(vm[1])
                        run.metric("02_inventory", HEAD, "rack", "nccl_version", vm[1])
                    if n == run.total_gpus and run.records[-1]["status"] == "PASS":
                        core_ops_ok.add(op)
                    align = max(n * 16, 256)
                    try:
                        rows = ck.nccl_table(raw)
                    except ValueError:
                        return  # The scorer already recorded the malformed table.
                    for row in rows:
                        for tag, target in (("1G", 2**30), ("2G", 2**31), ("4G", 2**32),
                                            ("8G", 2**33), ("16G", 2**34)):
                            if 0 <= target - row["size_bytes"] < align:
                                run.metric("07_collective_nccl", h, f"{n}GPU_{op}",
                                           f"{tag}_oop_busbw", row["oop_busbw"], "GB/s",
                                           note=f"time_us={row['oop_time_us']} ip_busbw={row['ip_busbw']} wrong={row['oop_wrong']} ip_wrong={row['ip_wrong']}")
            if n == g_cnt:
                run.parallel("单托盘 NCCL "+op, launch)
            else:
                run.log(f"{n} 卡 NCCL {op}")
                launch(HEAD)
    if not full:
        group_ready(run, "整柜 Broadcast、Reduce、NVSHMEM、NVLoom", reason=imex_error)
        return
    for extra_op in ("broadcast", "reduce"):
        ex_args = mpi(run, "microbenchmarks/nccl_tests.sh", ["--op", extra_op,
                      "--test-params", f"-b 8 -e {max_size_str} -f 2 -g 1 -c 1"],
                      run.total_gpus, with_gpu_affinity=False)
        ex_args[1:1] = nccl_env(run, run.total_gpus)
        run.cmd(HEAD, f"comm_nccl_{run.total_gpus}_{extra_op}.log",
                _hpc_wrap(run, ex_args, run.total_gpus),
                lambda t: score_collective(t, run.total_gpus, extra_op, max_bytes, run), 3600,
                cwd=run.hpc if os.path.isdir(run.hpc) else None, optional=True, allow_skip=True, check_stderr=True)
    if core_ops_ok:
        run.metric("01_rack_joint", HEAD, "rack", "nccl_core_ops_recorded", len(core_ops_ok))
    def nvshmem(t):
        rank_proof(t, run, run.total_gpus)
        cleaned = ck.hpc_output(t)
        if re.search(r"timed? ?out|\berror\b|\bfailed\b|NCCL\s+WARN\b", cleaned, re.I):
            return "FAIL", "NVSHMEM 超时或错误"
        if re.search(r"(?im)^\s*#?\s*all[_ -]?to[_ -]?all\b|^#\s*alltoall_device\b", cleaned):
            # Device tables contain scope + latency, or latency + min/max (v2).
            lats, bws = [], []
            for line in cleaned.splitlines():
                row = line.split()
                if len(row) not in (7, 8) or not row[0].isdigit() or not row[1].isdigit():
                    continue
                if len(row) == 7 and row[3].lower() not in ("thread", "warp", "block"):
                    continue
                if int(row[0]) > 0 and int(row[1]) > 0:
                    lats.append(ck.number(row[4 if len(row) == 7 else 3], True))
                    bws.append(ck.number(row[-1]))
            if bws and max(bws) > 0:
                run.metric("04_comm_interconnect", HEAD, f"{run.total_gpus}GPU_nvshmem",
                           "nvshmem_alltoall_max_busbw", round(max(bws), 3), "GB/s",
                           note=f"min_lat={min(lats):.2f}us rows={len(lats)}")
                return "PASS", f"NVSHMEM {len(lats)} 行，最小延迟 {min(lats):.2f}μs，最大 busbw {max(bws):.2f} GB/s"
        return "INCOMPLETE", "缺少 NVSHMEM AlltoAll 实测数据"
    run.cmd(HEAD, f"comm_nvshmem_{run.total_gpus}_alltoall.log",
            _hpc_wrap(run, mpi(run, "microbenchmarks/nvshmem_device_tests.sh",
                               ["--op", "alltoall", "--test-params", "-s 1024 -e 16777216"],
                               run.total_gpus), run.total_gpus),
            nvshmem, 1800, cwd=run.hpc if os.path.isdir(run.hpc) else None, allow_skip=True, check_stderr=True)
    loom_failures = 0
    suites_seen = 0
    for suite in ("gpu-to-rack", "pairwise", "fabric-stress", "all-to-one", "multicast"):
        budget = run.site["loom_seconds"]
        before_n = len(run.records)
        mndiag(run, "nvloom", "nvloom_"+suite,
               f"nvloom.suite={suite};nvloom.time_to_run={budget}", budget)
        rows = [r for r in run.records[before_n:] if not r["optional"]]
        if rows and all(r["status"] in ("PASS", "FAIL") for r in rows):
            suites_seen += 1
        if any(r["status"] == "FAIL" for r in rows):
            loom_failures += 1
    if suites_seen == 5 or loom_failures:
        run.metric("01_rack_joint", HEAD, "rack", "nvloom_failures", loom_failures)
