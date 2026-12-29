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
    if docker run --rm "$timg" bash -c "command -v nvbandwidth >/dev/null 2>&1" >/dev/null 2>&1; then
        exec docker run --rm --gpus all --ipc=host --ulimit memlock=-1 "$timg" "$@"
    fi
fi
if [[ -n "$dimg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$dimg" >/dev/null 2>&1; then
    shift
    exec docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash "$dimg" -c '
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
    multi = ranks > run.gpus_per_tray and run.trays > 1
    return bash('''
hpc_dir=$1; himg=$2; root_dir=$3; multi=$4; shift 4
if [[ -x "$hpc_dir/hpl-mxp.sh" ]]; then
    cd "$hpc_dir"
    exec "$@"
fi
command -v docker >/dev/null 2>&1 && docker image inspect "$himg" >/dev/null 2>&1 || exit 77
ib_arg=()
[[ -d /dev/infiniband ]] && ib_arg=(--device=/dev/infiniband)
if [[ "$multi" == "1" ]]; then
    rsh_script="$root_dir/docker_mpi_rsh.sh"
    cat > "$rsh_script" <<'EOS'
#!/usr/bin/env bash
ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new)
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
exec ssh "${ssh_opts[@]}" "$host" docker run -i --rm --gpus all --net=host --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 "${ib[@]}" "__HIMG__" "$@"
EOS
    sed -i "s|__HIMG__|$himg|g" "$rsh_script"
    chmod +x "$rsh_script"
    shift  # drop leading mpirun
    exec docker run --rm --gpus all --net=host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
        "${ib_arg[@]}" -v "$HOME/.ssh:/root/.ssh:ro" -v "$root_dir:$root_dir" -w /workspace "$himg" \
        mpirun --mca plm_rsh_agent "$rsh_script" "$@"
else
    # Single-node container run: drop any --hostfile arg
    clean=()
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--hostfile" ]]; then shift 2; else clean+=("$1"); shift; fi
    done
    exec docker run --rm --gpus all --net=host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
        "${ib_arg[@]}" -v "$root_dir:$root_dir" -w /workspace "$himg" "${clean[@]}"
fi
''', run.hpc, himg, str(run.root), "1" if multi else "0", *c_args)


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
        if module in ("00", "01", "02", "03", "04", "09"):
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
            for row in rows:
                if len(row) == 6:
                    run.metric("03_gpu_health", h, f"GPU{row[0]}", "gpu_uuid", row[1])
                    run.metric("03_gpu_health", h, f"GPU{row[0]}", "visible_mem_mib", row[3], "MiB")
    run.parallel("核对托盘身份与设备清单", identify, run.hosts)
    run.online = [h for h in run.hosts if h in boot]
    complete = len(set(boot.values())) == run.trays
    if not complete:
        run.add(HEAD, "hosts", ("INCOMPLETE", "有托盘离线、身份重复或系统启动 ID 无法读取"))
    else:
        run.add(HEAD, "hosts", ("PASS", f"{run.trays} 个不同托盘"))
    if devices:
        rows = [row for group in devices.values() for row in group]
        if len(rows) != run.total_gpus or len({row[1] for row in rows if len(row) == 6}) != run.total_gpus:
            run.add(HEAD, "gpu_count", ("INCOMPLETE", f"未取得 {run.total_gpus} 个唯一 GPU UUID"))
        elif len({row[4] for row in rows}) != 1:
            run.add(HEAD, "driver", ("FAIL", "托盘间驱动不一致"))
    try:
        if module in ("00", "09"):
            extras.environment(run, recovery=module == "09")
        elif module in ("01", "02", "03", "04"):
            run.parallel("检查所有 GPU 计算进程", lambda h: run.cmd(
                h, "pre_procs.log", ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                     "--format=csv,noheader,nounits"], ck.idle))
            if run.status() != "PASS":
                run.add(HEAD, "load", ("SKIP", "身份、配置或空闲检查未通过，整柜不发起负载"))
                for h in run.online:
                    run.add(h, "load", ("SKIP", "整柜未启动负载"))
                return
            run.parallel("收集测前基线", lambda h: snapshot(run, h, "pre"))
            if module == "01":
                gpu(run)
            elif module == "02":
                comm(run)
            else:
                power.stress(run, module == "03")
            run.parallel("复核测后状态", lambda h: snapshot(run, h, "post"))
            if module == "04":
                if run.site.get("burnin_post_verify"):
                    burnin_verify(run)
                run.parallel("收集 NVDebug", lambda h: debug(run, h))
        else:
            extras.execute(run, module)
    finally:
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
        if xml_raw and after:
            try:
                for row in ck.gpu_xml_metrics(xml_raw):
                    ent = f"GPU{row['index']}"
                    reg = 1 if (row["fabric_state"] == "Completed" and row["fabric_status"] == "Success") else 0
                    remap_anom = 1 if (row["remap_failure"] == "Yes"
                                       or row["remap_pending"] == "Yes"
                                       or row["unrepairable_memory"] == "Yes") else 0
                    run.metric("03_gpu_health", h, ent, "volatile_ue", row["vol_ue"])
                    run.metric("03_gpu_health", h, ent, "aggregate_ue", row["agg_ue"])
                    run.metric("03_gpu_health", h, ent, "remap_failure", row["remap_failure"])
                    run.metric("03_gpu_health", h, ent, "remap_anomaly", remap_anom)
                    run.metric("03_gpu_health", h, ent, "fabric_registered", reg)
            except Exception:
                pass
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
                if pre_edac and edac_raw and "NO_EDAC" not in pre_edac and "NO_EDAC" not in edac_raw:
                    delta = extras._edac_ue_total(edac_raw) - extras._edac_ue_total(pre_edac)
                    run.add(h, "EDAC_UE", ck.verdict(delta == 0, f"烤机期间主机内存 EDAC UE 增量 {delta}"))
                    run.metric("05_power_burnin", h, "tray", "burnin_edac_ue_delta", delta)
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
        run.add(h, "Xid", ("SKIP", "内核日志不可读，无法比对 Xid"), optional=True)
        run.add(h, "PCIe_AER", ("SKIP", "内核日志不可读，无法比对 PCIe AER"), optional=True)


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
    exec docker run --rm --gpus all --net=host --ipc=host --entrypoint bash "$dcgm_img" -c '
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
    if test == "4" and raw_diag:
        try:
            doc = json.loads(raw_diag)
            root = doc.get("DCGM Diagnostic") or doc.get("DCGM GPU Diagnostic") or doc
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
    """Optional post-burnin functional recovery check (quick GEMM check + NCCL allreduce & alltoall)."""
    g_cnt = run.gpus_per_tray
    himg = _cfg_img(run, "hpc_image", "GB300_HPC_IMAGE")
    run.parallel("烤机后 GEMM 正确性复验", lambda h: run.cmd(
        h, "post_burnin_gemm_check.log",
        _hpc_wrap(run, mpi(run, "microbenchmarks/gemm_tests.sh",
                           ["--params", "--type=fp64emu2 --mode=check --iter=16"], ranks=g_cnt), g_cnt)
        if himg else bash('[[ -x "$1/microbenchmarks/gemm_tests.sh" ]] || exit 77; cd "$1"; shift; exec "$@"',
                          run.hpc, *mpi(run, "microbenchmarks/gemm_tests.sh",
                                        ["--params", "--type=fp64emu2 --mode=check --iter=16"], ranks=g_cnt)),
        lambda t: ck.verdict(
            not re.search(r"\b(failed|incorrect|mismatch)\b", t, re.I) and bool(t.strip()),
            "烤机后 fp64emu2 正确性复验通过"),
        600, optional=True, allow_skip=True))
    wrong_total = 0
    checked_ops = 0
    for op in ("allreduce", "alltoall"):
        nccl_args = mpi(run, "microbenchmarks/nccl_tests.sh",
                        ["--op", op, "--test-params", "-b 8M -e 1G -f 2 -g 1 -c 1"],
                        run.total_gpus, with_gpu_affinity=False)
        nccl_args[1:1] = ["-x", "NCCL_NVLS_ENABLE=1"]
        def post_nccl_check(t, op_name=op):
            nonlocal wrong_total, checked_ops
            cleaned = "\n".join(s for s in t.splitlines()
                                if not re.search(r"UCX\s+ERROR\s+cuDevicePrimaryCtxGetState", s))
            if re.search(r"#wrong\s*=\s*[1-9]|out of bounds values\s*:\s*[1-9]|NCCL WARN|FAILED", cleaned, re.I):
                wrong_total += 1
                return "FAIL", f"烤机后 NCCL {op_name} 校验失败"
            rows = ck.nccl_table(cleaned)
            if not rows or any(r["oop_wrong"] != 0 or (r["ip_wrong"] not in (None, 0)) for r in rows):
                wrong_total += 1
                return "FAIL", f"烤机后 NCCL {op_name} #wrong 非零或数据缺失"
            checked_ops += 1
            peak = max(max(r["oop_busbw"], r["ip_busbw"]) for r in rows)
            run.metric("05_power_burnin", HEAD, f"{run.total_gpus}GPU_post_nccl",
                       f"post_burnin_{op_name}_peak_busbw", round(peak, 2), "GB/s")
            return "PASS", f"烤机后 {run.total_gpus} 卡 NCCL {op_name} #wrong=0，峰值 {peak:.1f} GB/s"
        run.cmd(HEAD, f"post_burnin_nccl_{run.total_gpus}_{op}.log",
                _hpc_wrap(run, nccl_args, run.total_gpus)
                if himg else bash('[[ -x "$1/microbenchmarks/nccl_tests.sh" ]] || exit 77; cd "$1"; shift; exec "$@"',
                                  run.hpc, *nccl_args),
                post_nccl_check, 600, optional=True, allow_skip=True)
    if checked_ops > 0:
        run.metric("05_power_burnin", HEAD, "rack", "burnin_collective_wrong_count", wrong_total)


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
    if run.trays < 2:
        run.add(HEAD, tag, ("SKIP", "单托盘模式跳过多节点 mndiag"), optional=True)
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
        root = doc.get("DCGM Diagnostic") or doc.get("DCGM GPU Diagnostic") or doc
        test = root["test_categories"][0]["tests"][0]
        by_name = {n["hostname"]: n["host_id"] for n in root["hosts"]}
        for h in run.hosts:
            rows = [r for r in test.get("results", []) if h in by_name and r["host_id"] == by_name[h]
                    and (r.get("entity_group_id") == 1 or r.get("entity_group","").lower() == "gpu")]
            file = tag+".entities.json"
            (run.folder(h)/file).write_text(json.dumps(rows, indent=2), encoding="utf-8")
            states = {r["entity_id"]: r["status"] for r in rows}
            if any(str(s).lower() in ("fail", "failed") for s in states.values()):
                state = "FAIL"
            elif set(states) != expected_gpus or len(rows) != g_cnt:
                state = "INCOMPLETE"
            else:
                state = ck.worst({"pass": "PASS", "skip": "SKIP", "not run": "SKIP"}.get(
                    str(s).lower(), "INCOMPLETE") for s in states.values())
            run.add(h, tag, (state, str(states)), evidence=file)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        for h in run.hosts:
            run.add(h, tag, ("INCOMPLETE", "未取得有效的逐卡结果"))
    if plugin == "mnubergemm":
        required = max(budget, run.site["power_min_seconds" if run.module == "03_power"
                                        else "burnin_min_seconds"])
        enough = budget >= required and elapsed >= required
        run.add(HEAD, "duration", ("PASS" if enough else "INCOMPLETE",
                                  f"请求 {budget}s，命令实耗 {elapsed:.2f}s，至少 {required}s"))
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
                                                             run.total_gpus, run.site["mut_gbs"]), text)
                for mname in ["multinode_"+n for n in SUT]:
                    per_g = ck.bandwidth_per_gpu(text, mname, run.total_gpus)
                    for gid, stats in per_g.items():
                        run.metric("04_comm_interconnect", HEAD, f"RANK{gid}",
                                   f"{mname}_mean_gbs", stats["mean"], "GB/s",
                                   note=f"peers={stats['valid_peers']} min={stats['min']} p5={stats['p5']}")
                mat_sum = ck.bandwidth_matrix_summary(text, "multinode_" + SUT[0], run.total_gpus)
                if mat_sum:
                    run.metric("01_rack_joint", HEAD, "rack", "mut_valid_directed_pairs", mat_sum["valid_pairs"])
                    run.metric("01_rack_joint", HEAD, "rack", "mut_failed_pairs", mat_sum["failed_pairs"])
                    run.metric("01_rack_joint", HEAD, "rack", "mut_all_pairs_mean_gbs", mat_sum["mean_gbs"], "GB/s")
            else:
                result = ("PASS", "已采集")
        except OSError as exc:
            result = ("INCOMPLETE", f"{src} {exc}")
        run.add(HEAD, dest.name, result, optional=not matrix)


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
    if g_cnt == 4:
        affinity = AFFINITY if with_gpu_affinity else AFFINITY[:4]
    else:
        affinity = (["--gpu-affinity", ":".join(str(i) for i in range(g_cnt))]
                    if with_gpu_affinity else [])
    return [*args, "-np", str(ranks), "--map-by", f"ppr:{g_cnt}:node", "--bind-to", "none",
            "--wdir", run.hpc, f"./{relative}", *params, *affinity]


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
    if [[ "${c_args[0]}" == "mpirun" ]]; then
        c_args=("mpirun" "--allow-run-as-root" "${c_args[@]:1}")
    fi
    docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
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
        if re.search(r"\b(failed|incorrect|mismatch)\b|(?:errors?|drops?)\s*[:=]\s*[1-9]", t+"\n"+raw, re.I):
            return "FAIL", "GEMM 错误或掉速"
        blocks = t.split("===== GPU ")[1:]
        if len(blocks) != g_cnt:
            return "INCOMPLETE", "缺少逐卡摘要"
        steady_drop_gpus = []
        for g, block in enumerate(blocks):
            info = block.partition("\n")[2].strip()
            if mode == "check":
                if info and not re.search(r"\b(passed|no errors?|0 errors?|errors?\s*[:=]\s*0)\b", info, re.I):
                    return "INCOMPLETE", f"GPU{g} 正确性摘要需复核"
            else:
                found = re.search(r"\bmean\b[^\d\n]*("+ck.NUM+r")", info, re.I)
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
    exec docker run --rm -v "$(dirname "$out"):$(dirname "$out"):ro" -w /workspace "$himg" bash -c '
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
    gemm_specs = [
        ("bf16", "bf16", False),
        ("fp8", "fe4m3", False),
        ("fp4", "fe2m1", False),
        ("tf32", "tf32", True),
        ("fp64", "f64", True),
    ]
    for label, dtype, is_opt in gemm_specs:
        values = {}
        def benchmark(h, label=label, dtype=dtype, is_opt=is_opt):
            uuids = {int(row[0]): row[1] for row in csv.reader(
                stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True)}
            for g in range(g_cnt):
                operation = "block_scaled_gemm" if label == "fp4" else "gemm"
                kernel = run.site["kernels"].get(label, "")
                def score(t, g=g):
                    t_strip = t.strip()
                    if t_strip.startswith("{"):
                        doc = json.loads(t_strip)
                        if not doc.get("verified"):
                            return "FAIL", "GEMM 数值校验失败"
                        val = ck.number(doc["median_tflops"], positive=True)
                        values[f"{h}/GPU{g}"] = val
                        run.metric("06_gpu_compute", h, f"GPU{g}", f"{label}_median_tflops",
                                   val, "TFLOP/s", note=f"shape={doc.get('shape')} rounds={doc.get('round_tflops')}")
                        return ck.threshold(val, run.site["minima"].get(label), "TFLOP/s")
                    if re.search(r"Disposition:\s*(Failed|Incorrect)|Status:\s*(Error|Failed)", t, re.I):
                        return "FAIL", "CUTLASS 验证失败"
                    per_round = []
                    for chunk in t.split("===== ROUND ")[1:]:
                        per_round.append(ck.cutlass(chunk))
                    value = statistics.median(per_round) if per_round else ck.cutlass(t)
                    values[f"{h}/GPU{g}"] = value
                    run.metric("06_gpu_compute", h, f"GPU{g}", f"{label}_median_tflops",
                               round(value, 2), "TFLOP/s",
                               note=f"mnk={mnk} rounds={[round(v, 2) for v in per_round]}")
                    return ck.threshold(value, run.site["minima"].get(label), "TFLOP/s")
                pimg = _cfg_img(run, "pytorch_image", "GB300_PYTORCH_IMAGE")
                run.cmd(h, f"{label}_gpu{g}.log", bash('''
uuid=$1; cbin=$2; op=$3; dt=$4; kernel=$5; rounds=$6; helper=$7; label=$8; mnk=$9; pimg=${10}
export CUDA_VISIBLE_DEVICES="$uuid"
if command -v "$cbin" >/dev/null 2>&1; then
    extra=()
    [[ -n "$kernel" ]] && extra+=("--kernels=$kernel")
    cur_mnk="$mnk"
    [[ "$label" == "fp64" && "$cur_mnk" -gt 8192 ]] && cur_mnk=8192
    for ((r=1; r<=rounds; r++)); do
        echo "===== ROUND $r ====="
        "$cbin" --operation="$op" --A="$dt" --B="$dt" \
            --m="$cur_mnk" --n="$cur_mnk" --k="$cur_mnk" --verification-enabled=true \
            --warmup-iterations=20 --profiling-iterations=50 "${extra[@]}"
    done
elif [[ -f "$helper" ]] && python3 -c "import torch" >/dev/null 2>&1; then
    exec python3 "$helper" --dtype "$label" --m "$mnk" --n "$mnk" --k "$mnk" --rounds "$rounds"
elif [[ -f "$helper" && -n "$pimg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$pimg" >/dev/null 2>&1; then
    exec docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
        -e CUDA_VISIBLE_DEVICES="$uuid" -v "$helper:/tmp/gpu_gemm_bench.py:ro" "$pimg" \
        python3 /tmp/gpu_gemm_bench.py --dtype "$label" --m "$mnk" --n "$mnk" --k "$mnk" --rounds "$rounds"
else
    exit 77
fi
''', uuids[g], run.site["cutlass_bin"], operation, dtype, kernel, str(rounds),
                        gemm_helper, label, mnk, pimg), score, 2400, optional=is_opt, allow_skip=True)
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
            triads = re.findall(r"(?im)^\s*Triad:\s*([\d.]+)", t)
            if len(triads) != g_cnt:
                return "INCOMPLETE", f"GPU STREAM 仅识别 {len(triads)}/{g_cnt} 卡"
            vals = [ck.number(v, True) / 1e6 for v in triads]
            for gid, tbs in enumerate(vals):
                run.metric("06_gpu_compute", h, f"GPU{gid}", "hbm_stream_triad_tbs",
                           round(tbs, 4), "TB/s")
            return "PASS", f"GPU STREAM Triad min={min(vals):.3f} max={max(vals):.3f} TB/s"
        run.cmd(h, "HBM_stream_gpu.log", bash('''
hpc_dir=$1; n_gpu=$2; himg=$3
if [[ -x "$hpc_dir/stream-gpu-test.sh" ]]; then
    for ((g=0; g<n_gpu; g++)); do
        echo "===== GPU $g ====="
        "$hpc_dir/stream-gpu-test.sh" --d "$g"
    done
elif [[ -n "$himg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$himg" >/dev/null 2>&1; then
    exec docker run --rm --gpus all --ipc=host --ulimit memlock=-1 -w /workspace "$himg" bash -c '
        for ((g=0; g<$1; g++)); do
            echo "===== GPU $g ====="
            ./stream-gpu-test.sh --d "$g"
        done
    ' _ "$n_gpu"
else
    exit 77
fi
''', run.hpc, str(g_cnt), himg), parse_gpu_stream, 900, optional=True, allow_skip=True)
    run.parallel("HBM 显存带宽", run_hbm)
    if hbm_values:
        spread(run, "HBM", hbm_values, run.total_gpus, run.site["median_ratio_gpu"])

    def run_c2c(h):
        raw = run.cmd(h, "C2C.json", _nvbw_cmd(run, ["-t", *C2C]),
                      lambda t: ck.bandwidth(t, C2C, g_cnt), 1800, allow_skip=True)
        raw_sm = run.cmd(h, "C2C_sm.json", _nvbw_cmd(run, ["-t", *C2C_SM]),
                         lambda t: ck.bandwidth(t, C2C_SM, g_cnt), 1800, optional=True, allow_skip=True)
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

    if run.site.get("hpl_single_tray") and run.trays > 1:
        tray_hpl = {}
        def run_tray_hpl(h):
            def score_tray_hpl(t):
                plain = ck.strip_ansi(t)
                cleaned = "\n".join(s for s in plain.splitlines()
                                    if not re.search(r"UCX\s+ERROR\s+cuDevicePrimaryCtxGetState", s))
                if re.search(r"\bFAILED\b|residual.*fail", cleaned, re.I):
                    return "FAIL", "单托盘 HPL-MxP 残差校验失败"
                if not re.search(r"\bPASSED\b", cleaned):
                    return "INCOMPLETE", "未找到 PASSED"
                mxp = re.search(r"(?m)^\s*GFLOPS\s*=\s*(" + ck.NUM + r"),\s*per GPU\s*=\s*(" + ck.NUM + r")", cleaned)
                if mxp:
                    tf = ck.number(mxp[1], True) / 1e3
                    tray_hpl[h] = tf
                    run.metric("06_gpu_compute", h, "tray", "hpl_mxp_tray_tflops", round(tf, 2), "TFLOP/s")
                    return "PASS", f"单托盘 HPL-MxP {tf:.1f} TFLOP/s"
                return "PASS", "单托盘 HPL-MxP 残差通过"
            hpl_tray_args = mpi(run, "hpl-mxp.sh", [
                "--nprow", str(run.site["hpl_single_nprow"]),
                "--npcol", str(run.site["hpl_single_npcol"]),
                "--nporder", "row", "--n", str(run.site["hpl_single_n"]),
                "--nb", str(run.site["hpl_nb"]), "--sloppy-type", run.site["hpl_type"]], g_cnt)
            run.cmd(h, f"gpu_{g_cnt}_hpl_mxp_tray.log",
                    _hpc_wrap(run, hpl_tray_args, g_cnt) if himg else
                    bash('[[ -x "$1/hpl-mxp.sh" ]] || exit 77; cd "$1"; shift; exec "$@"',
                         run.hpc, *hpl_tray_args),
                    score_tray_hpl, 3600, optional=True, allow_skip=True)
        run.parallel("单托盘 HPL-MxP 一致性核查", run_tray_hpl)
        if len(tray_hpl) == run.trays:
            spread(run, "HPL_MxP_Tray", tray_hpl, run.trays, run.site["median_ratio_gpu"])

    run.log("整柜 HPL-MxP")
    def hpl(t, tag_suffix=""):
        plain = ck.strip_ansi(t)
        cleaned = "\n".join(s for s in plain.splitlines()
                            if not re.search(r"UCX\s+ERROR\s+cuDevicePrimaryCtxGetState", s))
        if re.search(r"\bFAILED\b|residual.*fail", cleaned, re.I):
            return "FAIL", "残差校验失败"
        if not re.search(r"\bPASSED\b", cleaned):
            return "INCOMPLETE", "未找到 PASSED"
        if not tag_suffix:
            run.metric("01_rack_joint", HEAD, "rack", "hpl_mxp_residual_passed", 1)
        mxp = re.search(r"(?m)^\s*GFLOPS\s*=\s*(" + ck.NUM + r"),\s*per GPU\s*=\s*(" + ck.NUM + r")", cleaned)
        lu = re.search(r"(?m)^\s*LU GFLOPS\s*=\s*(" + ck.NUM + r"),\s*per GPU\s*=\s*(" + ck.NUM + r")", cleaned)
        if mxp:
            pf = ck.number(mxp[1], True) / 1e6
            pg = ck.number(mxp[2], True) / 1e3
            run.metric("01_rack_joint", HEAD, "rack", f"hpl_mxp{tag_suffix}_pflops", round(pf, 4), "PFLOP/s",
                       note=f"per_gpu={pg:.2f} TFLOP/s")
            lu_note = ""
            if lu:
                lu_pf = ck.number(lu[1], True) / 1e6
                lu_pg = ck.number(lu[2], True) / 1e3
                run.metric("01_rack_joint", HEAD, "rack", f"hpl_mxp{tag_suffix}_lu_pflops", round(lu_pf, 4),
                           "PFLOP/s", note=f"per_gpu={lu_pg:.2f} TFLOP/s")
                lu_note = f"，LU {lu_pf:.3f} PFLOP/s ({lu_pg:.1f} TFLOP/s/卡)"
            return "PASS", f"残差通过 HPL-MxP {pf:.3f} PFLOP/s ({pg:.1f} TFLOP/s/卡){lu_note}"
        lines = [s.strip() for s in cleaned.splitlines() if re.match(r"^\s*W\S*\s+\d+", s)]
        if lines and not tag_suffix:
            run.metric("01_rack_joint", HEAD, "rack", "hpl_mxp_summary", lines[-1])
        return "PASS", "残差通过 " + (lines[-1] if lines else "，算力见原日志")
    run.cmd(HEAD, f"gpu_{run.total_gpus}_hpl_mxp.log",
            _hpc_wrap(run, mpi(run, "hpl-mxp.sh", [
                "--nprow", str(run.site["hpl_nprow"]), "--npcol", str(run.site["hpl_npcol"]),
                "--nporder", "row", "--n", str(run.site["hpl_n"]),
                "--nb", str(run.site["hpl_nb"]), "--sloppy-type", run.site["hpl_type"]], run.total_gpus),
                run.total_gpus),
            lambda t: hpl(t, ""), 10800, cwd=run.hpc if os.path.isdir(run.hpc) else None, allow_skip=True)
    if run.site.get("hpl_extra_fp8") and run.site["hpl_type"] != "FP8":
        run.log("整柜 HPL-MxP (FP8 极限算力)")
        run.cmd(HEAD, f"gpu_{run.total_gpus}_hpl_mxp_fp8.log",
                _hpc_wrap(run, mpi(run, "hpl-mxp.sh", [
                    "--nprow", str(run.site["hpl_nprow"]), "--npcol", str(run.site["hpl_npcol"]),
                    "--nporder", "row", "--n", str(run.site["hpl_n"]),
                    "--nb", str(run.site["hpl_nb"]), "--sloppy-type", "FP8"], run.total_gpus),
                    run.total_gpus),
                lambda t: hpl(t, "_fp8"), 10800, cwd=run.hpc if os.path.isdir(run.hpc) else None,
                optional=True, allow_skip=True)
    run.parallel("DCGM Level 4", lambda h: diag(run, h, "4", "gpu_diag_r4.json"))


def comm(run):
    g_cnt = run.gpus_per_tray
    if run.trays > 1:
        run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"], lambda t: ck.imex(t, run.hosts))
    else:
        run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"],
                lambda t: ck.imex(t, run.hosts), optional=True, allow_skip=True)

    tray_p2p_means = {}
    def run_p2p(h):
        raw = run.cmd(h, "p2p.json", _nvbw_cmd(run, ["-t", *SUT]),
                      lambda t: ck.bandwidth(t, SUT, g_cnt, run.site["sut_gbs"]),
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

    mndiag(run, "mnnvbandwidth", "comm_mndiag_mnnvbandwidth", "mnnvbandwidth.targetNumPairs=-1", 3600)
    if run.site["pair_debug"]:
        mndiag(run, "mnnvbandwidth", "pair_debug",
               "mnnvbandwidth.gpuPairs=all;mnnvbandwidth.time_to_run=43200", 43200)

    from gb300.acceptance import parse_size_bytes
    max_size_str = run.site["nccl_max_size"]
    max_bytes = parse_size_bytes(max_size_str)
    scales = [g_cnt] if run.trays == 1 else [g_cnt, *run.site["nccl_extra"], run.total_gpus]
    core_ops_ok = set()
    nccl_ver_seen = []
    for n in scales:
        for op in ("allreduce", "allgather", "reduce_scatter", "alltoall"):
            # nccl_tests.sh must NOT pass --gpu-affinity; pass -x NCCL_NVLS_ENABLE=1 for NVSwitch SHARP
            args = mpi(run, "microbenchmarks/nccl_tests.sh", ["--op", op,
                       "--test-params", f"-b 8 -e {max_size_str} -f 2 -g 1 -c 1"],
                       n, with_gpu_affinity=False)
            args[1:1] = ["-x", "NCCL_NVLS_ENABLE=1"]
            wrapped_args = _hpc_wrap(run, args, n)
            def launch(h, op=op, n=n, args=wrapped_args):
                raw = run.cmd(h, f"comm_nccl_{n}_{op}.log", args,
                              lambda t: ck.nccl(t, n, max_bytes=max_bytes), 3600,
                              cwd=run.hpc if (h == HEAD and os.path.isdir(run.hpc)) else None,
                              allow_skip=True)
                if raw:
                    vm = re.search(r"NCCL version\s+([\d.]+[^\s,]*)", raw)
                    if vm and not nccl_ver_seen:
                        nccl_ver_seen.append(vm[1])
                        run.metric("02_inventory", HEAD, "rack", "nccl_version", vm[1])
                    if n == run.total_gpus and ck.nccl(raw, n, max_bytes=max_bytes)[0] == "PASS":
                        core_ops_ok.add(op)
                    align = max(n * 16, 256)
                    for row in ck.nccl_table(raw):
                        for tag, target in (("1G", 2**30), ("2G", 2**31), ("4G", 2**32),
                                            ("8G", 2**33), ("16G", 2**34)):
                            if 0 <= target - row["size_bytes"] < align:
                                run.metric("07_collective_nccl", h, f"{n}GPU_{op}",
                                           f"{tag}_oop_busbw", row["oop_busbw"], "GB/s",
                                           note=f"time_us={row['oop_time_us']} ip_busbw={row['ip_busbw']} wrong={row['oop_wrong']}")
            if n == g_cnt:
                run.parallel("单托盘 NCCL "+op, launch)
            else:
                run.log(f"{n} 卡 NCCL {op}")
                launch(HEAD)
    for extra_op in ("broadcast", "reduce"):
        ex_args = mpi(run, "microbenchmarks/nccl_tests.sh", ["--op", extra_op,
                      "--test-params", f"-b 8 -e {max_size_str} -f 2 -g 1 -c 1"],
                      run.total_gpus, with_gpu_affinity=False)
        ex_args[1:1] = ["-x", "NCCL_NVLS_ENABLE=1"]
        run.cmd(HEAD, f"comm_nccl_{run.total_gpus}_{extra_op}.log",
                _hpc_wrap(run, ex_args, run.total_gpus),
                lambda t: ck.nccl(t, run.total_gpus, max_bytes=max_bytes), 3600,
                cwd=run.hpc if os.path.isdir(run.hpc) else None, optional=True, allow_skip=True)
    if core_ops_ok:
        run.metric("01_rack_joint", HEAD, "rack", "nccl_core_ops_recorded", len(core_ops_ok))
    def nvshmem(t):
        cleaned = "\n".join(s for s in t.splitlines()
                            if not re.search(r"UCX\s+ERROR\s+cuDevicePrimaryCtxGetState", s))
        if re.search(r"timed? ?out|\berror\b|\bfailed\b", cleaned, re.I):
            return "FAIL", "NVSHMEM 超时或错误"
        rows = re.findall(
            r"(?m)^\s*(\d+)\s+\d+\s+\S+\s+(?:thread|warp|block)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
            cleaned)
        if rows:
            lats = [ck.number(r[1], True) for r in rows]
            bws = [ck.number(r[3]) for r in rows]
            run.metric("04_comm_interconnect", HEAD, f"{run.total_gpus}GPU_nvshmem",
                       "nvshmem_alltoall_max_busbw", round(max(bws), 3), "GB/s",
                       note=f"min_lat={min(lats):.2f}us rows={len(rows)}")
            return "PASS", f"NVSHMEM {len(rows)} 行，最小延迟 {min(lats):.2f}μs，最大 busbw {max(bws):.2f} GB/s"
        if not re.search(r"(?m)^\s*\|?\s*\d+\s+[|\s]*\d+\.\d+", cleaned):
            return "INCOMPLETE", "未识别延迟数据"
        return "PASS", "延迟曲线见日志"
    run.cmd(HEAD, f"comm_nvshmem_{run.total_gpus}_alltoall.log",
            _hpc_wrap(run, mpi(run, "microbenchmarks/nvshmem_device_tests.sh",
                               ["--op", "alltoall", "--test-params", "-s 1024 -e 16777216"],
                               run.total_gpus), run.total_gpus),
            nvshmem, 1800, cwd=run.hpc if os.path.isdir(run.hpc) else None, allow_skip=True)
    loom_failures = 0
    for suite in ("gpu-to-rack", "pairwise", "fabric-stress", "all-to-one", "multicast"):
        budget = run.site["loom_seconds"]
        before_n = len(run.records)
        mndiag(run, "nvloom", "nvloom_"+suite,
               f"nvloom.suite={suite};nvloom.time_to_run={budget}", budget)
        if any(r["status"] in ("FAIL", "ERROR") and not r["optional"] for r in run.records[before_n:]):
            loom_failures += 1
    if run.trays > 1:
        run.metric("01_rack_joint", HEAD, "rack", "nvloom_failures", loom_failures)
