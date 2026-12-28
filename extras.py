"""Environment, host components and post-reboot checks."""
import csv
import ipaddress
import json
import re
import time
from pathlib import Path

import checks as ck

HEAD = "mut_headnode"


def cpu_info(text, expected_cores=144, expected_sockets=2):
    fields = dict(s.split(":", 1) for s in text.splitlines() if ":" in s)
    cores, sockets = int(fields["CPU(s)"]), int(fields["Socket(s)"])
    return ck.verdict(cores == expected_cores and sockets == expected_sockets,
                      f"{sockets} 插槽 {cores} 逻辑 CPU（预期 {expected_sockets}/{expected_cores}）")


def memory(text, min_gib=840):
    gib = int(re.search(r"MemTotal:\s+(\d+)", text)[1])/2**20
    return ck.verdict(gib >= min_gib, f"操作系统可见 {gib:.1f} GiB，初筛下限 {min_gib} GiB")


def environment(run, recovery):
    from modules import stored, bash
    versions = {}
    def inspect(h):
        def version(t):
            parts = re.search(r"\b(\d+)\.(\d+)(?:\.\d+)?\b", t)
            return ck.verdict((int(parts[1]), int(parts[2])) >= (4, 7), parts[0])
        def cuda(t):
            release = re.search(r"release (\d+)\.(\d+)", t)
            return ck.verdict(int(release[1]) >= 13, release[0])
        run.cmd(h, "lscpu.log", ["lscpu"],
                lambda t: cpu_info(t, run.site["cpu_cores"], run.site["cpu_sockets"]))
        run.cmd(h, "meminfo.log", ["cat", "/proc/meminfo"],
                lambda t: memory(t, run.site["mem_min_gib"]))
        run.cmd(h, "page_size.log", ["getconf", "PAGESIZE"],
                lambda s: ck.verdict(int(s) == run.site["page_size"], s.strip()))
        run.cmd(h, "services.log", ["systemctl", "is-active", "nvidia-dcgm",
                                    "nvidia-persistenced", "nvidia-imex"],
                allow_skip=run.trays == 1)
        run.cmd(h, "fabric.xml", ["nvidia-smi", "-q", "-x"],
                lambda s: ck.gpu_xml(s, fabric=True, gpus_per_tray=run.gpus_per_tray))
        run.cmd(h, "links.log", ["nvidia-smi", "nvlink", "-s"],
                lambda t: ck.links(t, run.gpus_per_tray, run.site["nvlinks_per_gpu"]))
        run.cmd(h, "nvme.json", ["nvme", "list", "-o", "json"], allow_skip=True)
        run.cmd(h, "pci.log", ["lspci", "-nn"])
        run.cmd(h, "dmidecode.log", ["dmidecode", "-t", "bios", "-t", "system"],
                optional=True, allow_skip=True)
        cards = list(csv.reader(stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True))
        osrelease = run.cmd(h, "os.log", ["cat", "/etc/os-release"])
        kernel = run.cmd(h, "kernel.log", ["uname", "-r"])
        dcgm = run.cmd(h, "dcgm.log", ["dcgmi", "-v"], version, allow_skip=True)
        toolkit = run.cmd(h, "nvcc.log", ["nvcc", "--version"], cuda, allow_skip=True)
        if not recovery:
            def tools(t):
                missing = [s for s in t.splitlines() if s.startswith("MISSING ")]
                return ("SKIP", ", ".join(missing)) if missing else ck.collected(t)
            run.cmd(h, "dependencies.log", bash('''
for tool in "$@"; do
    if command -v "$tool"; then continue; fi
    echo "MISSING $tool"
done
''', "mpirun", "dcgmi", "nvidia-smi", "nvbandwidth", "ipmitool", "nvme", "fio",
                 "iperf3", "ib_write_bw", "ib_write_lat", "rdma", "stress-ng", "numactl",
                 "stdbuf", "gcc", "ethtool",
                 run.site["cutlass_bin"], run.site["stream_bin"], f"{run.hpc}/hpl-mxp.sh",
                 *(f"{run.hpc}/microbenchmarks/{name}.sh" for name in (
                     "gemm_tests", "nccl_tests", "nvshmem_device_tests"))), tools, optional=True)
        firmwares = {row[5] for row in cards if len(row) >= 6}
        if len(firmwares) != 1 or "N/A" in firmwares:
            run.add(h, "vbios", ("FAIL", str(sorted(firmwares))))
        versions[h] = (osrelease, kernel, dcgm, toolkit, sorted(firmwares))
        run.snapshot[h] = {"boot": stored(run, h, "boot_pre.log").strip(),
                           "uuids": sorted(row[1] for row in cards if len(row) >= 2)}
    run.parallel("环境及 Fabric 巡检", inspect)
    if len(versions) == run.trays:
        run.add(HEAD, "versions", ck.verdict(all(v == versions[run.hosts[0]] for v in versions.values()),
                                             "核对 OS、内核、DCGM、CUDA 和 VBIOS 一致性"))
    if run.trays > 1:
        run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"], lambda t: ck.imex(t, run.hosts))
    else:
        run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"],
                lambda t: ck.imex(t, run.hosts), optional=True, allow_skip=True)
    switches = run.site["switches"]
    if not switches:
        run.add(HEAD, "NVSwitch", ("SKIP", "未配置 9 台交换托盘，需另行检查"), optional=True)
    elif len(set(switches)) != 9 or not all(re.fullmatch(r"[a-zA-Z0-9_.-]+", s) for s in switches):
        run.add(HEAD, "NVSwitch", ("INCOMPLETE", "需要 9 台唯一交换托盘"))
    else:
        for host in switches:
            for key in ("version", "health"):
                run.cmd(HEAD, f"{host}_{key}.log", run.ssh(host, ["nv", "show", "system", key]))
    if recovery:
        prior = run.site["baseline"]
        if not prior:
            choices = sorted(run.report.glob("gb300_00_env_*.json"))
            if not choices:
                run.add(HEAD, "baseline", ("INCOMPLETE", "先运行 00 保存重启前基线"))
                return
            prior = choices[-1]
        baseline = json.loads(Path(prior).read_text(encoding="utf-8"))
        if set(baseline["snapshot"]) != set(run.hosts):
            run.add(HEAD, "baseline", ("INCOMPLETE", "基线托盘与本次清单不匹配"))
            return
        for host, now in run.snapshot.items():
            old = baseline["snapshot"][host]
            run.add(host, "reboot", ("PASS" if old["boot"] != now["boot"] else "INCOMPLETE",
                                     f"启动 ID 变化检查，基线 {baseline['run']}"))
            run.add(host, "gpu_recovery", ck.verdict(
                old["uuids"] == now["uuids"] and len(now["uuids"]) == run.gpus_per_tray,
                "重启前后 GPU UUID 一致性"))


def _edac_ue_total(text):
    total = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].isdigit():
            total += int(parts[-1])
    return total


def host_stress(run, h, cpu, values, fma_values=None):
    from modules import bash
    duration = run.site["stress_seconds"]
    sockets = run.site["cpu_sockets"]
    cores_per_socket = max(1, run.site["cpu_cores"] // max(1, sockets))
    run.cmd(h, "lscpu.log", ["lscpu"],
            lambda t: cpu_info(t, run.site["cpu_cores"], sockets))
    run.cmd(h, "meminfo.log", ["cat", "/proc/meminfo"],
            lambda t: memory(t, run.site["mem_min_gib"]))
    numa_raw = run.cmd(h, "numa.log", ["numactl", "--hardware"], allow_skip=True)
    edac_pre = run.cmd(h, "edac_pre.log", bash('''
shopt -s nullglob
files=(/sys/devices/system/edac/mc/mc*/ue_count)
if (( ${#files[@]} == 0 )); then echo "NO_EDAC"; exit 0; fi
for f in "${files[@]}"; do echo "$f $(cat "$f")"; done
'''), optional=True)
    pre = run.cmd(h, "kernel_pre.log", ["dmesg"], allow_skip=True)

    # Sheet 09: Per-socket single-core FP64 FMA throughput (CPU module)
    if cpu:
        fma_src = str(run.script_dir / "tools" / "cpu_fma_fp64.c")
        fma_bin = run.site.get("cpu_fma_bin") or ""
        node_cpus = {}
        for m in re.finditer(r"node\s+(\d+)\s+cpus:\s*([\d\s]+)", numa_raw):
            c_list = [int(x) for x in m[2].split()]
            if c_list:
                node_cpus[int(m[1])] = c_list[0]
        for s in range(sockets):
            core_id = node_cpus.get(s, s * cores_per_socket)
            def score_fma(t, sock=s):
                m = re.search(r"fp64_fma_gops=([\d.]+)", t)
                if not m:
                    return "INCOMPLETE", "未识别 FP64 FMA Gop/s"
                val = ck.number(m[1], True)
                if fma_values is not None:
                    fma_values[f"{h}/CPU{sock}"] = val
                run.metric("09_cpu_memory", h, f"CPU{sock}", "single_core_fp64_fma_gops", val, "Gop/s")
                return ck.threshold(val, run.site["minima"].get("fma"), "Gop/s")
            run.cmd(h, f"cpu_fma_socket{s}.log", bash('''
core=$1; bin=$2; src=$3
if [[ -n "$bin" ]] && command -v "$bin" >/dev/null 2>&1; then
    exec taskset -c "$core" "$bin" 5
elif [[ -f "$src" ]] && command -v gcc >/dev/null 2>&1; then
    tmpbin="/tmp/gb300_cpu_fma_$$"
    trap 'rm -f "$tmpbin"' EXIT
    gcc -O3 -march=native -ffp-contract=fast -funroll-loops "$src" -o "$tmpbin"
    taskset -c "$core" "$tmpbin" 5
else
    exit 77
fi
''', str(core_id), fma_bin, fma_src), score_fma, 60, optional=True, allow_skip=True)

    # Sheet 09: Per-socket local STREAM Triad + optional remote STREAM Triad (Memory module)
    if not cpu:
        def parse_stream(t, key_name, record_main=False, entity="tray"):
            if re.search("validation failed|failed validation", t, re.I):
                return "FAIL", "STREAM 校验失败"
            speeds = {k: ck.number(v, True) for k, v in re.findall(
                r"(?im)^\s*(Copy|Scale|Add|Triad):\s*([\d.]+)", t)}
            if len(speeds) != 4 or not re.search("Solution Validates", t, re.I):
                return "INCOMPLETE", "STREAM 带宽或校验不完整"
            triad_mbs = speeds["Triad"]
            triad_gbs = round(triad_mbs / 1000.0, 2)
            run.metric("09_cpu_memory", h, entity, key_name, triad_gbs, "GB/s",
                       note=f"Copy={speeds['Copy']:.1f} Scale={speeds['Scale']:.1f} Add={speeds['Add']:.1f} MB/s")
            if record_main:
                values[h] = triad_mbs
            return ck.threshold(triad_mbs, run.site["minima"].get("triad") if record_main else None, "MB/s Triad")

        run.cmd(h, "stream.log", ["env", f"OMP_NUM_THREADS={run.site['cpu_cores']}",
                                  "OMP_PROC_BIND=spread", run.site["stream_bin"]],
                lambda t: parse_stream(t, "tray_triad_gbs", True, "tray"), 900, allow_skip=True)
        for s in range(sockets):
            run.cmd(h, f"stream_socket{s}_local.log",
                    bash('command -v numactl >/dev/null && command -v "$3" >/dev/null || exit 77; '
                         'OMP_NUM_THREADS="$2" OMP_PROC_BIND=spread numactl --cpunodebind="$1" --membind="$1" "$3"',
                         str(s), str(cores_per_socket), run.site["stream_bin"]),
                    lambda t, sock=s: parse_stream(t, "local_triad_gbs", False, f"CPU{sock}"),
                    900, optional=True, allow_skip=True)
            if sockets > 1:
                other = (s + 1) % sockets
                run.cmd(h, f"stream_socket{s}_remote.log",
                        bash('command -v numactl >/dev/null && command -v "$4" >/dev/null || exit 77; '
                             'OMP_NUM_THREADS="$3" OMP_PROC_BIND=spread numactl --cpunodebind="$1" --membind="$2" "$4"',
                             str(s), str(other), str(cores_per_socket), run.site["stream_bin"]),
                        lambda t, sock=s: parse_stream(t, "remote_triad_gbs", False, f"CPU{sock}"),
                        900, optional=True, allow_skip=True)

    args = (["--cpu", "0", "--cpu-method", "matrixprod"] if cpu else
            ["--vm", "2", "--vm-bytes", "65%", "--vm-keep"])
    def stress(t):
        if re.search(r"failed:\s*[1-9]|metrics untrustworthy:\s*[1-9]|\bFAIL\b|unsuccessful run", t, re.I):
            return "FAIL", "stress-ng 报错或结果不可信"
        row = re.search(r"\]\s+(?:cpu|vm)\s+\d+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", t)
        if not row or "successful run completed" not in t or float(row[1]) < duration*0.98:
            return "INCOMPLETE", "stress-ng 无完成标志、缺少指标或时长不足"
        if cpu:
            val = ck.number(row[2], True)
            values[h] = val
            run.metric("09_cpu_memory", h, "tray", "stress_ng_cpu_bogo_ops_s", val, "bogo ops/s")
            return ck.threshold(val, run.site["minima"].get("cpu"), "bogo ops/s")
        run.metric("09_cpu_memory", h, "tray", "stress_ng_vm_elapsed_s", float(row[1]), "s")
        return "PASS", f"内存校验 {row[1]}s"
    run.cmd(h, "stress.log", ["stress-ng", *args, "--verify", "--metrics-brief", "--stdout",
                              "--timeout", f"{duration}s"], stress, duration+180, allow_skip=True)
    edac_post = run.cmd(h, "edac_post.log", bash('''
shopt -s nullglob
files=(/sys/devices/system/edac/mc/mc*/ue_count)
if (( ${#files[@]} == 0 )); then echo "NO_EDAC"; exit 0; fi
for f in "${files[@]}"; do echo "$f $(cat "$f")"; done
'''), optional=True)
    if edac_pre and edac_post and "NO_EDAC" not in edac_pre and "NO_EDAC" not in edac_post:
        delta = _edac_ue_total(edac_post) - _edac_ue_total(edac_pre)
        run.add(h, "EDAC_UE", ck.verdict(delta == 0, f"EDAC 内存 UE 增量 {delta}"))
        run.metric("09_cpu_memory", h, "tray", "edac_ue_delta", delta)
    post = run.cmd(h, "kernel_post.log", ["dmesg"], allow_skip=True)
    if pre and post:
        run.add(h, "RAS", ck.ras_errors(pre, post))


# Sheet 10 exact methodology:
# - Sequential Read: 1 MiB, QD32
# - Random Read: 4 KiB, QD64
# - Optional authorized data-disk write: 1 MiB QD32 + CRC32C verify, 4 KiB QD64 randwrite
FIO_READONLY = r'''
base=$1
[[ -d "$base" && "$base" = /* ]] || exit 2
command -v fio >/dev/null 2>&1 || exit 77
[[ $(df -PB1 -- "$base" | awk 'NR==2 {print $4}') -ge 8589934592 ]] || exit 3
dir=$(mktemp -d -- "$base/gb300.XXXXXXXX")
trap 'rm -f -- "$dir/probe"; rmdir -- "$dir"' EXIT
fio --output-format=json --filename="$dir/probe" --ioengine=libaio --direct=1 \
    --size=4G --group_reporting \
    --name=read --rw=read --bs=1M --iodepth=32 \
    --name=randread --stonewall --rw=randread --bs=4k --iodepth=64 --runtime=30 --time_based
'''

FIO_READWRITE = r'''
base=$1
[[ -d "$base" && "$base" = /* ]] || exit 2
command -v fio >/dev/null 2>&1 || exit 77
[[ $(df -PB1 -- "$base" | awk 'NR==2 {print $4}') -ge 8589934592 ]] || exit 3
dir=$(mktemp -d -- "$base/gb300.XXXXXXXX")
trap 'rm -f -- "$dir/probe"; rmdir -- "$dir"' EXIT
fio --output-format=json --filename="$dir/probe" --ioengine=libaio --direct=1 \
    --size=4G --group_reporting \
    --name=write --rw=write --bs=1M --iodepth=32 --verify=crc32c --do_verify=1 \
    --name=read --stonewall --rw=read --bs=1M --iodepth=32 \
    --name=randread --stonewall --rw=randread --bs=4k --iodepth=64 --runtime=30 --time_based \
    --name=randwrite --stonewall --rw=randwrite --bs=4k --iodepth=64 --runtime=30 --time_based
'''
FIO = FIO_READWRITE


def fio_result(t, minima, allow_write=True, run=None, host="", label="storage"):
    jobs = {job["jobname"]: job for job in json.loads(t)["jobs"]}
    expected = ("write", "read", "randread", "randwrite") if allow_write else ("read", "randread")
    results, states = [], []
    for name in expected:
        job = jobs[name]
        if int(job["error"]):
            return "FAIL", f"{name} 错误 {job['error']}"
        group = job["write" if "write" in name else "read"]
        stat = "iops" if "rand" in name else "bw_bytes"
        val = ck.number(group[stat], True)
        states.append(ck.threshold(val, minima.get(name), stat)[0])
        mean_us = group['clat_ns']['mean'] / 1000.0
        p99_us = group['clat_ns']['percentile']['99.000000'] / 1000.0
        if run is not None:
            if stat == "bw_bytes":
                run.metric("10_storage", host, label, f"fio_{name}_gbs", round(val / 1e9, 3), "GB/s",
                           note=f"clat_mean={mean_us:.1f}us p99={p99_us:.1f}us")
            else:
                run.metric("10_storage", host, label, f"fio_{name}_iops", round(val, 1), "IOPS",
                           note=f"clat_mean={mean_us:.1f}us p99={p99_us:.1f}us")
        results.append(f"{name} {val:.1f} {stat} 平均/P99完成延迟 {mean_us:.1f}/{p99_us:.1f}μs")
    return ck.worst(states), " | ".join(results)


def storage(run, h):
    from modules import bash
    nvme_raw = run.cmd(h, "nvme.json", ["nvme", "list", "-o", "json"], allow_skip=True)
    if nvme_raw:
        try:
            for dev in json.loads(nvme_raw).get("Devices", []):
                p = dev.get("DevicePath", "")
                sz = dev.get("PhysicalSize") or dev.get("UsedBytes") or 0
                if p and sz:
                    run.metric("10_storage", h, p, "capacity_tb", round(sz / 1e12, 3), "TB",
                               note=str(dev.get("ModelNumber", "")).strip())
        except Exception:
            pass
    devices = run.cmd(h, "controllers.log", ["ls", "-1", "/sys/class/nvme"], allow_skip=True).split()
    controllers = [dev for dev in devices if re.fullmatch(r"nvme\d+", dev)]
    if not controllers:
        run.add(h, "SMART", ("INCOMPLETE", "未发现 NVMe 控制器"))
    # Sheet 10: PCIe negotiated GT/s and lane width per NVMe controller
    pcie_raw = run.cmd(h, "nvme_pcie.log", bash('''
for d in /sys/class/nvme/nvme*; do
    [[ -e "$d" ]] || continue
    name=$(basename "$d")
    speed=$(cat "$d/device/current_link_speed" 2>/dev/null || echo "N/A")
    width=$(cat "$d/device/current_link_width" 2>/dev/null || echo "N/A")
    model=$(tr -d '\r\n' < "$d/model" 2>/dev/null || echo "N/A")
    echo "$name | $speed | x$width | $model"
done
'''), optional=True)
    for line in pcie_raw.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            run.metric("10_storage", h, parts[0], "pcie_link", f"{parts[1]} {parts[2]}",
                       note=parts[3] if len(parts) > 3 else "")

    def smart(t, dev_name):
        fields = json.loads(t)
        issues = {k: int(str(fields[k]), 0) for k in ("critical_warning", "media_errors")}
        run.metric("10_storage", h, dev_name, "smart_anomaly", 1 if any(issues.values()) else 0,
                   note=f"pct_used={fields.get('percent_used','?')} unsafe_sd={fields.get('unsafe_shutdowns','?')} poh={fields.get('power_on_hours','?')}")
        return ck.verdict(not any(issues.values()), str(issues))
    for dev in controllers:
        run.cmd(h, dev+"_smart.json", ["nvme", "smart-log", "/dev/"+dev, "-o", "json"],
                lambda t, d=dev: smart(t, d), allow_skip=True)

    targets = list(run.site.get("fio_dirs") or [])
    if not targets and run.site["fio_dir"]:
        targets.append({"path": run.site["fio_dir"], "label": "default",
                        "allow_write": run.site.get("fio_allow_write", True)})
    if not targets:
        run.add(h, "fio", ("SKIP", "未指定测试挂载目录 fio_dir / fio_dirs"))
        return
    for idx, entry in enumerate(targets):
        path = entry["path"]
        label = entry.get("label") or f"vol{idx}"
        allow_write = bool(entry.get("allow_write", True))
        suffix = "" if len(targets) == 1 else f"_{label}"
        run.cmd(h, f"mount{suffix}.log", ["findmnt", "-T", path])
        script = FIO_READWRITE if allow_write else FIO_READONLY
        run.cmd(h, f"fio{suffix}.json", bash(script, path),
                lambda t, aw=allow_write, lb=label: fio_result(t, run.site["minima"], aw, run, h, lb),
                1800, allow_skip=True)


def _ib_port_counters(run, h, tag):
    from modules import bash
    return run.cmd(h, f"net_counters_{tag}.log", bash('''
for p in /sys/class/infiniband/*/ports/*; do
    [[ -d "$p" ]] || continue
    dev=$(basename "$(dirname "$(dirname "$p")")")
    port=$(basename "$p")
    rate=$(cat "$p/rate" 2>/dev/null || echo "N/A")
    state=$(cat "$p/state" 2>/dev/null || echo "N/A")
    down=$(cat "$p/counters/link_downed" 2>/dev/null || echo "N/A")
    fec=$(cat "$p/hw_counters/rx_pcs_symbol_err" 2>/dev/null || cat "$p/counters/symbol_error" 2>/dev/null || echo "N/A")
    echo "$dev:$port | rate=$rate | state=$state | link_downed=$down | fec_err=$fec"
done
'''), optional=True)


def network(run):
    def links(h):
        run.cmd(h, "net.log", ["ip", "-s", "link"], allow_skip=True)
        run.cmd(h, "nic_pci.log", ["lspci", "-nn"], allow_skip=True)
        run.cmd(h, "rdma.log", ["rdma", "link", "show"], allow_skip=True)
        run.cmd(h, "ibstat.log", ["ibstat"], optional=True, allow_skip=True)
        _ib_port_counters(run, h, "pre")
    run.parallel("网卡及链路清点", links)
    if not run.site["network"]:
        for h in run.online:
            run.add(h, "traffic", ("SKIP", "请配置 CX-8 / BF3 的测试地址和端口"))
        return
    for i, rail in enumerate(run.site["network"]):
        kind = rail["kind"]
        ips = [str(ipaddress.IPv4Address(ip)) for ip in rail["addresses"]]
        if len(set(ips)) != run.trays or len(ips) != run.trays or kind not in ("tcp", "rdma"):
            raise ValueError(f"每条测试网络需配置 {run.trays} 个唯一 IPv4 地址及 tcp/rdma 类型")
        if run.trays < 2:
            run.add(HEAD, f"{kind}_{i}", ("SKIP", "单托盘无对端节点，跳过双机网络流量测试"), optional=True)
            continue
        for direction in (0, 1):
            def pair(h, i=i, rail=rail, kind=kind, ips=ips, direction=direction):
                idx = run.hosts.index(h)
                peer = idx ^ 1
                if peer >= len(run.hosts) or run.hosts[peer] not in run.online:
                    run.add(h, f"{kind}_{i}", ("INCOMPLETE", "配对托盘离线"))
                    return
                server = idx % 2 == direction
                port = str(18515+i)
                if kind == "tcp":
                    args = ["iperf3", "-B", ips[idx], "-J", "-p", port]
                    args += ["-s", "-1"] if server else ["-c", ips[peer], "-t", "30", "-P", "8"]
                else:
                    args = ["ib_write_bw", "-d", rail["device"], "-i", str(rail.get("port", 1)),
                            "-p", port, "-D", "30", "-q", "16", "-s", "65536", "--report_gbits", "-F"]
                    if "use_cuda" in rail:
                        args.extend([f"--use_cuda={rail['use_cuda']}"])
                        if rail.get("use_cuda_dmabuf"):
                            args.append("--use_cuda_dmabuf")
                    if "gid_index" in rail:
                        args.extend(["-x", str(rail["gid_index"])])
                    if not server:
                        args.append(ips[peer])
                if not server:
                    time.sleep(3)
                def score(t):
                    if kind == "tcp":
                        doc = json.loads(t)
                        if "error" in doc:
                            return "ERROR", doc["error"]
                        value = doc["end"]["sum_received"]["bits_per_second"]/1e9
                    else:
                        row = re.search(r"(?m)^\s*65536\s+\d+\s+[\d.]+\s+([\d.]+)", t)
                        value = ck.number(row[1], True)
                    run.metric("08_external_network", h, f"{kind}_{i}_{'rx' if server else 'tx'}",
                               "throughput_gbps", round(value, 2), "Gb/s")
                    return ck.threshold(value, rail.get("min_gbps"), "Gb/s")
                run.cmd(h, f"{kind}_{i}_{'server' if server else 'client'}.log", args, score, 90,
                        allow_skip=True)
            run.parallel(f"{kind} 网络 {i} 方向 {direction}", pair)
        if kind == "rdma":
            def lat_pair(h, i=i, rail=rail, ips=ips):
                idx = run.hosts.index(h)
                peer = idx ^ 1
                if peer >= len(run.hosts) or run.hosts[peer] not in run.online:
                    return
                server = idx % 2 == 0
                port = str(18615 + i)
                args = ["ib_write_lat", "-d", rail["device"], "-i", str(rail.get("port", 1)),
                        "-p", port, "-s", "8", "-n", "2000", "-F"]
                if "use_cuda" in rail:
                    args.extend([f"--use_cuda={rail['use_cuda']}"])
                    if rail.get("use_cuda_dmabuf"):
                        args.append("--use_cuda_dmabuf")
                if "gid_index" in rail:
                    args.extend(["-x", str(rail["gid_index"])])
                if not server:
                    args.append(ips[peer])
                    time.sleep(2)
                def score_lat(t):
                    st = ck.parse_ib_lat(t)
                    run.metric("08_external_network", h, f"rdma_{i}_{'rx' if server else 'tx'}",
                               "rdma_8b_avg_lat_us", round(st["avg_us"], 3), "us",
                               note=f"min={st['min_us']} p99={st['p99_us']} max={st['max_us']}")
                    return "PASS", f"8B avg={st['avg_us']:.2f}μs P99={st['p99_us']:.2f}μs"
                run.cmd(h, f"rdma_{i}_lat_{'server' if server else 'client'}.log", args, score_lat,
                        60, optional=True, allow_skip=True)
            run.parallel(f"rdma 网络 {i} 8B 延迟", lat_pair)
    run.parallel("采集测后网卡误码与掉链计数", lambda h: _ib_port_counters(run, h, "post"))


def execute(run, module):
    from modules import spread
    if module in ("05", "06"):
        values = {}
        fma_values = {}
        run.parallel("主机压力与校验", lambda h: host_stress(run, h, module == "05", values, fma_values))
        if values:
            spread(run, "CPU" if module == "05" else "Triad", values, run.trays,
                   run.site["median_ratio_host"])
        if fma_values:
            spread(run, "CPU_FP64_FMA", fma_values, run.trays * run.site["cpu_sockets"],
                   run.site["median_ratio_host"])
    elif module == "07":
        run.parallel("NVMe SMART 与文件级 fio", lambda h: storage(run, h))
    elif module == "08":
        network(run)
