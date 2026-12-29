"""Environment, host components and post-reboot checks."""
import csv
import ipaddress
import json
import os
import re
import time
import shlex
from pathlib import Path

from gb300 import checks as ck
from gb300 import rack

HEAD = "mut_headnode"


def cpu_info(text, expected_cores=144, expected_sockets=2):
    fields = dict(s.split(":", 1) for s in text.splitlines() if ":" in s)
    cores, sockets = int(fields["CPU(s)"]), int(fields["Socket(s)"])
    per_socket = int(fields["Core(s) per socket"])
    threads = int(fields["Thread(s) per core"])
    arch = fields["Architecture"].strip()
    ok = (arch == "aarch64" and sockets == expected_sockets and threads == 1
          and per_socket * sockets == cores == expected_cores)
    return ck.verdict(ok, f"{arch} {sockets} 路 × {per_socket} 核，每核 {threads} 线程，共 {cores} CPU")


def memory(text, min_gib=840):
    gib = int(re.search(r"MemTotal:\s+(\d+)", text)[1])/2**20
    return ck.verdict(gib >= min_gib, f"操作系统可见 {gib:.1f} GiB，初筛下限 {min_gib} GiB")


def environment(run, recovery):
    from gb300.modules import stored, bash, _cfg_img
    native_hpc = []
    if not _cfg_img(run, "hpc_image", "GB300_HPC_IMAGE"):
        native_hpc.append(f"{run.hpc}/hpl-mxp.sh")
        native_hpc.extend(f"{run.hpc}/microbenchmarks/{name}.sh" for name in
                          ("gemm_tests", "nccl_tests", "nvshmem_device_tests"))
    versions = {}
    nic_signatures = {}
    fabric = {}
    total_active_links = 0
    def inspect(h):
        nonlocal total_active_links
        def version(t):
            parts = re.search(r"\b(\d+)\.(\d+)(?:\.\d+)?\b", t)
            return ck.verdict((int(parts[1]), int(parts[2])) >= (4, 7), parts[0])
        def cuda(t):
            release = re.search(r"release (\d+)\.(\d+)", t)
            return ck.verdict(int(release[1]) >= 13, release[0])
        lscpu_raw = run.cmd(h, "lscpu.log", ["lscpu"],
                            lambda t: cpu_info(t, run.site["cpu_cores"], run.site["cpu_sockets"]))
        mem_raw = run.cmd(h, "meminfo.log", ["cat", "/proc/meminfo"],
                          lambda t: memory(t, run.site["mem_min_gib"]))
        if lscpu_raw:
            fields = dict(s.split(":", 1) for s in lscpu_raw.splitlines() if ":" in s)
            if fields.get("CPU(s)", "").strip().isdigit() and fields.get("Socket(s)", "").strip().isdigit():
                run.metric("09_cpu_memory", h, "tray", "cpu_cores_detected", int(fields["CPU(s)"].strip()))
                run.metric("09_cpu_memory", h, "tray", "cpu_sockets_detected", int(fields["Socket(s)"].strip()))
        if mem_raw:
            mm = re.search(r"MemTotal:\s+(\d+)", mem_raw)
            if mm:
                run.metric("09_cpu_memory", h, "tray", "mem_total_gib", round(int(mm[1]) / 2**20, 2), "GiB")
        run.cmd(h, "page_size.log", ["getconf", "PAGESIZE"],
                lambda s: ck.verdict(int(s) == run.site["page_size"], s.strip()))
        def check_services(t):
            states = dict(s.split("=", 1) for s in t.splitlines() if "=" in s)
            req = ("nvidia-dcgm", "nvidia-persistenced", "nvidia-imex")
            bad = [f"{k}={states.get(k, 'missing')}" for k in req if states.get(k) != "active"]
            if bad:
                return "FAIL", f"常驻服务未运行: {', '.join(bad)}"
            return "PASS", ", ".join(f"{k}={v}" for k, v in states.items())
        run.cmd(h, "services.log", bash('''
command -v systemctl >/dev/null 2>&1 || exit 77
[[ -d /run/systemd/system ]] || exit 77
for s in nvidia-dcgm nvidia-persistenced nvidia-imex; do
    st=$(systemctl is-active "$s" 2>/dev/null || true)
    echo "$s=${st:-inactive}"
done
'''), check_services)
        fab_raw = run.cmd(h, "fabric.xml", ["nvidia-smi", "-q", "-x"],
                          lambda s: ck.gpu_xml(s, fabric=True, gpus_per_tray=run.gpus_per_tray))
        if fab_raw:
            try:
                f_rows = ck.gpu_xml_metrics(fab_raw)
                fabric[h] = f_rows
            except Exception:
                pass
        links_raw = run.cmd(h, "links.log", ["nvidia-smi", "nvlink", "-s"],
                            lambda t: ck.links(t, run.gpus_per_tray, run.site["nvlinks_per_gpu"]))
        if links_raw:
            per_gpu_links = {}
            for (g, _), line in ck.link_lines(links_raw):
                rate = re.search(r"([\d.]+)\s*GB/s", line, re.I)
                if rate and ck.number(rate[1]) >= 49.9:
                    per_gpu_links[g] = per_gpu_links.get(g, 0) + 1
            tray_links = sum(per_gpu_links.values())
            for g in range(run.gpus_per_tray):
                run.metric("03_gpu_health", h, f"GPU{g}", "active_nvlinks", per_gpu_links.get(g))
            run.metric("02_inventory", h, "tray", "active_nvlink_endpoints", tray_links)
            with run.lock:
                total_active_links += tray_links
        nvme_env_raw = run.cmd(h, "nvme.json", ["nvme", "list", "-o", "json"],
                               optional=True, allow_skip=True)
        run.cmd(h, "nvme_sysfs.log", bash('''
shopt -s nullglob
ctrls=(/sys/class/nvme/nvme*)
if (( ${#ctrls[@]} == 0 )); then echo "NO_NVME_SYSFS"; exit 0; fi
for d in "${ctrls[@]}"; do
    [[ -e "$d" ]] || continue
    name=$(basename "$d")
    model=$(tr -d '\r\n' < "$d/model" 2>/dev/null | sed -E 's/[[:space:]]+/ /g; s/^ //; s/ $//' || echo "N/A")
    serial=$(tr -d '\r\n' < "$d/serial" 2>/dev/null | tr -d ' ' || echo "N/A")
    fw=$(tr -d '\r\n' < "$d/firmware_rev" 2>/dev/null | tr -d ' ' || echo "N/A")
    speed=$(tr -d '\r\n' < "$d/device/current_link_speed" 2>/dev/null || echo "N/A")
    width=$(tr -d '\r\n' < "$d/device/current_link_width" 2>/dev/null || echo "N/A")
    sects=0
    for ns in "/sys/block/${name}n"*/size; do
        [[ -r "$ns" ]] || continue
        s=$(cat "$ns" 2>/dev/null || echo 0)
        sects=$((sects + s))
    done
    tb=$(awk -v s="$sects" 'BEGIN{printf "%.3f", (s * 512.0) / 1e12}')
    echo "$name | $model | $serial | $fw | $speed | x$width | $tb"
done
'''), optional=True, allow_skip=True)
        pci_raw = run.cmd(h, "pci.log", ["lspci", "-nn"])
        run.cmd(h, "dmidecode.log", bash('''
if [[ $EUID -eq 0 ]]; then exec dmidecode -t bios -t system;
elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then exec sudo -n dmidecode -t bios -t system;
else exec dmidecode -t bios -t system; fi
'''), optional=True, allow_skip=True)
        bios_raw = run.cmd(h, "bios_sysfs.log", bash('''
for f in sys_vendor product_name board_name bios_version bios_date product_serial; do
    p="/sys/class/dmi/id/$f"
    if [[ -r "$p" ]]; then
        echo "$f=$(tr -d '\r\n' < "$p")"
    elif [[ -e "$p" ]] && command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
        val=$(sudo -n cat "$p" 2>/dev/null | tr -d '\r\n' || true)
        [[ -n "$val" ]] && echo "$f=$val"
    fi
done
exit 0
'''), optional=True, allow_skip=True)
        run.cmd(h, "bmc_info.log", bash('''
command -v ipmitool >/dev/null 2>&1 || exit 77
if [[ $EUID -eq 0 ]]; then exec ipmitool mc info;
elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then exec sudo -n ipmitool mc info;
else exec ipmitool mc info; fi
'''), optional=True, allow_skip=True)
        run.cmd(h, "bmc_sel.log", bash('''
command -v ipmitool >/dev/null 2>&1 || exit 77
if [[ $EUID -eq 0 ]]; then exec ipmitool sel elist last 50;
elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then exec sudo -n ipmitool sel elist last 50;
else exec ipmitool sel elist last 50; fi
'''), lambda t: ck.verdict(not re.search(r"\b(?:critical|uncorrectable|non-recoverable|thermal trip)\b", t, re.I),
                           "BMC SEL 严重事件复核"), allow_skip=True)
        nic_fw_raw = run.cmd(h, "nic_fw.log", bash('''
shopt -s nullglob
devs=(/sys/class/infiniband/*)
if (( ${#devs[@]} == 0 )); then echo "NO_IB_SYSFS"; exit 0; fi
for d in "${devs[@]}"; do
    name=$(basename "$d")
    fw=$(tr -d '\r\n' < "$d/fw_ver" 2>/dev/null || echo "N/A")
    bid=$(tr -d '\r\n' < "$d/board_id" 2>/dev/null || echo "N/A")
    pci=$(basename "$(readlink -f "$d/device" 2>/dev/null || echo "")" 2>/dev/null || echo "N/A")
    rate=$(tr -d '\r\n' < "$d/ports/1/rate" 2>/dev/null || echo "N/A")
    state=$(tr -d '\r\n' < "$d/ports/1/state" 2>/dev/null || echo "N/A")
    echo "$name | fw=$fw | board=$bid | pci=$pci | rate=$rate | state=$state"
done
'''), optional=True, allow_skip=True)
        run.cmd(h, "sw_versions.log", bash(r'''
echo "arch=$(uname -m 2>/dev/null || echo N/A)"
if command -v ofed_info >/dev/null 2>&1; then
    echo "ofed_ver=$(ofed_info -s 2>/dev/null | tr -d ':' | head -n1)"
elif command -v modinfo >/dev/null 2>&1; then
    echo "mlx5_ver=$(modinfo -F version mlx5_core 2>/dev/null | head -n1 || echo N/A)"
fi
if command -v dpkg-query >/dev/null 2>&1; then
    imv=$(dpkg-query -W -f='${Version}' nvidia-imex 2>/dev/null || true)
    if [[ -z "$imv" ]]; then
        imv=$(dpkg-query -W -f='${Status} ${Version}\n' 'nvidia-imex-[0-9]*' 2>/dev/null | awk '/install ok installed/ {print $4; exit}' || true)
    fi
    [[ -n "$imv" ]] && echo "imex_ver=$imv"
fi
if command -v mpirun >/dev/null 2>&1; then
    echo "mpi_ver=$(mpirun --version 2>/dev/null | head -n1)"
fi
if command -v docker >/dev/null 2>&1; then
    echo "container_ver=$(docker --version 2>/dev/null | head -n1)"
elif command -v enroot >/dev/null 2>&1; then
    echo "container_ver=enroot $(enroot version 2>/dev/null | head -n1)"
fi
exit 0
'''), optional=True, allow_skip=True)
        if pci_raw:
            run.metric("02_inventory", h, "tray", "mellanox_pci_funcs",
                       sum("15b3:" in row.lower() for row in pci_raw.splitlines()))
        ib_rows = [s for s in nic_fw_raw.splitlines() if " | fw=" in s]
        if ib_rows:
            run.metric("02_inventory", h, "tray", "ib_rdma_devices", len(ib_rows))
            nic_signatures[h] = (len(ib_rows), sorted({s.split("|")[1].strip() for s in ib_rows}))
        cards = list(csv.reader(stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True))
        osrelease = run.cmd(h, "os.log", ["cat", "/etc/os-release"])
        kernel = run.cmd(h, "kernel.log", ["uname", "-r"])
        dcgm_img = run.site.get("dcgm_image") or os.environ.get("GB300_DCGM_IMAGE", "")
        dcgm_cmd = (bash('if command -v dcgmi >/dev/null 2>&1; then exec dcgmi -v; '
                         'elif command -v docker >/dev/null 2>&1 && docker image inspect "$1" >/dev/null 2>&1; '
                         'then exec docker run --pull=never --rm --entrypoint bash "$1" -c "dcgmi -v"; '
                         'else exit 77; fi', dcgm_img)
                    if dcgm_img else ["dcgmi", "-v"])
        dcgm = run.cmd(h, "dcgm.log", dcgm_cmd, version, allow_skip=True)
        toolkit = run.cmd(h, "nvcc.log", bash('export PATH="/usr/local/cuda/bin:$PATH"; exec nvcc --version'), cuda)
        if cards and len(cards[0]) >= 5:
            run.metric("02_inventory", h, "tray", "driver_version", cards[0][4].strip())
        if toolkit:
            cm = re.search(r"release\s+([\d.]+)", toolkit)
            if cm:
                run.metric("02_inventory", h, "tray", "cuda_version", cm[1])
        elif fab_raw:
            cm = re.search(r"<cuda_version>\s*([\d.]+)\s*</cuda_version>", fab_raw)
            if cm:
                run.metric("02_inventory", h, "tray", "cuda_version", cm[1])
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
                 "iperf3", "/opt/gb300/bin/ib_write_bw", "/opt/gb300/bin/ib_read_lat", "rdma", "stress-ng", "numactl",
                 "stdbuf", "gcc", "ethtool",
                 run.site["cutlass_bin"], run.site["stream_bin"], *native_hpc), tools, optional=True)
        firmwares = {row[5] for row in cards if len(row) >= 6}
        if len(firmwares) != 1 or "N/A" in firmwares:
            run.add(h, "vbios", ("FAIL", str(sorted(firmwares))))
        bios_ver = ""
        m_bios = re.search(r"(?m)^bios_version=(.+)$", bios_raw)
        if m_bios:
            bios_ver = m_bios[1].strip()
        versions[h] = (osrelease, kernel, dcgm, toolkit, sorted(firmwares), bios_ver)
        run.snapshot[h] = {"boot": stored(run, h, "boot_pre.log").strip(),
                           "uuids": sorted(row[1] for row in cards if len(row) >= 2)}
        run.snapshot[h]["fabric"] = sorted([[r.get("uuid"), r.get("cluster_uuid"), r.get("clique_id")]
                                           for r in fabric.get(h, [])], key=str)
        run.add(h, "fabric_identity", ck.verdict(
            sorted(row[0] for row in run.snapshot[h]["fabric"]) == run.snapshot[h]["uuids"],
            "Fabric XML 逐卡 UUID 对应"))
        from gb300 import power
        power.check_sdr(run, h, "pre")
        rack.verify_firmware(run, h, cards, bios_ver, ib_rows)
        from gb300 import disks
        if disks.inventory(run, h, nvme_env_raw):
            run.metric("02_inventory", h, "tray", "e1s_drives_detected", 2)
            run.metric("02_inventory", h, "tray", "m2_drives_detected", 1)
        network_identity(run, h)
    run.parallel("环境及 Fabric 巡检", inspect)
    if len(versions) == run.trays:
        run.add(HEAD, "versions", ck.verdict(all(v == versions[run.hosts[0]] for v in versions.values()),
                                             "核对 OS、内核、DCGM、CUDA、BIOS 和 VBIOS 一致性"))
    assets = [v[0] for snap in run.snapshot.values() for v in snap.get("drives", {}).values()]
    if assets and len(set(assets)) != 3 * run.trays:
        run.add(HEAD, "disk_serials", ("FAIL", "跨托盘 NVMe 序列号重复或不全"))
    if len(nic_signatures) != run.trays:
        run.add(HEAD, "nic_inventory", ("INCOMPLETE", "缺少网卡固件清单"))
    if len(nic_signatures) == run.trays:
        first_sig = nic_signatures[run.hosts[0]]
        run.add(HEAD, "nic_consistency", ck.verdict(
            all(sig == first_sig for sig in nic_signatures.values()),
            f"各托盘 RDMA 网卡数量({first_sig[0]})与固件({first_sig[1]})一致性"), optional=False)
    run.metric("02_inventory", HEAD, "rack", "total_active_nvlink_endpoints", total_active_links)
    result = rack.domain([row for rows in fabric.values() for row in rows], run.total_gpus)
    run.add(HEAD, "fabric_domain", result)
    if result[0] == "PASS":
        run.metric("01_rack_joint", HEAD, "rack", "same_domain_gpus", run.total_gpus)
    raw_imex = run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"], lambda t: ck.imex(t, run.hosts))
    if raw_imex and ck.imex(raw_imex, run.hosts)[0] == "PASS":
        run.metric("01_rack_joint", HEAD, "rack", "imex_ready_trays", len(run.hosts))
    switches = run.site["switches"]
    if switches:
        if len(set(switches)) != 9 or not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", s) for s in switches):
            run.add(HEAD, "NVSwitch", ("INCOMPLETE", "需要 9 台唯一交换托盘"))
        else:
            for host in switches:
                run.cmd(HEAD, f"{host}_version.log", run.ssh(host, ["nv", "show", "system", "version"]),
                        lambda t: ck.verdict(bool(run.site["firmware"].get("nvlink")) and
                                             run.site["firmware"]["nvlink"] in t, "NVOS 版本核对"))
                run.cmd(HEAD, f"{host}_health.log", run.ssh(host, ["nv", "show", "system", "health"]),
                        ck.nvswitch_health)
                run.cmd(HEAD, f"{host}_platform.log", run.ssh(host, ["nv", "show", "platform"]))
    rack.inspect_devices(run)
    if not recovery:
        missing = [k for k in rack.MANUAL_KEYS
                   if not isinstance(run.site["manual_evidence"].get(k), str)
                   or run.site["manual_evidence"][k].strip().lower() in ("", "n/a", "todo", "待填", "none")]
        run.add(HEAD, "physical_evidence", ("INCOMPLETE" if missing else "PASS",
                                            f"现场人工凭证编号缺失 {missing}，签收前须复核原件"))
    if not recovery:
        from gb300 import modules
        required = {"hosts", "identity", "gpu_count", "driver", "inventory.csv", "fabric.xml",
                    "fabric_identity", "fabric_domain", "links.log", "imex_nodes.log", "services.log",
                    "环境及 Fabric 巡检", "bmc_sdr_pre.log", "idle.log"}
        run.parallel("确认空闲后进行多机启动验证", lambda h: run.cmd(h, "idle.log",
                     ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], ck.idle))
        if modules.group_ready(run, "MPI、DCGM、torchrun 启动验证", reason=run.blocker(items=required)):
            modules.launch_check(run)
    if recovery:
        baseline = run.baseline
        if not baseline:
            run.add(HEAD, "恢复复测", ("SKIP", "先运行 00 保存重启前基线"))
            return
        prior = run.site["baseline"]
        selected = run.session_dir / baseline["_source_dir"] / "run_data.json"
        if (prior and Path(prior).resolve() != selected.resolve()) or baseline.get("session_id") != run.session_id:
            run.add(HEAD, "恢复复测", ("SKIP", "恢复必须使用本会话最后一次 00 基线"))
            return
        if set(baseline["snapshot"]) != set(run.hosts):
            run.add(HEAD, "恢复复测", ("SKIP", "基线托盘与本次清单不匹配"))
            return
        if (baseline.get("module") != "00_env" or baseline.get("status") != "PASS"
                         or baseline.get("site", {}).get("rack_id") != run.site["rack_id"]):
            run.add(HEAD, "恢复复测", ("SKIP", "需要同柜通过的 00 原始基线"))
            return
        recovered_trays = 0
        for host, now in run.snapshot.items():
            old = baseline["snapshot"][host]
            rb_ok = old["boot"] != now["boot"]
            gpu_ok = old["uuids"] == now["uuids"] and len(now["uuids"]) == run.gpus_per_tray
            run.add(host, "reboot", ("PASS" if rb_ok else "INCOMPLETE",
                                     f"启动 ID 变化检查，基线 {baseline['run']}"))
            run.add(host, "gpu_recovery", ck.verdict(gpu_ok, "重启前后 GPU UUID 一致性"))
            keys = ("nics", "drives", "firmware", "fabric", "rack_serials", "port_map")
            changed = [k for k in keys if json.dumps(old.get(k), sort_keys=True) != json.dumps(now.get(k), sort_keys=True)]
            run.add(host, "device_recovery", ck.verdict(not changed, f"重启前后设备或固件变化 {changed}"))
            if rb_ok and gpu_ok and not changed:
                recovered_trays += 1
        if run.status() != "PASS":
            run.add(HEAD, "恢复复测", ("SKIP", "重启或硬件身份未确认 " + run.blocker()))
            return
        from gb300 import modules
        run.parallel("恢复后确认空闲", lambda h: run.cmd(h, "idle.log",
                     ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], ck.idle))
        if reason := run.blocker():
            run.add(HEAD, "恢复复测", ("SKIP", "设备未空闲 " + reason))
            return
        modules.burnin_verify(run)
        run.parallel("恢复后 NVMe 只读复验", lambda h: storage(run, h, recovery=True))
        network(run)
        if run.status() == "PASS":
            run.metric("05_power_burnin", HEAD, "rack", "recovered_compute_trays", recovered_trays)


def record_edac(run, host, before, after, burn=False):
    def parse(text):
        counts = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) != 2 or not parts[1].isdigit() or parts[0] in counts:
                return {}
            counts[parts[0]] = int(parts[1])
        return counts
    pre, post = parse(before), parse(after)
    if not pre or pre.keys() != post.keys() or any(post[k] < v for k, v in pre.items()):
        run.add(host, "EDAC_UE", ("INCOMPLETE", "EDAC 控制器缺失、不可读或计数回退"))
        return
    delta = sum(post[k] - v for k, v in pre.items())
    run.add(host, "EDAC_UE", ck.verdict(delta == 0, f"EDAC 内存 UE 增量 {delta}"))
    run.metric("05_power_burnin" if burn else "09_cpu_memory", host, "tray",
               "burnin_edac_ue_delta" if burn else "edac_ue_delta", delta)


def core_results(run, h, nodes, text, fma_values):
    if re.search(r"(?m)^core=\d+ verified=0\b", text):
        return "FAIL", "CPU 核心计算验算失败"
    single, sep, full = text.partition("=== all ===")
    if not sep:
        return "INCOMPLETE", "缺少逐核并发结果"
    pattern = r"(?m)^core=(\d+) verified=1 .*elapsed_s=([\d.]+).*fp64_fma_gops=([\d.]+)"
    owners = {c: node for node, (cores, _) in nodes.items() for c in cores}
    bad = []
    for raw, expected, seconds in ((single, {nodes[n][0][0] for n in nodes}, 5), (full, set(range(144)), 30)):
        rows = re.findall(pattern, raw)
        seen = {int(row[0]) for row in rows}
        if seen != expected or len(rows) != len(expected):
            return "INCOMPLETE", f"逐核编号缺失 {sorted(expected-seen)} 或重复"
        for idx, elapsed, rate in rows:
            core = int(idx)
            sock = owners[core]
            val = ck.number(rate, True)
            if float(elapsed) < seconds:
                return "INCOMPLETE", f"核 {core} 未跑满 {seconds} 秒"
            if seconds == 5:
                fma_values[f"{h}/CPU{sock}"] = val
                run.metric("09_cpu_memory", h, f"CPU{sock}", "single_core_fp64_fma_gops", val, "Gop/s")
                if val < run.site["minima"]["fma"]:
                    bad.append(core)
            else:
                run.metric("09_cpu_memory", h, f"CPU{sock}/core{core}", "core_fp64_fma_gops", val, "Gop/s")
    return ck.verdict(not bad, f"双路、144 核绑定和计算校验完成，单核峰值偏低 {bad}")


def host_stress(run, h, cpu, values, fma_values=None):
    from gb300.modules import bash
    duration = run.site["stress_seconds"]
    sockets = run.site["cpu_sockets"]
    cores_per_socket = max(1, run.site["cpu_cores"] // max(1, sockets))
    lscpu_raw = run.cmd(h, "lscpu.log", ["lscpu"],
                        lambda t: cpu_info(t, run.site["cpu_cores"], sockets))
    mem_raw = run.cmd(h, "meminfo.log", ["cat", "/proc/meminfo"],
                      lambda t: memory(t, run.site["mem_min_gib"]))
    if lscpu_raw:
        fields = dict(s.split(":", 1) for s in lscpu_raw.splitlines() if ":" in s)
        if fields.get("CPU(s)", "").strip().isdigit() and fields.get("Socket(s)", "").strip().isdigit():
            run.metric("09_cpu_memory", h, "tray", "cpu_cores_detected", int(fields["CPU(s)"].strip()))
            run.metric("09_cpu_memory", h, "tray", "cpu_sockets_detected", int(fields["Socket(s)"].strip()))
    if mem_raw:
        mm = re.search(r"MemTotal:\s+(\d+)", mem_raw)
        if mm:
            run.metric("09_cpu_memory", h, "tray", "mem_total_gib", round(int(mm[1]) / 2**20, 2), "GiB")
    numa_raw = run.cmd(h, "numa.log", ["numactl", "--hardware"], allow_skip=True)
    nodes = rack.numa_nodes(numa_raw)
    ok = set(nodes) == {0, 1} and {i for cpus, _ in nodes.values() for i in cpus} == set(range(144))
    for node, (cpus, size) in nodes.items():
        ok &= len(cpus) == 72 and size >= run.site["mem_min_gib"] / 2
        run.metric("09_cpu_memory", h, f"CPU{node}", "node_cores", len(cpus))
        run.metric("09_cpu_memory", h, f"CPU{node}", "node_memory_gib", size, "GiB")
    run.add(h, "numa", ck.verdict(ok, f"CPU NUMA 逐路核数/可见 GiB {[(i,len(v[0]),v[1]) for i,v in nodes.items()]}"))
    if not ok or run.status(h) in ("FAIL", "ERROR", "INCOMPLETE"):
        run.add(h, "CPU 压测" if cpu else "内存压测", ("SKIP", run.blocker(host=h)))
        return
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
        run.cmd(h, "cpu_fma.log", bash(r'''
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
gcc -O3 -march=native -ffp-contract=fast -funroll-loops "$1" -o "$tmp/fma"
echo "=== single ==="
taskset -c "$2" "$tmp/fma" 5
taskset -c "$3" "$tmp/fma" 5
echo "=== all ==="
shift 3
pids=()
for core in "$@"; do
    taskset -c "$core" "$tmp/fma" 30 &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
''', fma_src, str(nodes[0][0][0]), str(nodes[1][0][0]), *map(str, range(144))),
            lambda t: core_results(run, h, nodes, t, fma_values), 120)

    # Sheet 09: Per-socket local STREAM Triad + optional remote STREAM Triad (Memory module)
    if not cpu:
        def parse_stream(t, key_name, record_main=False, entity="tray"):
            if re.search("validation failed|failed validation", t, re.I):
                return "FAIL", "STREAM 校验失败"
            rows = re.findall(r"(?im)^\s*(Copy|Scale|Add|Triad):\s*(" + ck.NUM + r")(?=\s|$)", t)
            speeds = {k.title(): ck.number(v, True) for k, v in rows}
            if len(rows) != 4 or len(speeds) != 4 or not re.search("Solution Validates", t, re.I):
                return "INCOMPLETE", "STREAM 带宽或校验不完整"
            triad_mbs = speeds["Triad"]
            triad_gbs = round(triad_mbs / 1000.0, 2)
            run.metric("09_cpu_memory", h, entity, key_name, triad_gbs, "GB/s",
                       note=f"Copy={speeds['Copy']:.1f} Scale={speeds['Scale']:.1f} Add={speeds['Add']:.1f} MB/s")
            if record_main:
                values[h] = triad_mbs
            return ck.threshold(triad_mbs, run.site["minima"].get("triad") if record_main else (run.site["minima"]["local_triad"] if key_name == "local_triad_gbs" else None), "MB/s Triad")

        tools_img = run.site.get("tools_image") or os.environ.get("GB300_TOOLS_IMAGE", "")
        stream_cmd = (bash('''
nt=$1; sbin=$2; timg=$3
if command -v "$sbin" >/dev/null 2>&1; then
    exec env OMP_NUM_THREADS="$nt" OMP_PROC_BIND=spread "$sbin"
elif [[ -n "$timg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$timg" >/dev/null 2>&1; then
    exec docker run --pull=never --rm --ipc=host -e OMP_NUM_THREADS="$nt" -e OMP_PROC_BIND=spread "$timg" \
        bash -c 'command -v "$1" >/dev/null 2>&1 && exec "$1" || exec stream_200m || exec stream' _ "$sbin"
else
    exit 77
fi
''', str(run.site["cpu_cores"]), run.site["stream_bin"], tools_img)
                      if tools_img else ["env", f"OMP_NUM_THREADS={run.site['cpu_cores']}",
                                         "OMP_PROC_BIND=spread", run.site["stream_bin"]])
        run.cmd(h, "stream.log", stream_cmd,
                lambda t: parse_stream(t, "tray_triad_gbs", True, "tray"), 900, allow_skip=True)
        for s in range(sockets):
            run.cmd(h, f"stream_socket{s}_local.log",
                    bash('''
command -v numactl >/dev/null && command -v "$3" >/dev/null || exit 77
OMP_NUM_THREADS="$2" OMP_PROC_BIND=spread numactl --cpunodebind="$1" --membind="$1" "$3"
''', str(s), str(cores_per_socket), run.site["stream_bin"]),
                    lambda t, sock=s: parse_stream(t, "local_triad_gbs", False, f"CPU{sock}"),
                    900, optional=False, allow_skip=True)
            if sockets > 1:
                other = (s + 1) % sockets
                run.cmd(h, f"stream_socket{s}_remote.log",
                        bash('command -v numactl >/dev/null && command -v "$4" >/dev/null || exit 77; '
                             'OMP_NUM_THREADS="$3" OMP_PROC_BIND=spread numactl --cpunodebind="$1" --membind="$2" "$4"',
                             str(s), str(other), str(cores_per_socket), run.site["stream_bin"]),
                        lambda t, sock=s: parse_stream(t, "remote_triad_gbs", False, f"CPU{sock}"),
                        900, allow_skip=True)

    args = (["--cpu", "0", "--cpu-method", "matrixprod"] if cpu else
            ["--vm", "36", "--vm-bytes", "80%", "--vm-keep", "--vm-method", "gray"])
    def stress(t):
        if re.search(r"failed:\s*[1-9]|metrics untrustworthy:\s*[1-9]|\bFAIL\b|unsuccessful run", t, re.I):
            return "FAIL", "stress-ng 报错或结果不可信"
        method = "cpu" if cpu else "vm"
        row = re.search(r"\]\s+" + method + r"\s+\d+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", t)
        if (not row or "successful run completed" not in t or re.search(r"skipped:\s*[1-9]", t)
                or float(row[1]) < duration*0.98):
            return "INCOMPLETE", "stress-ng 无完成标志、缺少指标或时长不足"
        if cpu:
            val = ck.number(row[2], True)
            values[h] = val
            run.metric("09_cpu_memory", h, "tray", "stress_ng_cpu_bogo_ops_s", val, "bogo ops/s")
            return ck.threshold(val, run.site["minima"].get("cpu"), "bogo ops/s")
        run.metric("09_cpu_memory", h, "tray", "stress_ng_vm_elapsed_s", float(row[1]), "s")
        return "PASS", f"内存校验 {row[1]}s"
    tools_img = run.site.get("tools_image") or os.environ.get("GB300_TOOLS_IMAGE", "")
    stress_args = ["stress-ng", *args, "--verify", "--metrics-brief", "--stdout",
                   "--timeout", f"{duration}s"]
    if tools_img:
        stress_args = bash('''
timg=$1; shift
if command -v stress-ng >/dev/null 2>&1; then
    exec "$@"
elif command -v docker >/dev/null 2>&1 && docker image inspect "$timg" >/dev/null 2>&1; then
    exec docker run --pull=never --rm --ipc=host "$timg" "$@"
else
    exit 77
fi
''', tools_img, *stress_args)
    run.cmd(h, "stress.log", stress_args, stress, duration+180, allow_skip=True)
    edac_post = run.cmd(h, "edac_post.log", bash('''
shopt -s nullglob
files=(/sys/devices/system/edac/mc/mc*/ue_count)
if (( ${#files[@]} == 0 )); then echo "NO_EDAC"; exit 0; fi
for f in "${files[@]}"; do echo "$f $(cat "$f")"; done
'''), optional=True)
    record_edac(run, h, edac_pre, edac_post)
    post = run.cmd(h, "kernel_post.log", ["dmesg"], allow_skip=True)
    if pre and post:
        run.add(h, "RAS", ck.ras_errors(pre, post))


from gb300 import disks

FIO_READONLY, FIO_READWRITE = disks.READ, disks.WRITE
FIO = FIO_READWRITE


def fio_result(t, minima, allow_write=True, run=None, host="", label="storage"):
    rows = json.loads(t)["jobs"]
    expected = ("write", "read", "randread", "randwrite") if allow_write else ("read", "randread")
    for job in rows:
        if int(job["error"]):
            return "FAIL", f"{job['jobname']} 错误 {job['error']}"
    jobs = {job["jobname"]: job for job in rows}
    if len(rows) != len(expected) or set(jobs) != set(expected):
        return "INCOMPLETE", "fio 任务缺失、重复或与读写模式不符"
    results, states = [], []
    for name in expected:
        job = jobs[name]
        group = job["write" if "write" in name else "read"]
        stat = "iops" if "rand" in name else "bw_bytes"
        val = ck.number(group[stat], True)
        states.append(ck.threshold(val, minima.get(name), stat)[0])
        mean_us = ck.number(group['clat_ns']['mean'], True) / 1000.0
        p99_us = ck.number(group['clat_ns']['percentile']['99.000000'], True) / 1000.0
        if run is not None:
            if stat == "bw_bytes":
                run.metric("10_storage", host, label, f"fio_{name}_gbs", round(val / 1e9, 3), "GB/s",
                           note=f"clat_mean={mean_us:.1f}us p99={p99_us:.1f}us")
            else:
                run.metric("10_storage", host, label, f"fio_{name}_iops", round(val, 1), "IOPS",
                           note=f"clat_mean={mean_us:.1f}us p99={p99_us:.1f}us")
        results.append(f"{name} {val:.1f} {stat} 平均/P99完成延迟 {mean_us:.1f}/{p99_us:.1f}μs")
    return ck.worst(states), " | ".join(results)


def storage(run, h, recovery=False):
    from gb300.modules import bash
    start = len(run.records)
    raw = run.cmd(h, "nvme.json", ["nvme", "list", "-o", "json"], allow_skip=True)
    targets = disks.inventory(run, h, raw)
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
    good = set()
    for line in pcie_raw.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            model_note = parts[3] if len(parts) > 3 else ""
            run.metric("10_storage", h, parts[0], "pcie_link", f"{parts[1]} {parts[2]}", note=model_note)
            gts_m = re.search(r"([\d.]+)\s*GT/s", parts[1], re.I)
            lane_m = re.search(r"x(\d+)", parts[2], re.I)
            if gts_m:
                run.metric("10_storage", h, parts[0], "pcie_gts", float(gts_m[1]), "GT/s", note=model_note)
            if lane_m:
                run.metric("10_storage", h, parts[0], "pcie_lanes", int(lane_m[1]))

            if gts_m and lane_m and float(gts_m[1]) == 32.0 and int(lane_m[1]) == 4:
                good.add(parts[0])
    run.add(h, "pcie_gen5_x4", ck.verdict(len(good) == 3 and good == set(controllers),
                                         f"Gen5 x4 {sorted(good)}"))
    def smart(t, dev_name):
        fields = json.loads(t)
        issues = {k: int(str(fields[k]), 0) for k in ("critical_warning", "media_errors")}
        run.metric("10_storage", h, dev_name, "smart_anomaly", 1 if issues["critical_warning"] else 0,
                   note=f"pct_used={fields.get('percent_used','?')} unsafe_sd={fields.get('unsafe_shutdowns','?')} poh={fields.get('power_on_hours','?')}")
        run.metric("10_storage", h, dev_name, "media_errors", issues["media_errors"])
        return ck.verdict(not any(issues.values()), str(issues))
    for dev in controllers:
        run.cmd(h, dev+"_smart.json", ["nvme", "smart-log", "/dev/"+dev, "-o", "json"],
                lambda t, d=dev: smart(t, d), allow_skip=True)

    if not targets:
        run.add(h, "fio", ("SKIP", run.blocker(start, h) or "盘位、固件或容量未核实"))
        return
    for entry in targets:
        path, slot, device = (entry[k] for k in ("path", "slot", "device"))
        controller = re.match(r"/dev/(nvme\d+)", device)[1]
        reason = run.blocker(start, h, {controller + "_smart.json"})
        if controller not in good or controller not in controllers or reason:
            run.add(h, f"fio_{slot}.json", ("SKIP", reason or f"{controller} 未确认 PCIe Gen5 x4 或控制器身份"))
            continue
        write = not recovery and entry.get("allow_write") is True
        minima = dict(run.site["minima"])
        minima.setdefault("read", 4.8e9 if slot == "D2" else 5.2e9)
        if not run.cmd(h, f"mount_{slot}.log", ["findmnt", "-T", path]):
            run.add(h, f"fio_{slot}.json", ("SKIP", f"无法确认挂载点 {path}"))
            continue
        run.cmd(h, f"fio_{slot}.json", bash(disks.WRITE if write else disks.READ, path, device, slot),
                lambda t: fio_result(t, minima, write, run, h, device), 1800)


def network_plan(site):
    rails = site["network"]
    rdma = [r for r in rails if r["kind"] == "rdma"]
    tcp = [r for r in rails if r["kind"] == "tcp"]
    if (len(rails) != 6 or len(rdma) != 4 or len(tcp) != 2
            or {r.get("use_cuda") for r in rdma} != set(range(4))
            or len({r["device"] for r in rdma}) != 4):
        raise ValueError("需要四个不同 CX-8 设备对应 GPU0–3 和两个 BF3 端口")
    for r in rails:
        if (not re.fullmatch(r"mlx5_\d+", r["device"])
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", r["interface"])
                or type(r.get("port")) is not int or r["port"] not in (1, 2)):
            raise ValueError("device/interface/port 无效")
        if (r["kind"] == "rdma" and type(r["use_cuda"]) is not int) or (r["kind"] == "tcp" and "use_cuda" in r):
            raise ValueError("use_cuda 应为 GPU 序号")
        ips = [ipaddress.ip_address(a) for a in r["addresses"]]
        if len(ips) != 18 or len(set(ips)) != 18 or len({ip.version for ip in ips}) != 1:
            raise ValueError("每轨需 18 个唯一的同协议族 IP")
    expected = {f"{r['device']}:{r.get('port',1)}": 800 if r["kind"] == "rdma" else 200 for r in rails}
    if len({ipaddress.ip_address(a) for r in rails for a in r["addresses"]}) != 108:
        raise ValueError("不同物理端口不能共用测试 IP")
    if len(expected) != 6 or len({r["interface"] for r in rails}) != 6:
        raise ValueError("网络端口/接口重复")
    return expected


def network_identity(run, h):
    from gb300.modules import bash
    try:
        network_plan(run.site)
    except (ValueError, KeyError, TypeError) as exc:
        run.add(h, "network_plan", ("INCOMPLETE", str(exc)))
        return False
    topo = run.cmd(h, "gpu_nic_topology.log", ["nvidia-smi", "topo", "-m"])
    affinity = rack.gpu_affinity(topo)
    ports = {}
    for i, rail in enumerate(run.site["network"]):
        dev, iface = rail["device"], rail["interface"]
        port = str(rail.get("port", 1))
        ip = rail["addresses"][run.hosts.index(h)]
        raw = run.cmd(h, f"port_{i}.log", bash(r'''
dev=$1; iface=$2; port=$3; ip=$4
d=/sys/class/infiniband/$dev
net=/sys/class/net/$iface
[[ "$(readlink -f "$net/device")" == "$(readlink -f "$d/device")" ]] || exit 11
rdma link show "$dev/$port" | grep -w -- "$iface" >/dev/null
ip -o address show dev "$iface" | awk '{print $4}' | cut -d/ -f1 | grep -Fx -- "$ip" >/dev/null
pci=$(basename "$(readlink -f "$d/device")")
echo "$pci $(cat "$d/device/numa_node") $(cat "$d/fw_ver") $(cat "$d/ports/$port/rate" | cut -d" " -f1)"
lspci -s "$pci" -nn
''', dev, iface, port, ip))
        if not raw:
            continue
        pci, node, fw, rate = raw.splitlines()[0].split()
        if rail["kind"] == "rdma":
            ok = (affinity.get(rail["use_cuda"]) == int(node) and int(node) in (0, 1)
                  and re.search(r"ConnectX-8\b|15b3:1023\b", raw, re.I)
                  and float(rate) == 800 and fw == run.site["firmware"].get("cx8"))
        else:
            ok = (re.search(r"BlueField-3\b|15b3:a2dc\b", raw, re.I)
                  and float(rate) == 200 and fw == run.site["firmware"].get("bf3"))
        if ok:
            ports[f"{dev}:{port}"] = [pci, node, iface, fw, rate, rail.get("use_cuda")]
    cx_pci = {p[0] for p in ports.values() if p[-1] is not None}
    ok = len(ports) == 6 and len(cx_pci) == 4
    run.snapshot.setdefault(h, {})["port_map"] = ports
    run.metric("02_inventory", h, "tray", "cx8_devices", len(cx_pci))
    run.add(h, "port_identity", ck.verdict(ok, f"{len(ports)}/6 端口与设备、固件、地址和 NUMA 对应"))
    return ok


def _ib_port_counters(run, h, tag):
    from gb300.modules import bash
    args = [f"{r['device']}:{r.get('port',1)}:{r['interface']}" for r in run.site["network"]]
    return run.cmd(h, f"net_counters_{tag}.log", bash(r'''
for spec in "$@"; do
    IFS=: read -r dev port net <<< "$spec"
    p="/sys/class/infiniband/$dev/ports/$port"
    rate=$(cat "$p/rate" 2>/dev/null || echo N/A)
    state=$(cat "$p/state" 2>/dev/null || echo N/A)
    down=$(cat "$p/counters/link_downed" 2>/dev/null || cat "/sys/class/net/$net/carrier_down_count" || echo N/A)
    fec=$(ethtool -S "$net" 2>/dev/null | awk '$1=="rx_uncorrectable_blocks_phy:" || $1=="rx_fec_uncorrectable_blocks:" {print $2; exit}' || true)
    if [[ -z "$fec" ]]; then
        fec=$(ethtool -I --show-fec "$net" 2>/dev/null | awk '/Uncorrectable blocks:/ {print $3; exit}' || true)
    fi
    echo "$dev:$port | rate=$rate | state=$state | link_downed=$down | fec_err=$fec"
done
''', *args))


def network(run):
    try:
        expected = network_plan(run.site)
    except (KeyError, TypeError, ValueError) as exc:
        run.add(HEAD, "traffic", ("SKIP", str(exc)))
        return
    start = len(run.records)
    run.parallel("核对端口、IP、GPU 到 NIC 亲和性", lambda h: network_identity(run, h))
    def links(h):
        run.cmd(h, "net.log", ["ip", "-s", "link"], allow_skip=True)
        run.cmd(h, "nic_pci.log", ["lspci", "-nn"], allow_skip=True)
        run.cmd(h, "rdma.log", ["rdma", "link", "show"], allow_skip=True)
        run.cmd(h, "ibstat.log", ["ibstat"], optional=True, allow_skip=True)
        initial = _ib_port_counters(run, h, "pre")
        # Missing error counters still make the final verdict incomplete.
        run.add(h, "link_pre", ck.ib_counters_delta(initial, initial, expected, links_only=True)[0])
    run.parallel("网卡及链路清点", links)
    paired = []
    for left, right in zip(run.hosts[::2], run.hosts[1::2]):
        pair = (left, right)
        for h in pair:
            reason = run.blocker(start, h)
            if reason or h not in run.online or len(run.snapshot.get(h, {}).get("port_map", {})) != 6:
                run.add(HEAD, f"外部网络 {left} ↔ {right}", ("SKIP", reason or f"{h} 离线或端口身份未确认"))
                break
        else:
            paired.extend(pair)
    if run.site.get("scaleout_nccl") and len(paired) != run.trays:
        run.add(HEAD, "scaleout_nccl", ("SKIP", "72 卡外部网络要求 9 对托盘全部就绪"))
    if not paired:
        return
    for i, rail in enumerate(run.site["network"]):
        kind = rail["kind"]
        ip_objs = [ipaddress.ip_address(ip) for ip in rail["addresses"]]
        ips = [str(ip) for ip in ip_objs]
        is_v6 = any(ip.version == 6 for ip in ip_objs)
        def ping_peer(h, i=i, ips=ips, is_v6=is_v6):
            idx = run.hosts.index(h)
            peer = idx ^ 1
            if peer >= len(run.hosts) or run.hosts[peer] not in run.online:
                return
            p_args = ["ping", *(["-6"] if is_v6 else []), "-c", "3", "-W", "2", ips[peer]]
            run.cmd(h, f"net_{i}_ping.log", p_args,
                    lambda t: ck.verdict(" 0% packet loss" in t, f"对端 {ips[peer]} 连通性校验"),
                    20, optional=True, allow_skip=True)
        run.parallel(f"{kind} 网络 {i} 对端连通性预检", ping_peer, paired)
        for direction in (0, 1):
            def pair(h, i=i, rail=rail, kind=kind, ips=ips, is_v6=is_v6, direction=direction):
                idx = run.hosts.index(h)
                peer = idx ^ 1
                if peer >= len(run.hosts) or run.hosts[peer] not in run.online:
                    run.add(h, f"{kind}_{i}", ("INCOMPLETE", "配对托盘离线"))
                    return
                server = idx % 2 == direction
                port = str(18515+i)
                if kind == "tcp":
                    args = ["iperf3", *(["-6"] if is_v6 else []), "-B", ips[idx], "-J", "-p", port]
                    args += ["-s", "-1"] if server else ["-c", ips[peer], "-t", "30", "-P", "8"]
                else:
                    msg_sz = int(rail.get("msg_size", run.site["rdma_msg_size"]))
                    args = ["/opt/gb300/bin/ib_write_bw", "-d", rail["device"], "-i", str(rail.get("port", 1)),
                            "-p", port, "-D", "30", "-q", "16", "-s", str(msg_sz), "--report_gbits", "-F"]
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
                    value = ck.network_gbps(t, rail, run.site["rdma_msg_size"])
                    run.metric("08_external_network", h, f"{kind}_{i}_{'rx' if server else 'tx'}",
                               "throughput_gbps", round(value, 2), "Gb/s")
                    return ck.threshold(value, rail.get("min_gbps", 720 if kind == "rdma" else 180), "Gb/s")
                run.cmd(h, f"{kind}_{i}_{'server' if server else 'client'}.log", args, score, 90,
                        allow_skip=True)
            run.parallel(f"{kind} 网络 {i} 方向 {direction}", pair, paired)
            if kind == "rdma":
                def lat_pair(h, i=i, rail=rail, ips=ips):
                    idx = run.hosts.index(h)
                    peer = idx ^ 1
                    if peer >= len(run.hosts) or run.hosts[peer] not in run.online:
                        return
                    server = idx % 2 == direction
                    port = str(18615 + i)
                    args = ["/opt/gb300/bin/ib_read_lat", "-d", rail["device"], "-i", str(rail.get("port", 1)),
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
                        run.metric("08_external_network", h, f"rdma_{i}_read",
                                   "rdma_8b_avg_lat_us", round(st["avg_us"], 3), "us",
                                   note=f"min={st['min_us']} p99={st['p99_us']} max={st['max_us']}")
                        return ("PASS" if st["avg_us"] <= rail.get("max_lat_us", 10) else "FAIL"), f"8B avg={st['avg_us']:.2f}μs P99={st['p99_us']:.2f}μs"
                    run.cmd(h, f"rdma_{i}_lat_{'server' if server else 'client'}.log", args,
                            ck.collected if server else score_lat, 60)
                run.parallel(f"rdma 网络 {i} 8B 读延迟方向 {direction}", lat_pair, paired)
    from gb300.modules import bash
    for kind in ("rdma", "tcp"):
        group = [(i, r) for i, r in enumerate(run.site["network"]) if r["kind"] == kind]
        for direction in (0, 1):
            def concurrent(h):
                idx = run.hosts.index(h)
                peer = idx ^ 1
                server = idx % 2 == direction
                if not server:
                    time.sleep(3)
                script = 'pids=()\noutdir=$(mktemp -d)\ntrap \'rm -rf -- "$outdir"\' EXIT\n'
                for k, (i, rail) in enumerate(group):
                    port = str(18715 + i + 10 * direction)
                    if kind == "rdma":
                        cmd = ["/opt/gb300/bin/ib_write_bw", "-d", rail["device"], "-i", str(rail.get("port", 1)),
                               "-p", port, "-D", "25", "-q", "16", "--report_gbits", "-F",
                               "-s", str(rail.get("msg_size", run.site["rdma_msg_size"])),
                               f"--use_cuda={rail['use_cuda']}"]
                        if rail.get("use_cuda_dmabuf"):
                            cmd.append("--use_cuda_dmabuf")
                        if "gid_index" in rail:
                            cmd.extend(["-x", str(rail["gid_index"])])
                        if not server:
                            cmd.append(rail["addresses"][peer])
                    else:
                        cmd = ["iperf3", *(["-6"] if ":" in rail["addresses"][idx] else []), "-B", rail["addresses"][idx], "-J", "-p", port]
                        cmd += ["-s", "-1"] if server else ["-c", rail["addresses"][peer], "-P", "8", "-t", "25"]
                    script += f'{shlex.join(cmd)} > "$outdir/r{k}" &\npids+=("$!")\n'
                script += ('rc=0\nfor p in "$'+'{pids[@]}"; do wait "$p" || rc=$?; done\n'
                           'for f in "$outdir"/r*; do echo ===RAIL===; cat "$f"; done\nexit "$rc"\n')

                def score_conc(t):
                    blocks = t.split("===RAIL===")[1:]
                    if len(blocks) != len(group):
                        return "INCOMPLETE", "并发轨数不足"
                    values, slow = [], []
                    for block, (i, rail) in zip(blocks, group):
                        value = ck.network_gbps(block, rail, run.site["rdma_msg_size"])
                        values.append(value)
                        if value < rail.get("min_gbps", 720 if kind == "rdma" else 180):
                            slow.append(i)
                    total = sum(values)
                    floor = (3200 if kind == "rdma" else 400) * run.site["network_aggregate_ratio"]
                    run.metric("08_external_network", h, f"all_{len(group)}_{kind}_{'rx' if server else 'tx'}",
                               f"concurrent_{kind}_total_gbps", round(total, 2), "Gb/s", note=str(values))
                    return ck.verdict(not slow and total >= floor,
                                      f"合计 {total:.2f}/{floor:.2f} Gb/s，低速轨 {slow}")

                run.cmd(h, f"{kind}_concurrent_{direction}.log", bash(script), score_conc, 120)
            run.parallel(f"{kind} 多轨并发方向 {direction}", concurrent, paired)

    # Optional 72-GPU Scale-Out NCCL over external CX-8 RDMA fabric (disabling NVLink P2P/SHM/NVLS)
    if run.site.get("scaleout_nccl") and len(paired) == run.trays:
        from gb300.modules import mpi, _hpc_wrap, score_collective
        so_args = mpi(run, "microbenchmarks/nccl_tests.sh",
                      ["--op", "allreduce", "--test-params", "-b 8M -e 2G -f 2 -g 1 -c 1"],
                      run.total_gpus, with_gpu_affinity=False)
        so_args[1:1] = [
            "-x", "NCCL_DEBUG=INFO", "-x", "NCCL_DEBUG_SUBSYS=INIT,NET",
            "-x", "NCCL_P2P_DISABLE=1", "-x", "NCCL_SHM_DISABLE=1",
            "-x", "NCCL_NVLS_ENABLE=0", "-x", "NCCL_MNNVL_ENABLE=0", "-x", "NCCL_NET=IB",
            "-x", "NCCL_IB_HCA==" + ",".join(r["device"] for r in run.site["network"] if r["kind"] == "rdma"),
        ]
        def score_so(t):
            status = score_collective(t, run.total_gpus, "allreduce", 2**31, run, scaleout=True)
            if status[0] != "PASS":
                return status
            rows = ck.nccl_table(t)
            if not rows or any(r["oop_wrong"] != 0 for r in rows):
                return "FAIL", "跨机 CX-8 RDMA NCCL 校验失败"
            peak = max(r["oop_busbw"] for r in rows)
            run.metric("08_external_network", HEAD, "rack_cx8_nccl",
                       "scaleout_rdma_nccl_allreduce_gbs", round(peak, 2), "GB/s")
            return "PASS", f"跨机 CX-8 RDMA AllReduce #wrong=0，峰值 {peak:.1f} GB/s"
        run.cmd(HEAD, f"net_scaleout_nccl_{run.total_gpus}_allreduce.log", _hpc_wrap(run, so_args, run.total_gpus),
                score_so, 1800, cwd=run.hpc if os.path.isdir(run.hpc) else None,
                allow_skip=True, check_stderr=True)

    def check_ib_delta(h):
        from gb300.modules import stored
        post_raw = _ib_port_counters(run, h, "post")
        pre_raw = stored(run, h, "net_counters_pre.log")
        verdict_res, port_rows = ck.ib_counters_delta(pre_raw, post_raw, expected)
        run.add(h, "net_counters_delta", verdict_res, optional=False)
        for pr in port_rows:
            if pr["rate_gbps"] is not None:
                run.metric("08_external_network", h, pr["port"], "negotiated_rate_gbps",
                           pr["rate_gbps"], "Gb/s", note=pr["state"])
            for key in ("link_downed_delta", "fec_err_delta"):
                if key in pr:
                    run.metric("08_external_network", h, pr["port"], key, pr[key])
    run.parallel("采集测后网卡误码与掉链计数", check_ib_delta, paired)


def execute(run, module):
    from gb300.modules import spread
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
