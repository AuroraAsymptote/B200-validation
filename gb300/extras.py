"""Environment, host components and post-reboot checks."""
import csv
import ipaddress
import json
import os
import re
import time
from pathlib import Path

from gb300 import checks as ck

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
    from gb300.modules import stored, bash
    versions = {}
    nic_signatures = {}
    cluster_uuids = set()
    fabric_gpus = 0
    total_active_links = 0
    def inspect(h):
        nonlocal fabric_gpus, total_active_links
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
            req = ("nvidia-dcgm", "nvidia-persistenced", "nvidia-imex") if run.trays > 1 else ("nvidia-persistenced",)
            bad = [f"{k}={states.get(k, 'missing')}" for k in req if states.get(k) != "active"]
            if bad:
                if run.trays == 1:
                    return "SKIP", f"单托盘常驻服务未全启 ({', '.join(bad)})"
                return "FAIL", f"常驻服务未运行: {', '.join(bad)}"
            return "PASS", ", ".join(f"{k}={v}" for k, v in states.items())
        run.cmd(h, "services.log", bash('''
command -v systemctl >/dev/null 2>&1 || exit 77
[[ -d /run/systemd/system ]] || exit 77
for s in nvidia-dcgm nvidia-persistenced nvidia-imex; do
    st=$(systemctl is-active "$s" 2>/dev/null || true)
    echo "$s=${st:-inactive}"
done
'''), check_services, allow_skip=run.trays == 1)
        fab_raw = run.cmd(h, "fabric.xml", ["nvidia-smi", "-q", "-x"],
                          lambda s: ck.gpu_xml(s, fabric=True, gpus_per_tray=run.gpus_per_tray))
        if fab_raw:
            try:
                f_rows = ck.gpu_xml_metrics(fab_raw)
                with run.lock:
                    for r in f_rows:
                        cu = (r.get("cluster_uuid") or "").strip()
                        has_real_cu = bool(cu and cu.upper() != "N/A" and set(cu) - {"0", "-"})
                        if r["fabric_state"] == "Completed" and r["fabric_status"] == "Success":
                            if run.trays == 1 or has_real_cu or not cu:
                                fabric_gpus += 1
                        if has_real_cu:
                            cluster_uuids.add(cu)
                        elif cu and not (set(cu) - {"0", "-"}):
                            cluster_uuids.add("ZERO_UUID")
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
                run.metric("03_gpu_health", h, f"GPU{g}", "active_nvlinks", per_gpu_links.get(g, 0))
            run.metric("02_inventory", h, "tray", "active_nvlink_endpoints", tray_links)
            with run.lock:
                total_active_links += tray_links
        nvme_env_raw = run.cmd(h, "nvme.json", ["nvme", "list", "-o", "json"],
                               optional=True, allow_skip=True)
        nvme_sys_raw = run.cmd(h, "nvme_sysfs.log", bash('''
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
        e1s_n = m2_n = 0
        if nvme_env_raw:
            try:
                devs = json.loads(nvme_env_raw).get("Devices", [])
                e1s_n = sum(1 for d in devs if (d.get("PhysicalSize") or d.get("UsedBytes") or 0) / 1e12 >= 2.8)
                m2_n = sum(1 for d in devs if 0 < (d.get("PhysicalSize") or d.get("UsedBytes") or 0) / 1e12 < 2.8)
            except Exception:
                pass
        elif nvme_sys_raw and "NO_NVME_SYSFS" not in nvme_sys_raw:
            for sline in nvme_sys_raw.splitlines():
                sp = [x.strip() for x in sline.split("|")]
                if len(sp) >= 7:
                    try:
                        cap_v = float(sp[6])
                        if cap_v >= 2.8:
                            e1s_n += 1
                        elif cap_v > 0:
                            m2_n += 1
                    except ValueError:
                        pass
        if e1s_n or m2_n:
            run.metric("02_inventory", h, "tray", "e1s_drives_detected", e1s_n)
            run.metric("02_inventory", h, "tray", "m2_drives_detected", m2_n)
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
'''), optional=True, allow_skip=True)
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
        run.cmd(h, "sw_versions.log", bash('''
echo "arch=$(uname -m 2>/dev/null || echo N/A)"
if command -v ofed_info >/dev/null 2>&1; then
    echo "ofed_ver=$(ofed_info -s 2>/dev/null | tr -d ':' | head -n1)"
elif command -v modinfo >/dev/null 2>&1; then
    echo "mlx5_ver=$(modinfo -F version mlx5_core 2>/dev/null | head -n1 || echo N/A)"
fi
if command -v dpkg-query >/dev/null 2>&1; then
    imv=$(dpkg-query -W -f='${Version}' nvidia-imex 2>/dev/null || true)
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
            mlx_funcs = len(re.findall(r"15b3:", pci_raw, re.I))
            cx8_pf = len(re.findall(r"(?:ConnectX-8|15b3:1023)\b", pci_raw, re.I))
            bf3_pf = len(re.findall(r"(?:BlueField-3|15b3:a2dc)\b", pci_raw, re.I))
            run.metric("02_inventory", h, "tray", "mellanox_pci_funcs", mlx_funcs)
            if cx8_pf:
                run.metric("02_inventory", h, "tray", "cx8_pci_funcs", cx8_pf)
            if bf3_pf:
                run.metric("02_inventory", h, "tray", "bf3_pci_funcs", bf3_pf)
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
                         'then exec docker run --rm --entrypoint bash "$1" -c "dcgmi -v"; '
                         'else exit 77; fi', dcgm_img)
                    if dcgm_img else ["dcgmi", "-v"])
        dcgm = run.cmd(h, "dcgm.log", dcgm_cmd, version, allow_skip=True)
        toolkit = run.cmd(h, "nvcc.log", ["nvcc", "--version"], cuda, optional=True, allow_skip=True)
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
                 "iperf3", "ib_write_bw", "ib_write_lat", "rdma", "stress-ng", "numactl",
                 "stdbuf", "gcc", "ethtool",
                 run.site["cutlass_bin"], run.site["stream_bin"], f"{run.hpc}/hpl-mxp.sh",
                 *(f"{run.hpc}/microbenchmarks/{name}.sh" for name in (
                     "gemm_tests", "nccl_tests", "nvshmem_device_tests"))), tools, optional=True)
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
    run.parallel("环境及 Fabric 巡检", inspect)
    if len(versions) == run.trays:
        run.add(HEAD, "versions", ck.verdict(all(v == versions[run.hosts[0]] for v in versions.values()),
                                             "核对 OS、内核、DCGM、CUDA、BIOS 和 VBIOS 一致性"))
    if len(nic_signatures) == run.trays and run.trays > 1:
        first_sig = nic_signatures[run.hosts[0]]
        run.add(HEAD, "nic_consistency", ck.verdict(
            all(sig == first_sig for sig in nic_signatures.values()),
            f"各托盘 RDMA 网卡数量({first_sig[0]})与固件({first_sig[1]})一致性"), optional=True)
    if fabric_gpus > 0 or cluster_uuids:
        real_uuids = cluster_uuids - {"ZERO_UUID"}
        has_zero = "ZERO_UUID" in cluster_uuids
        run.metric("02_inventory", HEAD, "rack", "total_active_nvlink_endpoints", total_active_links)
        if run.trays > 1 and (has_zero or len(real_uuids) > 1):
            run.metric("01_rack_joint", HEAD, "rack", "same_domain_gpus", 0)
            run.add(HEAD, "fabric_domain",
                    ("FAIL", f"MNNVL ClusterUUID 异常（零值域={has_zero}，不同域数={len(real_uuids)}）"))
        elif len(real_uuids) == 1 and not has_zero:
            run.metric("01_rack_joint", HEAD, "rack", "same_domain_gpus", fabric_gpus)
            run.add(HEAD, "fabric_domain", ("PASS", f"{fabric_gpus} 卡处于同一 Fabric 域 {next(iter(real_uuids))}"))
        elif run.trays == 1 and has_zero and not real_uuids:
            run.add(HEAD, "fabric_domain", ("SKIP", "单节点无跨托盘 MNNVL ClusterUUID"), optional=True)
        else:
            run.metric("01_rack_joint", HEAD, "rack", "same_domain_gpus", fabric_gpus)
    if run.trays > 1:
        raw_imex = run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"], lambda t: ck.imex(t, run.hosts))
        if raw_imex and ck.imex(raw_imex, run.hosts)[0] == "PASS":
            run.metric("01_rack_joint", HEAD, "rack", "imex_ready_trays", len(run.hosts))
    else:
        run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"],
                lambda t: ck.imex(t, run.hosts), optional=True, allow_skip=True)
    switches = run.site["switches"]
    nmx_url = run.site.get("nmx_url", "")
    if not switches and not nmx_url:
        run.add(HEAD, "NVSwitch", ("SKIP", "未配置 9 台交换托盘或 NMX 地址，需另行检查"), optional=True)
    else:
        if switches:
            if len(set(switches)) != 9 or not all(re.fullmatch(r"[a-zA-Z0-9_.-]+", s) for s in switches):
                run.add(HEAD, "NVSwitch", ("INCOMPLETE", "需要 9 台唯一交换托盘"))
            else:
                sw_ok = 0
                for host in switches:
                    run.cmd(HEAD, f"{host}_version.log", run.ssh(host, ["nv", "show", "system", "version"]))
                    h_out = run.cmd(HEAD, f"{host}_health.log",
                                    run.ssh(host, ["nv", "show", "system", "health"]),
                                    ck.nvswitch_health)
                    run.cmd(HEAD, f"{host}_platform.log", run.ssh(host, ["nv", "show", "platform"]),
                            optional=True, allow_skip=True)
                    if h_out and ck.nvswitch_health(h_out)[0] == "PASS":
                        sw_ok += 1
                run.metric("02_inventory", HEAD, "rack", "nvswitch_trays_healthy", sw_ok)
        if nmx_url:
            from gb300 import power as pwr
            try:
                doc = pwr.sample({"url": nmx_url, "fields": {"raw": ""}, "use_auth": True},
                                 run.site["ca_file"]) if False else None
                # Simple HTTPS reachability & JSON health check on NMX endpoint
                from urllib.parse import urlsplit
                import http.client, ssl, base64
                u = urlsplit(nmx_url)
                headers = {"Accept": "application/json"}
                if os.environ.get("REDFISH_USER"):
                    cred = os.environ["REDFISH_USER"] + ":" + os.environ.get("REDFISH_PASS", "")
                    headers["Authorization"] = "Basic " + base64.b64encode(cred.encode()).decode()
                conn = http.client.HTTPSConnection(
                    u.hostname, u.port, timeout=10,
                    context=ssl.create_default_context(cafile=run.site["ca_file"] or None))
                try:
                    conn.request("GET", u.path or "/", headers=headers)
                    resp = conn.getresponse()
                    body = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
                    (run.head / "nmx_health.json").write_text(body, encoding="utf-8")
                    run.add(HEAD, "nmx_health.json",
                            ck.verdict(resp.status == 200, f"NMX HTTP {resp.status}"),
                            evidence="nmx_health.json", optional=True)
                finally:
                    conn.close()
            except Exception as exc:
                run.add(HEAD, "nmx_health.json", ("ERROR", f"NMX 查询异常 {exc}"), optional=True)
    if recovery:
        prior = run.site["baseline"]
        if not prior:
            candidates = (
                list(run.session_dir.glob("*00_env*/run_data.json"))
                + list(run.report.glob("session_*/*00_env*/run_data.json"))
                + list(run.report.glob("00_env*/run_data.json"))
                + list(run.report.glob("00_env/gb300_00_env_*.json"))
                + list(run.report.glob("gb300_00_env_*.json"))
            )
            choices = sorted({p.resolve() for p in candidates if p.is_file()},
                             key=lambda p: (p.stat().st_mtime_ns, str(p)))
            if not choices:
                run.add(HEAD, "baseline", ("INCOMPLETE", "先运行 00 保存重启前基线"))
                return
            prior = choices[-1]
        baseline = json.loads(Path(prior).read_text(encoding="utf-8"))
        if set(baseline["snapshot"]) != set(run.hosts):
            run.add(HEAD, "baseline", ("INCOMPLETE", "基线托盘与本次清单不匹配"))
            return
        recovered_trays = 0
        for host, now in run.snapshot.items():
            old = baseline["snapshot"][host]
            rb_ok = old["boot"] != now["boot"]
            gpu_ok = old["uuids"] == now["uuids"] and len(now["uuids"]) == run.gpus_per_tray
            run.add(host, "reboot", ("PASS" if rb_ok else "INCOMPLETE",
                                     f"启动 ID 变化检查，基线 {baseline['run']}"))
            run.add(host, "gpu_recovery", ck.verdict(gpu_ok, "重启前后 GPU UUID 一致性"))
            if rb_ok and gpu_ok:
                recovered_trays += 1
        run.metric("05_power_burnin", HEAD, "rack", "recovered_compute_trays", recovered_trays)


def _edac_ue_total(text):
    total = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].isdigit():
            total += int(parts[-1])
    return total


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

        tools_img = run.site.get("tools_image") or os.environ.get("GB300_TOOLS_IMAGE", "")
        stream_cmd = (bash('''
nt=$1; sbin=$2; timg=$3
if command -v "$sbin" >/dev/null 2>&1; then
    exec env OMP_NUM_THREADS="$nt" OMP_PROC_BIND=spread "$sbin"
elif [[ -n "$timg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$timg" >/dev/null 2>&1; then
    exec docker run --rm --ipc=host -e OMP_NUM_THREADS="$nt" -e OMP_PROC_BIND=spread "$timg" \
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
            # On 72-core Grace Neoverse V2 sockets, 36 spread threads often achieve higher
            # peak LPDDR5X Triad than 72 threads due to reduced SCF mesh contention; sweep both.
            run.cmd(h, f"stream_socket{s}_local.log",
                    bash('''
command -v numactl >/dev/null && command -v "$3" >/dev/null || exit 77
sock=$1; full_t=$2; sbin=$3
best_out=""
best_triad=0
candidates=("$full_t")
if (( full_t >= 64 )); then
    candidates+=("$((full_t / 2))")
fi
for nt in "${candidates[@]}"; do
    out=$(OMP_NUM_THREADS="$nt" OMP_PROC_BIND=spread numactl --cpunodebind="$sock" --membind="$sock" "$sbin")
    tr=$(printf '%s\n' "$out" | awk '/^[[:space:]]*Triad:/ {print int($2); exit}')
    if [[ -z "$best_out" ]] || (( ${tr:-0} > best_triad )); then
        best_triad=${tr:-0}
        best_out="$out"
    fi
done
printf '%s\n' "$best_out"
''', str(s), str(cores_per_socket), run.site["stream_bin"]),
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
    tools_img = run.site.get("tools_image") or os.environ.get("GB300_TOOLS_IMAGE", "")
    stress_args = ["stress-ng", *args, "--verify", "--metrics-brief", "--stdout",
                   "--timeout", f"{duration}s"]
    if tools_img:
        stress_args = bash('''
timg=$1; shift
if command -v stress-ng >/dev/null 2>&1; then
    exec "$@"
elif command -v docker >/dev/null 2>&1 && docker image inspect "$timg" >/dev/null 2>&1; then
    exec docker run --rm --ipc=host "$timg" "$@"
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
    from gb300.modules import bash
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
            model_note = parts[3] if len(parts) > 3 else ""
            run.metric("10_storage", h, parts[0], "pcie_link", f"{parts[1]} {parts[2]}", note=model_note)
            gts_m = re.search(r"([\d.]+)\s*GT/s", parts[1], re.I)
            lane_m = re.search(r"x(\d+)", parts[2], re.I)
            if gts_m:
                run.metric("10_storage", h, parts[0], "pcie_gts", float(gts_m[1]), "GT/s", note=model_note)
            if lane_m:
                run.metric("10_storage", h, parts[0], "pcie_lanes", int(lane_m[1]))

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
    from gb300.modules import bash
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
        ip_objs = [ipaddress.ip_address(ip) for ip in rail["addresses"]]
        ips = [str(ip) for ip in ip_objs]
        is_v6 = any(ip.version == 6 for ip in ip_objs)
        if (len(set(ips)) != run.trays or len(ips) != run.trays
                or len({ip.version for ip in ip_objs}) != 1 or kind not in ("tcp", "rdma")):
            raise ValueError(f"每条测试网络需配置 {run.trays} 个同协议族唯一 IPv4/IPv6 地址及 tcp/rdma 类型")
        if run.trays < 2:
            run.add(HEAD, f"{kind}_{i}", ("SKIP", "单托盘无对端节点，跳过双机网络流量测试"), optional=True)
            continue
        def ping_peer(h, i=i, ips=ips, is_v6=is_v6):
            idx = run.hosts.index(h)
            peer = idx ^ 1
            if peer >= len(run.hosts) or run.hosts[peer] not in run.online:
                return
            p_args = ["ping", *(["-6"] if is_v6 else []), "-c", "3", "-W", "2", ips[peer]]
            run.cmd(h, f"net_{i}_ping.log", p_args,
                    lambda t: ck.verdict(" 0% packet loss" in t, f"对端 {ips[peer]} 连通性校验"),
                    20, optional=True, allow_skip=True)
        run.parallel(f"{kind} 网络 {i} 对端连通性预检", ping_peer)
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
                    args = ["ib_write_bw", "-d", rail["device"], "-i", str(rail.get("port", 1)),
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
                def score(t, msg_sz=int(rail.get("msg_size", run.site["rdma_msg_size"]))):
                    if kind == "tcp":
                        doc = json.loads(t)
                        if "error" in doc:
                            return "ERROR", doc["error"]
                        value = doc["end"]["sum_received"]["bits_per_second"]/1e9
                    else:
                        row = re.search(rf"(?m)^\s*{msg_sz}\s+\d+\s+[\d.]+\s+([\d.]+)", t)
                        if not row:
                            row = re.search(r"(?m)^\s*\d+\s+\d+\s+[\d.]+\s+([\d.]+)", t)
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
    # Multi-rail concurrent GPUDirect RDMA stress (exposes PCIe Gen6 / C2C / GPU-NIC affinity contention)
    rdma_rails = [(idx, r) for idx, r in enumerate(run.site["network"]) if r["kind"] == "rdma"]
    if len(rdma_rails) >= 2 and run.trays >= 2:
        from gb300.modules import bash
        def concurrent_rdma(h):
            idx = run.hosts.index(h)
            peer = idx ^ 1
            if peer >= len(run.hosts) or run.hosts[peer] not in run.online:
                return
            server = idx % 2 == 0
            if not server:
                time.sleep(3)
            cmds = []
            for r_idx, rail in rdma_rails:
                msg_sz = int(rail.get("msg_size", run.site["rdma_msg_size"]))
                p = 18715 + r_idx
                c = [
                    "ib_write_bw", "-d", rail["device"], "-i", str(rail.get("port", 1)),
                    "-p", str(p), "-D", "25", "-q", "16", "-s", str(msg_sz), "--report_gbits", "-F",
                ]
                if "use_cuda" in rail:
                    c.append(f"--use_cuda={rail['use_cuda']}")
                    if rail.get("use_cuda_dmabuf"):
                        c.append("--use_cuda_dmabuf")
                if "gid_index" in rail:
                    c.extend(["-x", str(rail["gid_index"])])
                if not server:
                    c.append(str(ipaddress.ip_address(rail["addresses"][peer])))
                cmds.append(" ".join(c))
            script = "command -v ib_write_bw >/dev/null 2>&1 || exit 77\npids=()\noutdir=$(mktemp -d)\ntrap 'rm -rf \"$outdir\"' EXIT\n"
            for k, cl in enumerate(cmds):
                script += f'{cl} > "$outdir/r{k}.log" 2>&1 &\npids+=("$!")\n'
            script += 'rc=0\nfor p in "${pids[@]}"; do wait "$p" || rc=$?; done\n'
            script += 'for f in "$outdir"/r*.log; do echo "=== $(basename "$f") ==="; cat "$f"; done\nexit "$rc"\n'
            def score_conc(t):
                bws = [ck.number(m[1], True) for m in re.finditer(r"(?m)^\s*\d+\s+\d+\s+[\d.]+\s+([\d.]+)", t)]
                if len(bws) < len(rdma_rails):
                    return "INCOMPLETE", f"多轨并发仅取得 {len(bws)}/{len(rdma_rails)} 轨结果"
                tot = round(sum(bws), 2)
                run.metric("08_external_network", h, f"all_{len(rdma_rails)}_rdma_{'rx' if server else 'tx'}",
                           "concurrent_rdma_total_gbps", tot, "Gb/s",
                           note=f"per_rail={[round(x, 1) for x in bws]}")
                return "PASS", f"{len(rdma_rails)} 轨并发合计 {tot:.2f} Gb/s"
            run.cmd(h, f"rdma_all_rails_concurrent_{'server' if server else 'client'}.log",
                    bash(script), score_conc, 120, optional=True, allow_skip=True)
        run.parallel(f"全部 {len(rdma_rails)} 条 RDMA 轨同向并发压测", concurrent_rdma)

    # Optional 72-GPU Scale-Out NCCL over external CX-8 RDMA fabric (disabling NVLink P2P/SHM/NVLS)
    if run.site.get("scaleout_nccl") and run.trays >= 2:
        from gb300.modules import mpi
        so_args = mpi(run, "microbenchmarks/nccl_tests.sh",
                      ["--op", "allreduce", "--test-params", "-b 8M -e 2G -f 2 -g 1 -c 1"],
                      run.total_gpus, with_gpu_affinity=False)
        so_args[1:1] = [
            "-x", "NCCL_P2P_DISABLE=1", "-x", "NCCL_SHM_DISABLE=1",
            "-x", "NCCL_NVLS_ENABLE=0", "-x", "NCCL_IB_DISABLE=0",
        ]
        def score_so(t):
            rows = ck.nccl_table(t)
            if not rows or any(r["oop_wrong"] != 0 for r in rows):
                return "FAIL", "跨机 CX-8 RDMA NCCL 校验失败"
            peak = max(r["oop_busbw"] for r in rows)
            run.metric("08_external_network", HEAD, "rack_cx8_nccl",
                       "scaleout_rdma_nccl_allreduce_gbs", round(peak, 2), "GB/s")
            return "PASS", f"跨机 CX-8 RDMA AllReduce #wrong=0，峰值 {peak:.1f} GB/s"
        run.cmd(HEAD, f"net_scaleout_nccl_{run.total_gpus}_allreduce.log", so_args,
                score_so, 1800, cwd=run.hpc if os.path.isdir(run.hpc) else None,
                optional=True, allow_skip=True)

    def check_ib_delta(h):
        from gb300.modules import stored
        post_raw = _ib_port_counters(run, h, "post")
        pre_raw = stored(run, h, "net_counters_pre.log")
        verdict_res, port_rows = ck.ib_counters_delta(pre_raw, post_raw)
        run.add(h, "net_counters_delta", verdict_res, optional=verdict_res[0] == "SKIP")
        for pr in port_rows:
            if pr["rate_gbps"] is not None:
                run.metric("08_external_network", h, pr["port"], "negotiated_rate_gbps",
                           pr["rate_gbps"], "Gb/s", note=pr["state"])
            run.metric("08_external_network", h, pr["port"], "link_downed_delta", pr["link_downed_delta"])
            run.metric("08_external_network", h, pr["port"], "fec_err_delta", pr["fec_err_delta"])
    run.parallel("采集测后网卡误码与掉链计数", check_ib_delta)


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
