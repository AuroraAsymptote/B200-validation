"""Environment, host components and post-reboot checks."""
import csv
import ipaddress
import json
import re
import time
from pathlib import Path

import checks as ck

HEAD = "mut_headnode"


def cpu_info(text):
    fields = dict(s.split(":", 1) for s in text.splitlines() if ":" in s)
    cores, sockets = int(fields["CPU(s)"]), int(fields["Socket(s)"])
    return ck.verdict(cores == 144 and sockets == 2, f"{sockets} 插槽 {cores} 逻辑 CPU")


def memory(text):
    gib = int(re.search(r"MemTotal:\s+(\d+)", text)[1])/2**20
    return ck.verdict(gib >= 840, f"操作系统可见 {gib:.1f} GiB，初筛下限 840 GiB")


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
        run.cmd(h, "lscpu.log", ["lscpu"], cpu_info)
        run.cmd(h, "meminfo.log", ["cat", "/proc/meminfo"], memory)
        run.cmd(h, "page_size.log", ["getconf", "PAGESIZE"], lambda s: ck.verdict(int(s)==65536, s.strip()))
        run.cmd(h, "services.log", ["systemctl", "is-active", "nvidia-dcgm", "nvidia-persistenced", "nvidia-imex"])
        run.cmd(h, "fabric.xml", ["nvidia-smi", "-q", "-x"], lambda s: ck.gpu_xml(s, True))
        run.cmd(h, "links.log", ["nvidia-smi", "nvlink", "-s"], ck.links)
        run.cmd(h, "nvme.json", ["nvme", "list", "-o", "json"])
        run.cmd(h, "pci.log", ["lspci", "-nn"])
        cards = list(csv.reader(stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True))
        osrelease = run.cmd(h, "os.log", ["cat", "/etc/os-release"])
        kernel = run.cmd(h, "kernel.log", ["uname", "-r"])
        dcgm = run.cmd(h, "dcgm.log", ["dcgmi", "-v"], version)
        toolkit = run.cmd(h, "nvcc.log", ["nvcc", "--version"], cuda)
        if not recovery:
            # An unavailable tool for another module must not block inventory collection.
            def tools(t):
                missing = [s for s in t.splitlines() if s.startswith("MISSING ")]
                return ("SKIP", ", ".join(missing)) if missing else ck.collected(t)
            run.cmd(h, "dependencies.log", bash('''
for tool in "$@"; do
    if command -v "$tool"; then continue; fi
    echo "MISSING $tool"
done
''', "mpirun", "dcgmi", "nvidia-smi", "nvbandwidth", "ipmitool", "nvme", "fio",
                 "iperf3", "ib_write_bw", "rdma", "stress-ng", "numactl", "stdbuf",
                 run.site["cutlass_bin"], run.site["stream_bin"], f"{run.hpc}/hpl-mxp.sh",
                 *(f"{run.hpc}/microbenchmarks/{name}.sh" for name in (
                     "gemm_tests", "nccl_tests", "nvshmem_device_tests"))), tools, optional=True)
        firmwares = {row[5] for row in cards}
        if len(firmwares) != 1 or "N/A" in firmwares:
            run.add(h, "vbios", ("FAIL", str(sorted(firmwares))))
        versions[h] = (osrelease, kernel, dcgm, toolkit, sorted(firmwares))
        run.snapshot[h] = {"boot": stored(run, h, "boot_pre.log").strip(),
                           "uuids": sorted(row[1] for row in cards)}
    run.parallel("环境及 Fabric 巡检", inspect)
    if len(versions) == 18:
        run.add(HEAD, "versions", ck.verdict(all(v == versions[run.hosts[0]] for v in versions.values()),
                                             "核对 OS、内核、DCGM、CUDA 和 VBIOS 一致性"))
    run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"], lambda t: ck.imex(t, run.hosts))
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
            run.add(host, "gpu_recovery", ck.verdict(old["uuids"] == now["uuids"] and len(now["uuids"]) == 4,
                                                    "重启前后 GPU UUID 一致性"))


def host_stress(run, h, cpu, values):
    duration = run.site["stress_seconds"]
    run.cmd(h, "lscpu.log", ["lscpu"], cpu_info)
    run.cmd(h, "meminfo.log", ["cat", "/proc/meminfo"], memory)
    run.cmd(h, "numa.log", ["numactl", "--hardware"])
    pre = run.cmd(h, "kernel_pre.log", ["dmesg"])
    if not cpu:
        def stream(t):
            if re.search("validation failed|failed validation", t, re.I):
                return "FAIL", "STREAM 校验失败"
            speeds = {k: ck.number(v, True) for k, v in re.findall(
                r"(?im)^\s*(Copy|Scale|Add|Triad):\s*([\d.]+)", t)}
            if len(speeds) != 4 or not re.search("Solution Validates", t, re.I):
                return "INCOMPLETE", "STREAM 带宽或校验不完整"
            values[h] = speeds["Triad"]
            return ck.threshold(values[h], run.site["minima"].get("triad"), "MB/s Triad")
        run.cmd(h, "stream.log", ["env", "OMP_NUM_THREADS=144", "OMP_PROC_BIND=spread",
                                  run.site["stream_bin"]], stream, 900)
    args = (["--cpu", "0", "--cpu-method", "matrixprod"] if cpu else
            ["--vm", "2", "--vm-bytes", "65%", "--vm-keep"])
    def stress(t):
        if re.search(r"failed:\s*[1-9]|\bFAIL\b|unsuccessful run", t, re.I):
            return "FAIL", "stress-ng 报错"
        row = re.search(r"\]\s+(?:cpu|vm)\s+\d+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", t)
        if not row or "successful run completed" not in t or float(row[1]) < duration*0.98:
            return "INCOMPLETE", "stress-ng 无完成标志、缺少指标或时长不足"
        if cpu:
            values[h] = ck.number(row[2], True)
            return ck.threshold(values[h], run.site["minima"].get("cpu"), "bogo ops/s")
        return "PASS", f"内存校验 {row[1]}s"
    run.cmd(h, "stress.log", ["stress-ng", *args, "--verify", "--metrics-brief", "--stdout",
                              "--timeout", f"{duration}s"], stress, duration+180)
    post = run.cmd(h, "kernel_post.log", ["dmesg"])
    if pre and post:
        errors = [s for s in post.splitlines() if s not in pre and
                  re.search(r"Hardware Error|EDAC.*(?:\bUE\b|uncorrect|error)|Out of memory", s, re.I)]
        run.add(h, "RAS", ck.verdict(not errors, str(errors[:4]) if errors else "未发现新增内核硬件错误"))


FIO = r'''
base=$1
[[ -d "$base" && "$base" = /* ]] || exit 2
[[ $(df -PB1 -- "$base" | awk 'NR==2 {print $4}') -ge 8589934592 ]] || exit 3
dir=$(mktemp -d -- "$base/gb300.XXXXXXXX")
trap 'rm -f -- "$dir/probe"; rmdir -- "$dir"' EXIT
fio --output-format=json --filename="$dir/probe" --ioengine=libaio --direct=1 --iodepth=32 \
    --size=4G --group_reporting --name=write --rw=write --bs=1M --verify=crc32c --do_verify=1 \
    --name=read --stonewall --rw=read --bs=1M \
    --name=randread --stonewall --rw=randread --bs=4k --runtime=30 --time_based \
    --name=randwrite --stonewall --rw=randwrite --bs=4k --runtime=30 --time_based
'''


def fio_result(t, minima):
    jobs = {job["jobname"]: job for job in json.loads(t)["jobs"]}
    results, states = [], []
    for name in ("write", "read", "randread", "randwrite"):
        job = jobs[name]
        if int(job["error"]):
            return "FAIL", f"{name} 错误 {job['error']}"
        group = job["write" if "write" in name else "read"]
        stat = "iops" if "rand" in name else "bw_bytes"
        val = ck.number(group[stat], True)
        states.append(ck.threshold(val, minima.get(name), stat)[0])
        results.append(f"{name} {val:.1f} {stat} 平均/P99完成延迟 "
                       f"{group['clat_ns']['mean']/1000:.1f}/{group['clat_ns']['percentile']['99.000000']/1000:.1f}μs")
    return ck.worst(states), " | ".join(results)


def storage(run, h):
    from modules import bash
    run.cmd(h, "nvme.json", ["nvme", "list", "-o", "json"])
    devices = run.cmd(h, "controllers.log", ["ls", "-1", "/sys/class/nvme"]).split()
    def smart(t):
        fields = json.loads(t)
        issues = {k: int(str(fields[k]), 0) for k in ("critical_warning", "media_errors")}
        return ck.verdict(not any(issues.values()), str(issues))
    controllers = [dev for dev in devices if re.fullmatch(r"nvme\d+", dev)]
    if not controllers:
        run.add(h, "SMART", ("INCOMPLETE", "未发现 NVMe 控制器"))
    for dev in controllers:
        run.cmd(h, dev+"_smart.json", ["nvme", "smart-log", "/dev/"+dev, "-o", "json"], smart)
    path = run.site["fio_dir"]
    if not path:
        run.add(h, "fio", ("SKIP", "未指定测试挂载目录 fio_dir"))
        return
    run.cmd(h, "mount.log", ["findmnt", "-T", path])
    run.cmd(h, "fio.json", bash(FIO, path), lambda t: fio_result(t, run.site["minima"]), 1800)


def network(run):
    def links(h):
        run.cmd(h, "net.log", ["ip", "-s", "link"])
        run.cmd(h, "nic_pci.log", ["lspci", "-nn"])
        run.cmd(h, "rdma.log", ["rdma", "link", "show"])
    run.parallel("网卡及链路清点", links)
    if not run.site["network"]:
        for h in run.online:
            run.add(h, "traffic", ("SKIP", "请配置 CX-8 / BF3 的测试地址和端口"))
    for i, rail in enumerate(run.site["network"]):
        kind = rail["kind"]
        ips = [str(ipaddress.IPv4Address(ip)) for ip in rail["addresses"]]
        if len(set(ips)) != 18 or len(ips) != 18 or kind not in ("tcp", "rdma"):
            raise ValueError("每条测试网络需配置 18 个唯一 IPv4 地址及 tcp/rdma 类型")
        for direction in (0, 1):
            def pair(h):
                idx = run.hosts.index(h)
                peer = idx ^ 1
                if run.hosts[peer] not in run.online:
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
                    return ck.threshold(value, rail.get("min_gbps"), "Gb/s")
                run.cmd(h, f"{kind}_{i}_{'server' if server else 'client'}.log", args, score, 90)
            run.parallel(f"{kind} 网络 {i} 方向 {direction}", pair)


def execute(run, module):
    from modules import spread
    if module in ("05", "06"):
        values = {}
        run.parallel("主机压力与校验", lambda h: host_stress(run, h, module == "05", values))
        spread(run, "CPU" if module == "05" else "Triad", values, 18)
    elif module == "07":
        run.parallel("NVMe SMART 与文件级 fio", lambda h: storage(run, h))
    elif module == "08":
        network(run)
