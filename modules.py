"""Tests shared by the ten shell entry points. All host arguments are data."""
import csv
import json
import os
import re
import shutil
import statistics
import tarfile
import time

import checks as ck
import extras
import power

HEAD = "mut_headnode"
AFFINITY = ["--cpu-affinity", "0-35:36-71:72-107:108-143",
            "--mem-affinity", "0:0:1:1", "--gpu-affinity", "0:1:2:3"]
SUT = ["device_to_device_memcpy_write_ce", "device_to_device_memcpy_read_ce"]
C2C = ["host_to_device_memcpy_ce", "device_to_host_memcpy_ce",
       "host_to_device_bidirectional_memcpy_ce", "device_to_host_bidirectional_memcpy_ce"]
BOOT = ["cat", "/proc/sys/kernel/random/boot_id"]


def bash(script, *args):
    return ["bash", "-euo", "pipefail", "-c", script, "gb300", *args]


def stored(run, host, file):
    path = run.folder(host) / file
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def execute(run):
    module = run.module[:2]
    boot = {}
    devices = {}
    def identify(h):
        value = run.cmd(h, "boot_pre.log", BOOT).strip()
        if not re.fullmatch(r"[0-9a-fA-F-]{36}", value):
            return
        boot[h] = value
        if module in ("00", "01", "02", "03", "04", "09"):
            text = run.cmd(h, "inventory.csv",
                           ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version,vbios_version",
                            "--format=csv,noheader,nounits"], ck.inventory)
            devices[h] = list(csv.reader(text.splitlines(), skipinitialspace=True))
    run.parallel("核对托盘身份与设备清单", identify, run.hosts)
    run.online = [h for h in run.hosts if h in boot]
    complete = len(set(boot.values())) == 18
    if not complete:
        run.add(HEAD, "hosts", ("INCOMPLETE", "有托盘离线、身份重复或系统启动 ID 无法读取"))
    else:
        run.add(HEAD, "hosts", ("PASS", "18 个不同托盘"))
    if devices:
        rows = [row for group in devices.values() for row in group]
        if len(rows) != 72 or len({row[1] for row in rows if len(row) == 6}) != 72:
            run.add(HEAD, "gpu_count", ("INCOMPLETE", "未取得 72 个唯一 GPU UUID"))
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
                run.parallel("收集 NVDebug", lambda h: debug(run, h))
        else:
            extras.execute(run, module)
    finally:
        run.parallel("检查托盘是否失联或重启", lambda h: run.cmd(
            h, "boot_post.log", BOOT, lambda t: ck.verdict(t.strip() == boot[h], "启动 ID 复核")))


def snapshot(run, h, phase):
    module = run.module[:2]
    after = phase == "post"
    if module in ("01", "04"):
        run.cmd(h, f"gpu_{phase}.xml", ["nvidia-smi", "-q", "-x"], ck.gpu_xml)
    if module in ("02", "04"):
        run.cmd(h, f"nvlink_{phase}.log", ["nvidia-smi", "nvlink", "-s"], ck.links)
        err = run.cmd(h, f"nvlink_err_{phase}.log", ["nvidia-smi", "nvlink", "-e"])
        if after:
            run.add(h, "nvlink_delta", ck.evaluate(
                lambda t: ck.counters(stored(run, h, "nvlink_err_pre.log"), t), err))
        else:
            run.cmd(h, "topo.log", ["nvidia-smi", "topo", "-p2p", "n"])
    if module in ("03", "04"):
        power.snapshot(run, h, phase)
    kernel = run.cmd(h, f"dmesg_{phase}.log", ["dmesg"])
    if after:
        run.add(h, "Xid", ck.xid(stored(run, h, "dmesg_pre.log"), kernel))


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
    # The host engine creates server-side artifacts. Use a different directory for every test.
    base = f"/var/tmp/{run.name}-dcgm-{test}"
    args = ["dcgmi", "diag", "-r", test, "-j", "--statspath", base,
            "--log-filename", f"{run.name}-{test}.log"]
    if test == "4":
        args.extend(["-p", "nvbandwidth.is_allowed=true"])
    run.cmd(h, file, bash('''
mkdir -m 0750 -- "$1"
if [[ $EUID == 0 ]] && id -u nvidia-dcgm >/dev/null 2>&1; then
    chown nvidia-dcgm -- "$1"
fi
shift
exec "$@"
''', base, *args), lambda t: ck.dcgm(t, test), 10800)
    run.cmd(h, f"stats_{test}.tar.gz", ["tar", "-czf", "-", "-C", base, "."], check_tar,
            limit=300, binary=True, optional=True)
    run.cmd(h, f"nvvs_{test}.log", ["cat", str(run.dcgm / "nvvs" / f"{run.name}-{test}.log")],
            lambda p: ck.collected("x" if p.stat().st_size else ""), binary=True, optional=True)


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
            lambda t: ck.dcgm(t, plugin, run.hosts), budget+300)
    elapsed = time.monotonic()-start
    # Preserve the original head report and give each tray its own matching entity rows.
    try:
        doc = json.loads(raw)
        test = doc["test_categories"][0]["tests"][0]
        by_name = {n["hostname"]: n["host_id"] for n in doc["hosts"]}
        for h in run.hosts:
            rows = [r for r in test.get("results", []) if h in by_name and r["host_id"] == by_name[h]
                    and (r.get("entity_group_id") == 1 or r.get("entity_group","").lower() == "gpu")]
            file = tag+".entities.json"
            (run.folder(h)/file).write_text(json.dumps(rows, indent=2), encoding="utf-8")
            states = {r["entity_id"]: r["status"] for r in rows}
            if any(str(s).lower() in ("fail", "failed") for s in states.values()):
                state = "FAIL"
            elif set(states) != ck.GPUS or len(rows) != 4:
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
                result = ck.evaluate(lambda s: ck.bandwidth(s, ["multinode_"+n for n in SUT],
                                                             72, run.site["mut_gbs"]),
                                     dest.read_text(encoding="utf-8", errors="replace"))
            else:
                result = ("PASS", "已采集")
        except OSError as exc:
            result = ("INCOMPLETE", f"{src} {exc}")
        run.add(HEAD, dest.name, result, optional=not matrix)


def mpi(run, relative, params, ranks=4):
    args = ["mpirun"]
    if run.user == "root":
        args.append("--allow-run-as-root")
    if ranks > 4:
        path = run.hostfile
        if ranks != 72:
            path = run.head / f"hosts_{ranks}.txt"
            path.write_text("\n".join(run.hosts[:ranks//4]) + "\n", encoding="utf-8")
        args.extend(["--hostfile", str(path)])
    return [*args, "-np", str(ranks), "--map-by", "ppr:4:node", "--bind-to", "none",
            "--wdir", run.hpc, f"./{relative}", *params, *AFFINITY]


def gemm(run, h, mode, values):
    file = f"gpu_gemm_{mode}"
    path = f"{run.root}/{file}"
    args = mpi(run, "microbenchmarks/gemm_tests.sh",
               ["--params", f"--type=fp64emu2 --mode={mode} --iter=128 --verbose"])
    # Preserve the MPI rank environment for the HPC wrapper and its GPU affinity.
    wrapper = args.index("./microbenchmarks/gemm_tests.sh")
    args[wrapper:wrapper] = bash('''
out=$1
shift
exec "$@" > "$out.$OMPI_COMM_WORLD_LOCAL_RANK"
''', path)
    raw = run.cmd(h, file+".log", bash('''
mkdir -p -- "$(dirname "$1")"
cd "$2"
out=$1
shift 2
rc=0
"$@" || rc=$?
for g in 0 1 2 3; do
    echo "===== GPU $g ====="
    if [[ -s "$out.$g" ]]; then cat "$out.$g"; else rc=1; fi
done
exit "$rc"
''', path, run.hpc, *args), limit=1800)
    if not raw:
        return
    def summary(t):
        if re.search(r"\b(failed|incorrect|mismatch)\b|(?:errors?|drops?)\s*[:=]\s*[1-9]", t+"\n"+raw, re.I):
            return "FAIL", "GEMM 错误或掉速"
        blocks = t.split("===== GPU ")[1:]
        if len(blocks) != 4:
            return "INCOMPLETE", "缺少逐卡摘要"
        for g, block in enumerate(blocks):
            info = block.partition("\n")[2].strip()
            if mode == "check":
                if info and not re.search(r"\b(passed|no errors?|0 errors?|errors?\s*[:=]\s*0)\b", info, re.I):
                    return "INCOMPLETE", f"GPU{g} 正确性摘要需复核"
            else:
                found = re.search(r"\bmean\b[^\d\n]*("+ck.NUM+r")", info, re.I)
                if not found:
                    return "INCOMPLETE", "未识别平均算力"
                values[f"{h}/GPU{g}"] = ck.number(found[1], True)
        return "PASS", "4 卡 GEMM 结果见摘要"
    run.cmd(h, file+"_summary.log", bash('''
cd "$1"
out=$2
shift 2
for parser in ./microbenchmarks/gemm_parse_results.sh ./gemm_tests/gemm_parse_results.sh ./gemm_parse_results.sh; do
    if [[ -x $parser ]]; then
        for g in 0 1 2 3; do
            echo "===== GPU $g ====="
            "$parser" "$@" "$out.$g"
        done
        exit 0
    fi
done
exit 127
''', run.hpc, path, *(["--correctness"] if mode == "check" else ["--stats", "--drops"])), summary)


def spread(run, label, values, count):
    if len(values) != count:
        run.add(HEAD, label, ("INCOMPLETE", f"可用测量 {len(values)}/{count}"))
        return
    mean = statistics.mean(values.values())
    deviation = (max(values.values())-min(values.values()))*100/mean
    run.add(HEAD, label, ck.verdict(deviation <= run.site["spread_percent"],
            f"均值 {mean:.2f}，极差/均值 {deviation:.2f}%（限值 {run.site['spread_percent']}%），"
            f"最低 {min(values, key=values.get)}"))


def gpu(run):
    run.parallel("DCGM Level 1", lambda h: diag(run, h, "1", "gpu_diag_r1.json"))
    fp64 = {}
    for mode in ("check", "perf"):
        run.parallel("GEMM fp64emu2 "+mode, lambda h: gemm(run, h, mode, fp64))
    spread(run, "fp64emu2", fp64, 72)
    for label, dtype in (("bf16", "bf16"), ("fp8", "fe4m3"), ("fp4", "fe2m1")):
        values = {}
        def benchmark(h):
            uuids = {int(row[0]): row[1] for row in csv.reader(
                stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True)}
            for g in range(4):
                operation = "block_scaled_gemm" if label == "fp4" else "gemm"
                args = ["env", f"CUDA_VISIBLE_DEVICES={uuids[g]}", run.site["cutlass_bin"],
                        f"--operation={operation}", f"--A={dtype}", f"--B={dtype}",
                        "--m=8192", "--n=8192", "--k=8192", "--verification-enabled=true",
                        "--warmup-iterations=5", "--profiling-iterations=20"]
                kernel = run.site["kernels"].get(label)
                if kernel:
                    args.append(f"--kernels={kernel}")
                def score(t):
                    if re.search(r"Disposition:\s*(Failed|Incorrect)|Status:\s*(Error|Failed)", t, re.I):
                        return "FAIL", "CUTLASS 验证失败"
                    value = ck.cutlass(t)
                    values[f"{h}/GPU{g}"] = value
                    return ck.threshold(value, run.site["minima"].get(label), "TFLOP/s")
                run.cmd(h, f"{label}_gpu{g}.log", args, score, 1800)
        run.parallel(f"CUTLASS {label} 逐卡计算", benchmark)
        spread(run, label, values, 72)
    for label, names in (("HBM", ["device_local_copy_sm"]), ("C2C", C2C)):
        run.parallel(label, lambda h: run.cmd(h, label+".json", ["nvbandwidth", "--format", "json",
                      "-t", *names], lambda t: ck.bandwidth(t, names, 4), 1800))
    run.log("整柜 HPL-MxP")
    def hpl(t):
        if re.search(r"\bFAILED\b|residual.*fail", t, re.I):
            return "FAIL", "残差校验失败"
        if not re.search(r"\bPASSED\b", t):
            return "INCOMPLETE", "未找到 PASSED"
        lines = [s.strip() for s in t.splitlines() if re.match(r"^\s*W\S*\s+\d+", s)]
        return "PASS", "残差通过 " + (lines[-1] if lines else "，算力见原日志")
    run.cmd(HEAD, "gpu_72_hpl_mxp.log", mpi(run, "hpl-mxp.sh", [
        "--nprow", "8", "--npcol", "9", "--nporder", "row", "--n", str(run.site["hpl_n"]),
        "--nb", str(run.site["hpl_nb"]), "--sloppy-type", run.site["hpl_type"]], 72),
        hpl, 10800, cwd=run.hpc)
    run.parallel("DCGM Level 4", lambda h: diag(run, h, "4", "gpu_diag_r4.json"))


def comm(run):
    run.cmd(HEAD, "imex_nodes.log", ["nvidia-imex-ctl", "-N"], lambda t: ck.imex(t, run.hosts))
    run.parallel("单托盘 P2P", lambda h: run.cmd(h, "p2p.json", ["nvbandwidth", "--format",
                 "json", "-t", *SUT], lambda t: ck.bandwidth(t, SUT, 4, run.site["sut_gbs"]), 1800))
    mndiag(run, "mnnvbandwidth", "comm_mndiag_mnnvbandwidth", "mnnvbandwidth.targetNumPairs=-1", 3600)
    if run.site["pair_debug"]:
        mndiag(run, "mnnvbandwidth", "pair_debug",
               "mnnvbandwidth.gpuPairs=all;mnnvbandwidth.time_to_run=43200", 43200)
    for n in (4, *run.site["nccl_extra"], 72):
        for op in ("allreduce", "allgather", "reduce_scatter", "alltoall"):
            args = mpi(run, "microbenchmarks/nccl_tests.sh", ["--op", op,
                       "--test-params", "-b 8 -e 16G -f 2 -g 1 -c 1"], n)
            def launch(h):
                run.cmd(h, f"comm_nccl_{n}_{op}.log", args, lambda t: ck.nccl(t, n), 3600,
                        cwd=run.hpc if h == HEAD else None)
            if n == 4:
                run.parallel("单托盘 NCCL "+op, launch)
            else:
                run.log(f"{n} 卡 NCCL {op}")
                launch(HEAD)
    def nvshmem(t):
        if re.search(r"timed? ?out|\berror\b|\bfailed\b", t, re.I):
            return "FAIL", "NVSHMEM 超时或错误"
        if not re.search(r"(?m)^\s*\|?\s*\d+\s+[|\s]*\d+\.\d+", t):
            return "INCOMPLETE", "未识别延迟数据"
        return "PASS", "延迟曲线见日志"
    run.cmd(HEAD, "comm_nvshmem_72_alltoall.log", mpi(run, "microbenchmarks/nvshmem_device_tests.sh",
            ["--op", "alltoall", "--test-params", "-s 1024 -e 1048576"], 72), nvshmem, 1800, cwd=run.hpc)
    for suite in ("gpu-to-rack", "pairwise", "fabric-stress", "all-to-one", "multicast"):
        budget = run.site["loom_seconds"]
        mndiag(run, "nvloom", "nvloom_"+suite,
               f"nvloom.suite={suite};nvloom.time_to_run={budget}", budget)
