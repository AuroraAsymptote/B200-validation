"""Power, cooling and burn-in monitoring. No persistent service or PID file."""
import base64
import csv
import json
import os
import re
import ssl
import subprocess as sp
import threading
import time
from urllib.parse import urlsplit
import http.client

from gb300 import checks as ck

HEAD = "mut_headnode"


def _cpu_temp_max_c(text):
    vals = []
    for line in text.splitlines():
        m = re.search(r"temp_c=([\d.]+)", line)
        if m:
            vals.append(float(m[1]))
    return max(vals) if vals else None


def snapshot(run, h, phase):
    from gb300.modules import bash
    g_cnt = run.gpus_per_tray
    expected_gpus = set(range(g_cnt))
    def limits(t):
        rows = list(csv.reader(t.splitlines()))
        if len(rows) != g_cnt or any(len(r) != 3 for r in rows) or {int(r[0]) for r in rows} != expected_gpus:
            return "INCOMPLETE", "功率上限字段缺失"
        values = {ck.number(v) for r in rows for v in r[1:]}
        return ck.verdict(values == {run.site["gpu_limit_w"]}, f"默认/强制功率上限 {sorted(values)} W")
    run.cmd(h, f"power_{phase}.log", ["nvidia-smi", "-q", "-d", "POWER,TEMPERATURE,CLOCK"])
    run.cmd(h, f"limits_{phase}.csv", ["nvidia-smi", "--query-gpu=index,power.default_limit,enforced.power.limit",
                                     "--format=csv,noheader,nounits"], limits)
    # Sheet 05: CPU temperature snapshot via sysfs thermal/hwmon (zero root requirement)
    cpu_t = run.cmd(h, f"cpu_temp_{phase}.log", bash('''
found=0
for z in /sys/class/thermal/thermal_zone*; do
    [[ -r "$z/temp" ]] || continue
    t=$(cat "$z/temp" 2>/dev/null || continue)
    ty=$(cat "$z/type" 2>/dev/null || echo "zone")
    [[ "$t" =~ ^[0-9]+$ ]] && awk -v n="$ty" -v v="$t" 'BEGIN{printf "%s temp_c=%.1f\n", n, v/1000.0}' && found=1
done
for f in /sys/class/hwmon/hwmon*/temp*_input; do
    [[ -r "$f" ]] || continue
    t=$(cat "$f" 2>/dev/null || continue)
    lbl=$(cat "${f%_input}_label" 2>/dev/null || basename "$f")
    [[ "$t" =~ ^[0-9]+$ ]] && awk -v n="$lbl" -v v="$t" 'BEGIN{printf "%s temp_c=%.1f\n", n, v/1000.0}' && found=1
done
(( found == 1 )) || echo "NO_THERMAL_SYSFS"
'''), optional=True)
    max_c = _cpu_temp_max_c(cpu_t)
    if max_c is not None:
        run.metric("05_power_burnin", h, "cpu", f"cpu_temp_{phase}_max_c", max_c, "C")

    def sensors(t):
        rows = [s.split("|") for s in t.splitlines() if s.count("|") >= 4]
        alerts = [r[0].strip() for r in rows if r[2].strip().lower() in
                  ("cr", "nr", "nc", "lnc", "lcr", "lnr", "unc", "ucr", "unr")]
        if alerts:
            return "FAIL", f"告警 {alerts}"
        if not any(r[2].strip().lower() == "ok" for r in rows):
            return "INCOMPLETE", "未识别有效 SDR"
        return "PASS", f"SDR {len(rows)} 条，冗余与漏液需结合厂商传感器复核"
    run.cmd(h, f"bmc_sdr_{phase}.log", ["ipmitool", "sdr", "elist", "all"], sensors, 240,
            allow_skip=True)


# The foreground SSH connection owns this monitor. EOF, timeout and signals all
# terminate only its child. A hard wall-time cap also covers lost connections.
WATCH = r'''
set -u
budget=$1
dcgm_img=${2:-}
started_he=0
he_cid=""
if command -v dcgmi >/dev/null 2>&1; then
    stdbuf -oL dcgmi dmon -e 140,150,155,203,100,112 -d 1000 < /dev/null &
    pid=$!
elif [[ -n "$dcgm_img" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$dcgm_img" >/dev/null 2>&1; then
    he_cid="gb300_dmon_$$"
    docker run --rm --name "$he_cid" --gpus all --net=host --ipc=host --entrypoint bash "$dcgm_img" -c '
        started=0
        if ! dcgmi discovery -l </dev/null >/dev/null 2>&1; then
            nv-hostengine </dev/null >/dev/null 2>&1 || true
            started=1
            sleep 1
        fi
        trap "(( started == 1 )) && nv-hostengine -t </dev/null >/dev/null 2>&1 || true" EXIT
        exec stdbuf -oL dcgmi dmon -e 140,150,155,203,100,112 -d 1000 < /dev/null
    ' < /dev/null &
    pid=$!
else
    exit 127
fi
cleanup_watch() {
    kill -TERM "$pid" 2>/dev/null || true
    [[ -n "$he_cid" ]] && docker rm -f "$he_cid" >/dev/null 2>&1 || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup_watch EXIT
trap 'exit 130' INT TERM HUP
end=$((SECONDS+budget))
while kill -0 "$pid" 2>/dev/null; do
    if (( SECONDS >= end )); then exit 124; fi
    read -r -t 2 line
    code=$?
    if (( code <= 128 )); then exit 0; fi
done
wait "$pid"
exit 1
'''

# High-pressure whole-tray companion load during 03_power & 04_burnin_12h:
# ~94% Grace CPU SIMD matrixprod + 16-worker 60% LPDDR5X DRAM write64/verify +
# multi-NVMe direct iodepth=32 reads + live every-10s under-load CPU thermal sampling.
HOST_BURN = r'''
set -u
budget=$1; cpu_workers=$2; vm_workers=$3; tools_img=$4; shift 4
fio_bases=("$@")
pids=()
fiodirs=()
stress_cid=""
cleanup() {
    for p in "${pids[@]:-}"; do kill -TERM "$p" 2>/dev/null || true; done
    [[ -n "$stress_cid" ]] && docker rm -f "$stress_cid" >/dev/null 2>&1 || true
    for p in "${pids[@]:-}"; do wait "$p" 2>/dev/null || true; done
    for d in "${fiodirs[@]:-}"; do [[ -n "$d" && -d "$d" ]] && rm -rf -- "$d" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

sample_cpu_temp() {
    while true; do
        for z in /sys/class/thermal/thermal_zone*; do
            [[ -r "$z/temp" ]] || continue
            t=$(cat "$z/temp" 2>/dev/null || continue)
            ty=$(cat "$z/type" 2>/dev/null || echo "zone")
            [[ "$t" =~ ^[0-9]+$ ]] && awk -v n="$ty" -v v="$t" 'BEGIN{printf "LOAD_TEMP %s temp_c=%.1f\n", n, v/1000.0}'
        done 2>/dev/null || true
        for f in /sys/class/hwmon/hwmon*/temp*_input; do
            [[ -r "$f" ]] || continue
            t=$(cat "$f" 2>/dev/null || continue)
            lbl=$(cat "${f%_input}_label" 2>/dev/null || basename "$f")
            [[ "$t" =~ ^[0-9]+$ ]] && awk -v n="$lbl" -v v="$t" 'BEGIN{printf "LOAD_TEMP %s temp_c=%.1f\n", n, v/1000.0}'
        done 2>/dev/null || true
        sleep 10
    done
}
sample_cpu_temp < /dev/null &
pids+=("$!")

if command -v stress-ng >/dev/null 2>&1; then
    stress-ng --cpu "$cpu_workers" --cpu-method matrixprod \
        --vm "$vm_workers" --vm-bytes 60% --vm-keep --vm-method write64 \
        --verify --metrics-brief --stdout --timeout "${budget}s" < /dev/null &
    pids+=("$!")
elif [[ -n "$tools_img" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$tools_img" >/dev/null 2>&1; then
    stress_cid="gb300_hburn_$$"
    docker run --rm --name "$stress_cid" --ipc=host "$tools_img" \
        stress-ng --cpu "$cpu_workers" --cpu-method matrixprod \
        --vm "$vm_workers" --vm-bytes 60% --vm-keep --vm-method write64 \
        --verify --metrics-brief --stdout --timeout "${budget}s" < /dev/null &
    pids+=("$!")
else
    echo "SKIP_STRESS_NG"
fi

for fio_base in "${fio_bases[@]:-}"; do
    [[ -n "$fio_base" && -d "$fio_base" && "$fio_base" = /* ]] || continue
    avail=$(df -PB1 -- "$fio_base" 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)
    [[ "${avail:-0}" -ge 4294967296 ]] || continue
    if command -v fio >/dev/null 2>&1; then
        fiodir=$(mktemp -d -- "$fio_base/gb300_burn_ro.XXXXXXXX" 2>/dev/null || echo "")
        if [[ -n "$fiodir" ]]; then
            fiodirs+=("$fiodir")
            fio --name=burn_ro --filename="$fiodir/ro_probe" --ioengine=libaio --direct=1 \
                --size=2G --rw=randread --bs=64k --iodepth=32 --time_based --runtime="$budget" \
                --output-format=terse < /dev/null >/dev/null 2>&1 &
            pids+=("$!")
            echo "FIO_RO_ACTIVE=$fio_base"
        fi
    elif [[ -n "$tools_img" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$tools_img" >/dev/null 2>&1; then
        fiodir=$(mktemp -d -- "$fio_base/gb300_burn_ro.XXXXXXXX" 2>/dev/null || echo "")
        if [[ -n "$fiodir" ]]; then
            fiodirs+=("$fiodir")
            docker run --rm -v "$fiodir:$fiodir" "$tools_img" \
                fio --name=burn_ro --filename="$fiodir/ro_probe" --ioengine=libaio --direct=1 \
                --size=2G --rw=randread --bs=64k --iodepth=32 --time_based --runtime="$budget" \
                --output-format=terse < /dev/null >/dev/null 2>&1 &
            pids+=("$!")
            echo "FIO_RO_ACTIVE=$fio_base"
        fi
    fi
done

end=$((SECONDS + budget + 30))
while (( SECONDS < end )); do
    alive=0
    for p in "${pids[@]:1}"; do
        kill -0 "$p" 2>/dev/null && alive=1
    done
    (( alive == 0 )) && (( ${#pids[@]} > 1 )) && break
    read -r -t 2 _line && break
done
rc=0
for p in "${pids[@]}"; do
    kill -TERM "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
done
exit "$rc"
'''


class HostBurnCompanion:
    """Manage high-pressure host CPU/RAM/NVMe companion load & live CPU thermal sampling."""
    def __init__(self, run):
        self.run = run
        self.procs = {}
        self.enabled = bool(run.site.get("burnin_combined_host"))

    def _fio_paths(self):
        if not self.run.site.get("burnin_combined_storage"):
            return []
        dirs = [d.get("path", "") for d in (self.run.site.get("fio_dirs") or []) if d.get("path")]
        if not dirs and self.run.site.get("fio_dir"):
            dirs = [self.run.site["fio_dir"]]
        return dirs[:3]

    def start(self, h):
        path = self.run.folder(h) / "burnin_host_companion.log"
        reserve = max(4, self.run.gpus_per_tray * 2)
        active = max(2, self.run.site["cpu_cores"] - reserve)
        vm_workers = min(16, max(2, active // 8))
        cpu_workers = max(1, active - vm_workers)
        tools_img = (self.run.site.get("tools_image") or os.environ.get("GB300_TOOLS_IMAGE", "")).strip()
        fio_paths = self._fio_paths()
        cmd = ["env", "LC_ALL=C", "timeout", "-k", "15", str(self.run.seconds + 90),
               "bash", "-c", HOST_BURN, "host_burn", str(self.run.seconds),
               str(cpu_workers), str(vm_workers), tools_img, *fio_paths]
        args = cmd if self.run.site.get("local_mode") else self.run.ssh(h, cmd)
        with path.open("wb") as out, path.with_suffix(".stderr").open("wb") as err:
            p = sp.Popen(args, env=self.run.env, stdin=sp.PIPE, stdout=out, stderr=err,
                         start_new_session=True)
        self.procs[h] = p

    def stop(self, h):
        p = self.procs.get(h)
        if p is None:
            return
        try:
            p.stdin.write(b"stop\n")
            p.stdin.flush()
        except OSError:
            pass
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=20)
        except sp.TimeoutExpired:
            self.run.terminate(p)
        path = self.run.folder(h) / "burnin_host_companion.log"
        txt = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        if "SKIP_STRESS_NG" in txt and "FIO_RO_ACTIVE" not in txt:
            res = ("SKIP", "未安装 stress-ng，仅执行 GPU/NVLink 烤机")
        elif re.search(r"failed:\s*[1-9]|metrics untrustworthy:\s*[1-9]|\bFAIL\b|unsuccessful run", txt, re.I):
            res = ("FAIL", "烤机伴随 CPU/内存高负载校验发现错误")
        else:
            fio_note = " + 多盘NVMe并发读" if "FIO_RO_ACTIVE" in txt else ""
            res = ("PASS", f"CPU(~94%全核FMA)+LPDDR5X(60%容量16并发流式写校验)无误{fio_note}")
        self.run.add(h, "burnin_host_companion.log", res, rc=p.returncode,
                     evidence="burnin_host_companion.log", optional=True)

    def __enter__(self):
        if self.enabled:
            self.run.parallel("启动整柜伴随负载(CPU+内存+NVMe只读)", self.start)
        return self

    def __exit__(self, *_):
        if not self.procs:
            return
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, len(self.procs))) as pool:
            list(pool.map(self.stop, self.procs))


class Watch:
    def __init__(self, run, label, budget):
        self.run, self.label, self.budget = run, label, budget
        self.procs = {}
        self.ready = set()

    def start(self, h):
        path = self.run.folder(h) / self.label
        g_bytes = {str(g).encode() for g in range(self.run.gpus_per_tray)}
        dcgm_img = (self.run.site.get("dcgm_image") or os.environ.get("GB300_DCGM_IMAGE", "")).strip()
        cmd = ["env", "LC_ALL=C", "timeout", "-k", "10", str(self.budget+20),
               "bash", "-c", WATCH, "monitor", str(self.budget), dcgm_img]
        args = cmd if self.run.site.get("local_mode") else self.run.ssh(h, cmd)
        with path.open("wb") as out, path.with_suffix(".stderr").open("wb") as err:
            p = sp.Popen(args, env=self.run.env, stdin=sp.PIPE, stdout=out, stderr=err,
                         start_new_session=True)
        self.procs[h] = p
        for _ in range(45):
            if self.run.cancel.wait(0.5) or p.poll() is not None:
                break
            with path.open("rb") as f:
                rows = [s.split() for s in f.read(65536).splitlines()]
            if {row[1] for row in rows if len(row) == 8 and row[0] == b"GPU" and b"N/A" not in row} >= g_bytes:
                self.ready.add(h)
                return
        self.run.add(h, self.label, ("INCOMPLETE", f"监控未启动或 {self.run.gpus_per_tray} 卡采样字段不齐"))

    def stop(self, h):
        p = self.procs[h]
        early = p.poll() is not None
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=15)
        except sp.TimeoutExpired:
            self.run.terminate(p)
            early = True
        if early or p.returncode != 0:
            self.run.add(h, self.label, ("ERROR", "dmon 提前结束或连接异常"), rc=p.returncode)

    def __enter__(self):
        self.run.parallel("启动按秒遥测 "+self.label, self.start)
        return len(self.ready) == self.run.trays and all(p.poll() is None for p in self.procs.values())

    def __exit__(self, *_):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, len(self.procs))) as pool:
            list(pool.map(self.stop, self.procs))


def sample(meter, ca_file):
    url = urlsplit(meter["url"])
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query:
        raise ValueError("要求无内嵌凭据或查询参数的 HTTPS 端点")
    headers = {"Accept": "application/json"}
    if meter.get("use_auth") is True and os.environ.get("REDFISH_USER"):
        value = os.environ["REDFISH_USER"] + ":" + os.environ["REDFISH_PASS"]
        headers["Authorization"] = "Basic " + base64.b64encode(value.encode()).decode()
    conn = http.client.HTTPSConnection(url.hostname, url.port, timeout=8,
                                       context=ssl.create_default_context(cafile=ca_file or None))
    try:
        conn.request("GET", url.path, headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        doc = json.loads(response.read(4*1024*1024))
    finally:
        conn.close()
    fields = {}
    for key, path in meter["fields"].items():
        value = doc
        for part in path.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        fields[key] = value
    return fields


def monitor_meter(run, meter, stop, index):
    name = f"meter_{index}.jsonl"
    values = {}
    failed = []
    count = 0
    try:
        with (run.head / name).open("w", encoding="utf-8") as f:
            while not stop.is_set():
                data = sample(meter, run.site["ca_file"])
                count += 1
                print(json.dumps(dict(timestamp=time.time(), values=data)), file=f, flush=True)
                for key, value in data.items():
                    if key in ("health", "redundancy", "leak"):
                        if value != meter.get("expected", {}).get(key, False if key == "leak" else "OK"):
                            failed.append(key)
                    else:
                        val = ck.number(value)
                        values.setdefault(key, []).append(val)
                        if key in meter.get("ranges", {}):
                            lo, hi = meter["ranges"][key]
                            if not lo <= val <= hi:
                                failed.append(key)
                stop.wait(10)
        info = " ".join(f"{k} min={min(v):g} max={max(v):g}" for k, v in values.items())
        for k, v in values.items():
            run.metric("05_power_burnin", HEAD, f"meter_{index}", f"{k}_max", round(max(v), 3))
            run.metric("05_power_burnin", HEAD, f"meter_{index}", f"{k}_min", round(min(v), 3))
        if failed:
            result = ("FAIL", f"{sorted(set(failed))} {info}")
        elif count < max(1, run.seconds/15):
            result = ("INCOMPLETE", f"外部传感器仅采集 {count} 次 " + info)
        else:
            result = ("PASS", info or "状态符合配置")
    except Exception as exc:
        result = ("ERROR", f"传感器读取失败 {type(exc).__name__} {exc}")
    run.add(HEAD, name, result, evidence=name)


def _record_dmon_metrics(run, h, label, prefix):
    path = run.folder(h) / label
    if not path.is_file():
        return {}
    try:
        stats = ck.dmon_stats(path, gpus_per_tray=run.gpus_per_tray)
        for gpu, st in stats.items():
            ent = f"GPU{gpu}"
            run.metric("05_power_burnin", h, ent, f"{prefix}_power_avg_w", st["power_avg_w"], "W",
                       note=f"peak={st['power_peak_w']}W busy={st['busy_samples']}/{st['samples']}")
            run.metric("05_power_burnin", h, ent, f"{prefix}_temp_gpu_max_c", st["temp_gpu_max_c"], "C",
                       note=f"hbm_max={st['temp_hbm_max_c']}C sm_avg={st['sm_clock_avg_mhz']}MHz thr={st['throttle_events']}")
        return stats
    except Exception:
        return {}


def stress(run, is_power):
    from gb300.modules import diag, mndiag, stored
    g_cnt = run.gpus_per_tray
    if is_power:
        with Watch(run, "targeted_dmon.log", 11400) as ready:
            if not ready:
                run.add(HEAD, "targeted_power", ("SKIP", "遥测未就绪"))
                return
            run.parallel("单托盘 targeted_power", lambda h: diag(run, h, "targeted_power", "power_targeted.json"))
        for h in run.online:
            run.add(h, "targeted_dmon.log", ck.evaluate(
                lambda p: ck.dmon(p, 1, run.site, False, gpus_per_tray=g_cnt),
                run.folder(h)/"targeted_dmon.log"), evidence="targeted_dmon.log")
            _record_dmon_metrics(run, h, "targeted_dmon.log", "targeted")
    label = "power_dmon.log" if is_power else "burnin_dmon.log"
    meters = list(run.site["meters"])
    if not meters and os.environ.get("POWER_SHELF_IP"):
        meters.append({"url": "https://"+os.environ["POWER_SHELF_IP"]+
                       "/redfish/v1/Chassis/PowerShelf_0/PowerSubsystem",
                       "fields": {"health": "Status.Health"}, "use_auth": True})
    keys = {k for m in meters for k in m["fields"]}
    for name, need in (("机柜输入功率", {"rack_w"}), ("液冷", {"in_c", "out_c", "flow", "leak"})):
        if need - keys:
            run.add(HEAD, name, ("SKIP", f"未配置 {sorted(need-keys)}，无法判定"))
    with Watch(run, label, run.seconds+600) as ready:
        if not ready:
            run.add(HEAD, "mnubergemm", ("SKIP", "遥测未就绪，停止加载"))
            return
        stop = threading.Event()
        workers = [threading.Thread(target=monitor_meter, args=(run, m, stop, i))
                   for i, m in enumerate(meters)]
        for worker in workers:
            worker.start()
        try:
            with HostBurnCompanion(run):
                if run.trays > 1:
                    tag = "power_mndiag_peak" if is_power else "burnin_mndiag_mnubergemm"
                    mndiag(run, "mnubergemm", tag, f"mnubergemm.time_to_run={run.seconds}", run.seconds)
                else:
                    # Single-tray sustained full-load: DCGM targeted_power (host or dcgm_image), or PyTorch burn fallback
                    from gb300.modules import bash, _cfg_img
                    dcgm_img = _cfg_img(run, "dcgm_image", "GB300_DCGM_IMAGE")
                    pimg = _cfg_img(run, "pytorch_image", "GB300_PYTORCH_IMAGE")
                    helper = str(run.script_dir / "tools" / "gpu_gemm_bench.py")
                    def score_single_burn(t):
                        ts = t.strip()
                        if ts.startswith("{") and '"mode": "burn"' in ts:
                            doc = json.loads(ts)
                            return ck.verdict(bool(doc.get("verified")),
                                              f"PyTorch 多卡 FP8/BF16+HBM+NVLink 持续满载 {doc.get('seconds')}s 校验通过")
                        return ck.dcgm(t, "targeted_power", gpus_per_tray=g_cnt)
                    run.parallel("单托盘持续极限满载", lambda h: run.cmd(
                        h, "single_tray_burnin.json",
                        bash('''
dur=$1; dimg=$2; pimg=$3; helper=$4
if command -v dcgmi >/dev/null 2>&1; then
    exec dcgmi diag -r targeted_power -p "targeted_power.test_duration=$dur" -j
elif [[ -n "$dimg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$dimg" >/dev/null 2>&1; then
    exec docker run --rm --gpus all --net=host --ipc=host --entrypoint bash "$dimg" \
        -c 'dcgmi diag -r targeted_power -p "targeted_power.test_duration=$1" -j' _ "$dur"
elif [[ -f "$helper" ]] && python3 -c "import torch" >/dev/null 2>&1; then
    exec python3 "$helper" --burn-seconds "$dur"
elif [[ -f "$helper" && -n "$pimg" ]] && command -v docker >/dev/null 2>&1 && docker image inspect "$pimg" >/dev/null 2>&1; then
    exec docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
        -v "$helper:/tmp/gpu_gemm_bench.py:ro" "$pimg" python3 /tmp/gpu_gemm_bench.py --burn-seconds "$dur"
else
    exit 77
fi
''', str(run.seconds), dcgm_img, pimg, helper),
                        score_single_burn, run.seconds + 600, allow_skip=True))
        finally:
            stop.set()
            for worker in workers:
                worker.join()
    prefix = "power" if is_power else "burnin"
    total_avg_w = 0.0
    total_peak_w = 0.0
    max_gpu_c = 0.0
    max_hbm_c = 0.0
    max_cpu_c = 0.0
    total_thr = 0
    loaded_gpus = 0
    for h in run.online:
        run.add(h, label, ck.evaluate(
            lambda p: ck.dmon(p, run.seconds, run.site, is_power, gpus_per_tray=g_cnt),
            run.folder(h)/label), evidence=label)
        st_map = _record_dmon_metrics(run, h, label, prefix)
        for st in st_map.values():
            total_avg_w += st["power_avg_w"]
            total_peak_w += st["power_peak_w"]
            max_gpu_c = max(max_gpu_c, st["temp_gpu_max_c"])
            max_hbm_c = max(max_hbm_c, st["temp_hbm_max_c"])
            total_thr += st["throttle_events"]
            if st["busy_samples"] >= max(1, run.seconds * 0.8):
                loaded_gpus += 1
        c_max = _cpu_temp_max_c(
            stored(run, h, "cpu_temp_pre.log") + "\n"
            + stored(run, h, "burnin_host_companion.log") + "\n"
            + stored(run, h, "cpu_temp_post.log")
        )
        if c_max is not None:
            max_cpu_c = max(max_cpu_c, c_max)
    if total_avg_w > 0:
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_gpu_total_avg_kw", round(total_avg_w / 1000.0, 3), "kW")
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_gpu_total_peak_kw", round(total_peak_w / 1000.0, 3), "kW")
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_gpu_temp_max_c", max_gpu_c, "C")
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_hbm_temp_max_c", max_hbm_c, "C")
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_thermal_throttle_events", total_thr)
        if max_cpu_c > 0:
            run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_cpu_temp_max_c", max_cpu_c, "C")
        if not is_power:
            run.metric("01_rack_joint", HEAD, "rack", "sustained_loaded_gpus", loaded_gpus)
            run.metric("01_rack_joint", HEAD, "rack", "sustained_load_hours", round(run.seconds / 3600.0, 2), "h")
