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


CPU_TEMP = r'''
found=0
for z in /sys/class/thermal/thermal_zone*; do
    [[ -r "$z/temp" ]] || continue
    t=$(cat "$z/temp" 2>/dev/null || continue)
    ty=$(cat "$z/type" 2>/dev/null || echo "zone")
    [[ "$ty" =~ cpu|CPU|soc_thermal|grace ]] || continue
    [[ "$t" =~ ^[0-9]+$ ]] && awk -v n="$ty" -v v="$t" 'BEGIN{printf "%s temp_c=%.1f\n", n, v/1000.0}' && found=1
done
for f in /sys/class/hwmon/hwmon*/temp*_input; do
    [[ -r "$f" ]] || continue
    t=$(cat "$f" 2>/dev/null || continue)
    lbl=$(cat "${f%_input}_label" 2>/dev/null || basename "$f")
    sensor=$(cat "$(dirname "$f")/name" 2>/dev/null || true)
    [[ "$sensor $lbl" =~ coretemp|k10temp|cpu|CPU|grace|Package|Core ]] || continue
    [[ "$t" =~ ^[0-9]+$ ]] && awk -v n="$lbl" -v v="$t" 'BEGIN{printf "%s temp_c=%.1f\n", n, v/1000.0}' && found=1
done
(( found == 1 )) || echo "NO_THERMAL_SYSFS"
'''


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
    cpu_t = run.cmd(h, f"cpu_temp_{phase}.log", bash(CPU_TEMP),
                    lambda t: ck.verdict(0 < (_cpu_temp_max_c(t) or 0) <= run.site["sensor_max_c"]["cpu"],
                                         "CPU 传感器缺失或温度超限"))
    max_c = _cpu_temp_max_c(cpu_t)
    if max_c is not None:
        run.metric("05_power_burnin", h, "cpu", f"cpu_temp_{phase}_max_c", max_c, "C")
        if max_c > run.site["sensor_max_c"]["cpu"]:
            run.trip("cpu_thermal", f"{h} CPU 温度超限 {max_c} °C")

    check_sdr(run, h, phase)


def check_sdr(run, h, phase):
    def sensors(t):
        rows = [s.split("|") for s in t.splitlines() if s.count("|") >= 4]
        alerts = [r[0].strip() for r in rows if r[2].strip().lower() in
                  ("cr", "nr", "nc", "lnc", "lcr", "lnr", "unc", "ucr", "unr")]
        if alerts:
            run.trip("bmc_alarm", f"{h} BMC 传感器告警 {alerts}")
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
    docker run --pull=never --rm --name "$he_cid" --gpus all --net=host --ipc=host --entrypoint bash "$dcgm_img" -c '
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

# Foreground jobs are supervised separately. No redirected fio errors or
# fire-and-forget loads. Every job must validate and finish its own budget.
class HostBurnCompanion:
    def __init__(self, run):
        self.run = run
        self.jobs = []
        self.pool = None
        self.stop_temp = threading.Event()

    def job(self, h, label, command, check):
        run = self.run
        def invoke():
            run.cmd(h, label, command, check, self.duration + 90, supervised=True)
            row = next((r for r in run.records if r["host"] == h and r["item"] == label), None)
            if not run.cancel.is_set() and not run.load_failed.is_set() and (not row or row["status"] != "PASS"):
                run.abort_load("host_load", f"{h} {label} 失败，已请求停止本轮联合负载")
        self.jobs.append(self.pool.submit(invoke))

    def start(self, h):
        from gb300.modules import bash
        from gb300 import disks
        run = self.run
        def cpu_check(t):
            rows = dict(re.findall(r"\]\s+(cpu|vm)\s+\d+\s+([\d.]+)", t))
            ok = ("successful run completed" in t and "unsuccessful" not in t and
                  not re.search(r"(failed|skipped|metrics untrustworthy):\s*[1-9]", t)
                  and all(float(rows[k]) >= self.duration - 1 for k in ("cpu", "vm")))
            return ck.verdict(ok, f"CPU/VM 实耗 {rows}")
        def disk_check(t):
            job = json.loads(t)["jobs"][0]
            return ck.verdict(not job["error"] and job["read"]["io_bytes"] > 0 and
                              job["read"]["runtime"] >= (self.duration - 1) * 1000, "持续只读 fio")
        for d in disks.targets(run.site):
            self.job(h, f"burn_{d['slot']}.json", bash(disks.BURN, d["path"], d["device"],
                                                      d["slot"], str(self.duration)), disk_check)
        self.job(h, "burn_cpu_vm.log", ["stress-ng", "--cpu", "120",
                 "--cpu-method", "matrixprod", "--vm", "16", "--vm-bytes", "75%", "--vm-keep",
                 "--vm-method", "gray", "--verify", "--metrics-brief", "--stdout",
                 "--timeout", f"{self.duration}s"], cpu_check)

    def temperatures(self):
        from gb300.modules import bash
        run = self.run
        def read(h):
            cmd = run.ssh(h, bash(CPU_TEMP))
            try:
                raw = sp.check_output(cmd, env=run.env, timeout=8, text=True, stderr=sp.STDOUT)
                value = _cpu_temp_max_c(raw)
                with (run.folder(h)/"burnin_host_companion.log").open("a", encoding="utf-8") as f:
                    print(time.time(), raw, file=f)
                if value is None or value > run.site["sensor_max_c"]["cpu"]:
                    raise ValueError(f"CPU 温度缺失或超限 {value}")
            except (sp.SubprocessError, OSError, ValueError) as exc:
                run.trip("cpu_thermal", f"{h} {exc}")
        while not self.stop_temp.is_set() and not run.cancel.is_set():
            run.parallel("负载期 CPU 温度", read)
            self.stop_temp.wait(10)

    def __enter__(self):
        from concurrent.futures import ThreadPoolExecutor
        run = self.run
        self.duration = run.seconds + 120
        self.pool = ThreadPoolExecutor(max_workers=4*run.trays)
        self.temp_thread = threading.Thread(target=self.temperatures)
        self.temp_thread.start()
        run.parallel("启动并核验 CPU/VM/逐盘只读负载", self.start)
        if any(r["item"].startswith("启动并核验") and r["status"] == "ERROR" for r in run.records):
            run.abort_load("host_load", "启动失败")
        return self

    def __exit__(self, kind, *_):
        if self.pool:
            if kind:
                self.run.load_failed.set()
            self.pool.shutdown(wait=True)
            self.stop_temp.set()
            self.temp_thread.join()
            for future in self.jobs:
                future.result()


def capture_frames(run, h, stream, path):
    """Timestamp complete frames at the controller, on one monotonic clock."""
    # A single power transient can occur at a collective boundary. Require
    # every GPU to sustain the same power target over a short moving window.
    from collections import deque
    power_window = [deque(maxlen=10) for _ in range(run.gpus_per_tray)]
    quality = [dict(busy=0, met=0, low=0, longest=0, minimum=None) for _ in power_window]
    frame = {}
    expected = set(range(run.gpus_per_tray))
    ceilings = run.site["sensor_max_c"]
    try:
        with path.open("wb") as out, path.with_suffix(".frames").open("w", encoding="utf-8") as frames:
            for line in stream:
                out.write(line)
                parts = line.decode(errors="replace").split()
                if len(parts) < 2 or parts[0] != "GPU" or not parts[1].isdigit():
                    continue
                g = int(parts[1])
                if g in frame or len(parts) != 8 or "N/A" in parts:
                    frame.clear()
                    print(time.monotonic(), 0, 0, file=frames, flush=True)
                    if len(parts) != 8 or "N/A" in parts:
                        continue
                hbm, gpu, watts, util = map(ck.number, parts[2:6])
                if gpu > ceilings["gpu"] or hbm > ceilings["hbm"] or int(parts[7], 0) & 0xE8:
                    run.trip("thermal_trip", f"{h}/GPU{g} 核心 {gpu} HBM {hbm} 限频 {parts[7]}")
                if not (0 < gpu and 0 < hbm and 0 <= util <= 100 and watts > 0):
                    raise ValueError("温度、功耗或利用率读数无效")
                window = power_window[g]
                window.append(watts)
                avg = sum(window) / len(window)
                active = util >= 80 and avg >= run.site["gpu_min_w"]
                q = quality[g]
                if util >= 80:
                    q["busy"] += 1
                    q["met"] += int(watts >= run.site["gpu_min_w"])
                    q["low"] = 0 if active else q["low"] + 1
                    q["longest"] = max(q["low"], q["longest"])
                    if len(window) == 10:
                        q["minimum"] = min(avg, q["minimum"] or avg)
                else:
                    q["low"] = 0
                frame[g] = (int(active), watts)
                if set(frame) == expected:
                    print(time.monotonic(), sum(a for a, _ in frame.values()),
                          sum(b for _, b in frame.values()), file=frames, flush=True)
                    out.flush()
                    frame.clear()
    except Exception as exc:
        run.trip("dmon_capture", f"{h} {exc}")
    finally:
        stream.close()
    for g, q in enumerate(quality):
        if q["busy"] and q["minimum"] is not None:
            run.metric("05_power_burnin", h, f"GPU{g}", f"{path.stem}_power_met_pct",
                       round(100 * q["met"] / q["busy"], 4), "%",
                       note=f"min_10_samples={q['minimum']:.1f}W longest_below={q['longest']} samples")


def synchronized_window(files, count, start, end, max_age=1.75):
    """Merge bounded-skew frame streams. A stale tray or one idle GPU breaks the run."""
    import heapq
    def events(h, path):
        with path.open(encoding="utf-8") as f:
            prev = None
            for line in f:
                ts, busy, watts = line.split()
                t = float(ts)
                if start <= t <= end:
                    # Bursts after SSH buffering do not establish 1 Hz coverage.
                    yield t, h, int(busy) if prev is None or t-prev >= 0.45 else 0, float(watts)
                    prev = t
    recent = {}
    since = None
    best, peak, energy, elapsed = 0., 0., 0., 0.
    prev_t, prev_w = None, 0.
    minimum = count
    for t, h, busy, watts in heapq.merge(*(events(h, p) for h, p in files.items())):
        if h in recent and t - recent[h][0] > max_age:
            since = None
            minimum = 0
        recent[h] = (t, busy, watts)
        if len(recent) != len(files):
            continue
        fresh = all(t - row[0] <= max_age for row in recent.values())
        active = sum(row[1] for row in recent.values()) if fresh else 0
        total = sum(row[2] for row in recent.values())
        if active < count:
            since = None
            prev_t = None
            minimum = min(minimum, active)
            continue
        peak = max(peak, total)
        if since is None:
            since = t
        elif prev_t is not None:
            energy += prev_w*(t-prev_t)
            elapsed += t-prev_t
        best = max(best, t-since)
        prev_w, prev_t = total, t
    return best, minimum if best else 0, peak, energy / elapsed if elapsed else 0.


class Watch:
    def __init__(self, run, label, budget):
        self.run, self.label, self.budget = run, label, budget
        self.procs = {}
        self.ready = set()
        self.readers = {}
        self.finished = threading.Event()

    def start(self, h):
        path = self.run.folder(h) / self.label
        g_bytes = {str(g).encode() for g in range(self.run.gpus_per_tray)}
        dcgm_img = (self.run.site.get("dcgm_image") or os.environ.get("GB300_DCGM_IMAGE", "")).strip()
        cmd = ["env", "LC_ALL=C", "timeout", "-k", "10", str(self.budget+20),
               "bash", "-c", WATCH, "monitor", str(self.budget), dcgm_img]
        args = self.run.ssh(h, cmd)
        with path.with_suffix(".stderr").open("wb") as err:
            p = sp.Popen(args, env=self.run.env, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err,
                         start_new_session=True)
        self.procs[h] = p
        self.readers[h] = threading.Thread(target=capture_frames, args=(self.run, h, p.stdout, path))
        self.readers[h].start()
        for _ in range(45):
            if self.run.cancel.wait(0.5) or p.poll() is not None:
                break
            if not path.is_file():
                continue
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
        self.readers[h].join(timeout=15)
        if early or p.returncode != 0 or self.readers[h].is_alive():
            self.run.add(h, self.label, ("ERROR", "dmon 提前结束或连接异常"), rc=p.returncode)

    def guard(self):
        while not self.finished.wait(1) and not self.run.cancel.is_set():
            for h, proc in self.procs.items():
                path = (self.run.folder(h) / self.label).with_suffix(".frames")
                if (proc.poll() is not None or not self.readers[h].is_alive() or not path.is_file() or
                        time.time() - path.stat().st_mtime > 8):
                    self.run.trip("dmon_stale", f"{h} 遥测退出或超过 8 秒无完整样本")
                    return

    def __enter__(self):
        self.run.parallel("启动按秒遥测 "+self.label, self.start)
        self.guard_thread = threading.Thread(target=self.guard)
        self.guard_thread.start()
        return len(self.ready) == self.run.trays and all(p.poll() is None for p in self.procs.values())

    def __exit__(self, *_):
        self.finished.set()
        self.guard_thread.join()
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
        for part in (path.split(".") if path else []):
            value = value[int(part)] if isinstance(value, list) else value[part]
        fields[key] = value
    return fields


def meter_faults(meter, data):
    if set(data) != set(meter["fields"]):
        raise ValueError("返回字段不齐")
    failed = []
    for key, value in data.items():
        if key in ("health", "redundancy", "leak"):
            expected = meter.get("expected", {}).get(key, False if key == "leak" else "OK")
            if value != expected:
                failed.append(key)
        elif key in meter.get("ranges", {}):
            lo, hi = meter["ranges"][key]
            if not lo <= ck.number(value) <= hi:
                failed.append(key)
    return failed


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
                failed = meter_faults(meter, data)
                for key, value in data.items():
                    if key not in ("health", "redundancy", "leak"):
                        values.setdefault(key, []).append(ck.number(value))
                if failed:
                    run.trip("meter_trip", f"仪表 {index} 越界 {sorted(set(failed))}")
                print(json.dumps(dict(timestamp=time.time(), values=data)), file=f, flush=True)
                if failed:
                    break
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
        run.trip("meter_fault", f"仪表 {index} 失联或证据无效")
    if result[0] == "PASS" and "leak" in meter.get("fields", {}):
        run.metric("05_power_burnin", HEAD, "rack", "leak_events", 0)
    run.add(HEAD, name, result, evidence=name)


def _record_dmon_metrics(run, h, label, prefix):
    path = run.folder(h) / label
    if not path.is_file():
        return {}
    try:
        stats = ck.dmon_stats(path, gpus_per_tray=run.gpus_per_tray)
        for gpu, st in stats.items():
            if not st["samples"] or not st["busy_samples"]:
                continue
            ent = f"GPU{gpu}"
            run.metric("05_power_burnin", h, ent, f"{prefix}_power_avg_w", st["power_avg_w"], "W",
                       note=f"peak={st['power_peak_w']}W busy={st['busy_samples']}/{st['samples']}")
            run.metric("05_power_burnin", h, ent, f"{prefix}_temp_gpu_max_c", st["temp_gpu_max_c"], "C",
                       note=f"hbm_max={st['temp_hbm_max_c']}C sm_avg={st['sm_clock_avg_mhz']}MHz thr={st['throttle_events']}")
        return stats
    except Exception:
        return {}


def meter_requirements(site):
    fields = [k for m in site["meters"] for k in m["fields"]]
    need = {"rack_w", "in_c", "out_c", "flow", "dp", "leak", "health", "redundancy"}
    missing = need - set(fields)
    for key in ("rack_w", "in_c", "out_c", "flow", "dp"):
        if fields.count(key) != 1 or not any(key in m["fields"] and key in m.get("ranges", {})
                                             for m in site["meters"]):
            missing.add(f"{key} 唯一且含 ranges")
    return sorted(missing)


def stress(run, is_power):
    from gb300 import disks
    missing = meter_requirements(run.site)
    before = run.baseline
    from gb300.modules import stored
    if (before.get("status") != "PASS" or before.get("scope") != "rack"
            or before["site"].get("rack_id") != run.site["rack_id"] or not run.site["rack_id"]
            or list(before["trays"]) != run.hosts or any(
                before["snapshot"][h]["boot"] != stored(run, h, "boot_pre.log").strip() or
                before["snapshot"][h]["uuids"] != sorted(row[1] for row in csv.reader(
                    stored(run, h, "inventory.csv").splitlines(), skipinitialspace=True) if len(row) >= 2)
                for h in run.hosts)):
        missing.append("同会话、同柜、相同启动 ID 和 GPU UUID 的已通过 00 基线")
    try:
        disks.targets(run.site)
    except (ValueError, TypeError, KeyError) as exc:
        missing.append(str(exc))
    if missing:
        run.add(HEAD, "load_gate", ("INCOMPLETE", f"未启动，缺少仪表或联合负载配置 {missing}"))
        run.add(HEAD, "rack_burn", ("SKIP", "缺少前置条件 " + "、".join(missing)))
        return
    if run.status() != "PASS":
        run.add(HEAD, "rack_burn", ("SKIP", run.blocker() or "负载前检查未通过"))
        return
    stop = threading.Event()
    workers = [threading.Thread(target=monitor_meter, args=(run, m, stop, i))
               for i, m in enumerate(run.site["meters"])]
    for worker in workers:
        worker.start()
    try:
        for _ in range(150):
            if run.cancel.wait(0.1):
                return
            if all((run.head / f"meter_{i}.jsonl").exists() and
                   (run.head / f"meter_{i}.jsonl").stat().st_size for i in range(len(workers))):
                break
        else:
            run.trip("meter_timeout", "未获得全部现场仪表首样")
            return
        _stress(run, is_power)
    finally:
        stop.set()
        for worker in workers:
            worker.join()


def sustained_gpu(run, h, probe=False):
    from gb300.modules import bash, _cfg_img
    node = run.hosts.index(h)
    helper = str(run.script_dir / "tools" / "gpu_gemm_bench.py")
    image = _cfg_img(run, "pytorch_image", "GB300_PYTORCH_IMAGE")
    def check(text):
        found = re.findall(r"(?m)^RACK_GPU (\d+) (GPU-\S+)$", text)
        if (len(found) != 4 or {int(i) for i, _ in found} != set(range(node*4, node*4+4))
                or sorted(uid for _, uid in found) != run.snapshot[h]["uuids"]):
            return "INCOMPLETE", f"{h} 分布式 GPU UUID 或 rank 不匹配"
        if probe:
            return ck.verdict(text.splitlines().count("PROBE_OK") == 1, "72 卡 AllReduce 启动验证")
        summaries = [line for line in text.splitlines() if line.startswith("RACK_BURN ")]
        if any(re.search(r"\bwrong=[1-9]", line) for line in summaries):
            return "FAIL", "联合负载数值校验失败"
        if len(summaries) != 1:
            return "INCOMPLETE", "联合负载摘要缺失或重复"
        match = re.fullmatch(r"RACK_BURN node=(\d+) ranks=72 rounds=(\d+) seconds=([\d.]+) wrong=0", summaries[0])
        if not match or int(match[1]) != node or not int(match[2]) or float(match[3]) < run.seconds:
            return "INCOMPLETE", "缺少完整的 72 卡带载校验"
        run.metric("05_power_burnin", h, "tray", "verified_collectives", int(match[2]))
        return "PASS", match[0]
    workload = ["--check-ranks"] if probe else ["--burn-seconds", str(run.seconds + 30),
                                               "--m", str(run.site["gemm_mnk"])]
    start = len(run.records)
    run.cmd(h, "torch_probe.log" if probe else "rack_burn.log", bash(r'''
img=$1; helper=$2; channel=$3; shift 3
export OMP_NUM_THREADS=1 NCCL_MNNVL_ENABLE=1
if [[ -n "$img" ]]; then
    exec docker run --pull=never --rm --init --gpus all --network host --ipc=host \
        --ulimit memlock=-1 -e OMP_NUM_THREADS -e NCCL_MNNVL_ENABLE -e NVIDIA_IMEX_CHANNELS="$channel" \
        -v "$helper:$helper:ro" --entrypoint python3 "$img" "$@"
fi
exec python3 "$@"
''', image, helper, str(run.site["imex_channel"]), "-m", "torch.distributed.run",
          "--nnodes=18", "--nproc-per-node=4", f"--node-rank={node}", f"--master-addr={run.hosts[0]}",
          "--master-port=29500", helper, *workload), check, 240 if probe else run.seconds + 240, supervised=True)
    if not run.cancel.is_set() and not run.load_failed.is_set() and (reason := run.blocker(start, h)):
        run.abort_load("torch_probe" if probe else "rack_burn", f"联合任务停止，{reason}")


def _stress(run, is_power):
    from gb300.modules import diag, mndiag, stored
    g_cnt = run.gpus_per_tray
    if is_power:
        with Watch(run, "targeted_dmon.log", 11400) as ready:
            if not ready:
                run.add(HEAD, "targeted_power、power_pulse、rack_burn", ("SKIP", "遥测未就绪"))
                return
            run.parallel("各托盘 targeted_power", lambda h: diag(run, h, "targeted_power", "power_targeted.json"))
            if run.status() == "PASS":
                mndiag(run, "mnubergemm", "power_pulse", "mnubergemm.time_to_run=120", 120)
            else:
                run.add(HEAD, "power_pulse", ("SKIP", "功率诊断未通过 " + run.blocker()))
        for h in run.online:
            run.add(h, "targeted_dmon.log", ck.evaluate(
                lambda p: ck.dmon(p, 1, run.site, False, gpus_per_tray=g_cnt),
                run.folder(h)/"targeted_dmon.log"), evidence="targeted_dmon.log")
            _record_dmon_metrics(run, h, "targeted_dmon.log", "targeted")
    label = "power_dmon.log" if is_power else "burnin_dmon.log"
    if run.status() != "PASS":
        run.add(HEAD, "rack_burn", ("SKIP", "功率或监测前置检查未通过 " + run.blocker()))
        return
    start = end = 0
    with Watch(run, label, run.seconds+600) as ready:
        if not ready:
            run.add(HEAD, "rack_burn", ("SKIP", "遥测未就绪，停止加载"))
            return
        with HostBurnCompanion(run) as companion:
            start = time.monotonic()
            run.parallel("72 卡固定负载 FP8/BF16 GEMM 和带校验的 AllReduce", lambda h: sustained_gpu(run, h))
            end = time.monotonic()
            if not run.cancel.is_set() and (len(companion.jobs) != 4 * run.trays or any(j.done() for j in companion.jobs)):
                run.abort_load("host_load", "CPU/VM 和逐盘联合任务未覆盖整个 GPU 负载")
    required = run.site["power_min_seconds" if is_power else "burnin_min_seconds"]
    run.add(HEAD, "duration", ("PASS" if run.seconds >= required else "INCOMPLETE",
                              f"请求 {run.seconds} 秒，要求至少 {required} 秒"))
    prefix = "power" if is_power else "burnin"
    max_gpu_c = 0.0
    max_hbm_c = 0.0
    max_cpu_c = 0.0
    total_thr = 0
    complete = True
    for h in run.online:
        run.add(h, label, ck.evaluate(
            lambda p: ck.dmon(p, run.seconds, run.site, True, gpus_per_tray=g_cnt),
            run.folder(h)/label), evidence=label)
        st_map = _record_dmon_metrics(run, h, label, prefix)
        complete &= len(st_map) == g_cnt and all(st["samples"] and st["busy_samples"] for st in st_map.values())
        for st in st_map.values():
            max_gpu_c = max(max_gpu_c, st["temp_gpu_max_c"])
            max_hbm_c = max(max_hbm_c, st["temp_hbm_max_c"])
            total_thr += st["throttle_events"]
        c_max = _cpu_temp_max_c(
            stored(run, h, "cpu_temp_pre.log") + "\n"
            + stored(run, h, "burnin_host_companion.log") + "\n"
            + stored(run, h, "cpu_temp_post.log")
        )
        if c_max is not None:
            max_cpu_c = max(max_cpu_c, c_max)
    files = {h: (run.folder(h)/label).with_suffix(".frames") for h in run.online}
    if not all(path.is_file() for path in files.values()) or not files:
        run.add(HEAD, "synchronized_load", ("INCOMPLETE", "缺少同步采样时间戳"))
        return
    seconds, _, total_peak_w, total_avg_w = synchronized_window(files, run.total_gpus, start, end)
    loaded_gpus = run.total_gpus if seconds >= run.seconds else 0
    run.add(HEAD, "synchronized_load", ("PASS" if seconds >= run.seconds else "INCOMPLETE",
                                      f"整柜持续满载 {seconds:.3f}/{run.seconds}s"))
    if not is_power and seconds >= run.seconds and run.status() == "PASS":
        rounds = [m["value"] for m in run.metrics if m["name"] == "verified_collectives"]
        if len(rounds) == run.trays and len(set(rounds)) == 1:
            run.metric("05_power_burnin", HEAD, "rack", "sustained_collective_errors", 0)
        else:
            run.add(HEAD, "collectives", ("INCOMPLETE", "托盘通信校验轮次不一致"))
    if complete and total_avg_w > 0 and len(run.online) == run.trays and max_hbm_c > 0 and max_gpu_c > 0:
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_gpu_total_avg_kw", round(total_avg_w / 1000.0, 3), "kW")
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_gpu_total_peak_kw", round(total_peak_w / 1000.0, 3), "kW")
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_gpu_temp_max_c", max_gpu_c, "C")
        run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_hbm_temp_max_c", max_hbm_c, "C")
        if total_thr or all(any(r["host"] == h and r["item"] == label and r["status"] == "PASS"
                                for r in run.records) for h in run.online):
            run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_thermal_throttle_events", total_thr)
        if max_cpu_c > 0:
            run.metric("05_power_burnin", HEAD, "rack", f"{prefix}_cpu_temp_max_c", max_cpu_c, "C")
        if not is_power:
            run.metric("01_rack_joint", HEAD, "rack", "sustained_loaded_gpus", loaded_gpus)
            run.metric("01_rack_joint", HEAD, "rack", "sustained_load_hours", int(seconds) / 3600.0, "h")
