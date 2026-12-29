"""GB300 NVL72 head-node runner. Requires Python 3.10+, Bash and OpenSSH."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess as sp
import sys
from urllib.parse import urlsplit
import tarfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gb300 import checks as ck
from gb300 import modules
from gb300 import specs

HEAD = "mut_headnode"
MODULES = ("00_env", "01_gpu", "02_comm_nvlink", "03_power", "04_burnin_12h",
           "05_cpu", "06_memory", "07_storage", "08_network", "09_recovery")
DEFAULTS = {
    "trays": 18,
    "gpus_per_tray": 4,
    "nvlinks_per_gpu": 18,
    "cpu_sockets": 2,
    "cpu_cores": 144,
    "mem_min_gib": 840,
    "page_size": 65536,
    "gpu_min_mem_mib": 260000,
    "gpu_name_regex": r"\bG?B300\b",
    "min_driver_major": 580,
    "burnin_min_seconds": 43200,
    "power_min_seconds": 600,
    "gpu_min_w": 1300,
    "gpu_limit_w": 1400,
    "sut_gbs": 800,
    "mut_gbs": 650,
    "spread_percent": 3,
    "median_ratio_gpu": 0.95,
    "median_ratio_host": 0.90,
    "hpl_single_tray": True,
    "hpl_single_n": 294912,
    "hpl_single_nprow": 2,
    "hpl_single_npcol": 2,
    "hpl_n": 1327104,
    "hpl_nb": 2048,
    "hpl_type": "FP16",
    "hpl_extra_fp8": True,
    "hpl_nprow": 8,
    "hpl_npcol": 9,
    "nccl_max_size": "16G",
    "loom_seconds": 600,
    "pair_debug": False,
    "nccl_extra": [8, 64],
    "stress_seconds": 900,
    "stream_bin": "stream",
    "fio_dirs": [],
    "rdma_msg_size": 1048576,
    "scaleout_nccl": False,
    "network": [],
    "meters": [],
    "switches": [],
    "nmx_url": "",
    "cutlass_bin": "cutlass_profiler",
    "gemm_mnk": 16384,
    "gemm_rounds": 3,
    "kernels": {},
    "minima": {"bf16":1250,"fp8":2500,"fp4":6500,"hbm":2600,"fma":44,"local_triad":250000,"c2c":150,"hbm_stream":5.6},
    "rack_probe": "",
    "firmware": {},
    "rack_id": "",
    "power_modules": [],
    "manual_evidence": {},
    "sensor_max_c": {"gpu":85,"hbm":95,"cpu":95},
    "min_pair_ratio": 0.9,
    "network_aggregate_ratio": 0.9,
    "imex_channel": 0,
    "ca_file": "",
    "baseline": "",
    "cuda_samples_dir": "",
    "hpc_image": "",
    "pytorch_image": "",
    "dcgm_image": "",
    "tools_image": "",
}


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def parse_size_bytes(text):
    match = re.fullmatch(r"(\d+)\s*([KMGTP]?)", str(text).strip(), re.I)
    if not match:
        raise ValueError(f"无法解析数据大小 {text}")
    unit = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40, "P": 2**50}[match[2].upper()]
    val = int(match[1]) * unit
    if val <= 0:
        raise ValueError(f"数据大小必须为正 {text}")
    return val


# Preflight checks the entire file. A run disables only the invalid section.
SECTION_USERS = {"meters": ("03", "04"), "fio_dirs": ("00", "03", "04", "07", "09"),
                 "network": ("00", "08", "09")}


def validate_meters(site):
    for meter in site["meters"]:
        for k, bounds in meter.get("ranges", {}).items():
            if len(bounds) != 2 or ck.number(bounds[0]) >= ck.number(bounds[1]):
                raise ValueError(f"仪表安全区间无效 {k}")
        url = urlsplit(meter["url"])
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.query or url.fragment or not meter.get("fields")
                or set(meter) - {"url", "fields", "expected", "ranges", "use_auth"}):
            raise ValueError("请使用无凭据、无查询参数的 HTTPS 传感器地址，检查 fields")


def load_site(path, *, issues=None):
    import copy
    site = copy.deepcopy(DEFAULTS)
    default_paths = {REPO_ROOT / "configs" / "site.json", REPO_ROOT / "site.json"}
    if not path.exists() and path not in default_paths:
        raise ValueError(f"指定配置文件不存在 {path}")
    if path.exists():
        overrides = json.loads(path.read_text(encoding="utf-8-sig"))
        for key, value in overrides.items():
            if key not in site:
                raise ValueError(f"配置项未知 {key}")
            expected_type = type(site[key])
            if expected_type is float and type(value) in (int, float):
                value = float(value)
            elif type(value) is not expected_type:
                if issues is not None and key in SECTION_USERS:
                    issues[key] = "配置项应为数组"
                    continue
                raise ValueError(f"配置项类型不符 {key}")
            if type(value) is int and not (0 if key == "imex_channel" else 1) <= value <= 2147483647:
                raise ValueError(f"参数越界 {key}")
            if type(value) is float and not 0.0 < value <= 1.0:
                raise ValueError(f"比例参数越界 {key}")
            if key in ("minima", "sensor_max_c"):
                site[key].update(value)
            else:
                site[key] = value
    if (site["trays"], site["gpus_per_tray"], site["nvlinks_per_gpu"],
          site["cpu_sockets"], site["cpu_cores"]) != (18, 4, 18, 2, 144):
        raise ValueError("整柜验收限定 GB300 NVL72 18×4 卡、单卡 18 链路、双路 144 核")
    if (site["burnin_min_seconds"] < 43200 or site["power_min_seconds"] < 600
            or sorted(site["nccl_extra"]) != [8, 64] or parse_size_bytes(site["nccl_max_size"]) < 2**34):
        raise ValueError("整柜需保留 600s 功耗、12h 长稳、8/64 卡和 16G NCCL 验收基线")
    if (site["gpu_name_regex"] != DEFAULTS["gpu_name_regex"] or
            site["gpu_min_mem_mib"] < DEFAULTS["gpu_min_mem_mib"] or site["page_size"] != 65536 or
            site["hpl_nprow"] * site["hpl_npcol"] != 72 or site["hpl_single_nprow"] * site["hpl_single_npcol"] != 4):
        raise ValueError("请核对 GB300 GPU、内存、页大小和 HPL 网格")
    for key in ("gpu", "hbm", "cpu"):
        site["sensor_max_c"][key] = ck.number(site["sensor_max_c"][key], positive=True)
    if site["rack_probe"] and not os.path.isabs(site["rack_probe"]):
        raise ValueError("rack_probe 必须是绝对路径")
    if site["hpl_type"] not in ("FP16", "FP8", "FP4"):
        raise ValueError("检查 hpl_type")
    if site["gemm_mnk"] < 16384 or site["gemm_rounds"] < 3:
        raise ValueError("稠密 GEMM 至少 16384³、三轮")
    if site["gpu_min_w"] > site["gpu_limit_w"]:
        raise ValueError("gpu_min_w 超出功率上限")
    parse_size_bytes(site["nccl_max_size"])
    for key, value in site["minima"].items():
        if key not in {"cpu", "fma", "triad", "bf16", "fp8", "fp4", "hbm",
                       "read", "write", "randread", "randwrite", "local_triad", "c2c", "hbm_stream"}:
            raise ValueError(f"未知下限 {key}")
        site["minima"][key] = ck.number(value, positive=True)
    if any(not isinstance(k, str) for k in site["switches"]):
        raise ValueError("switches 应为主机名或 IP")
    if site["nmx_url"]:
        nmx = urlsplit(site["nmx_url"])
        if nmx.scheme != "https" or not nmx.hostname or nmx.username is not None or nmx.query or nmx.fragment:
            raise ValueError("nmx_url 须为无内嵌凭据、无查询参数的 HTTPS 地址")
    from gb300 import disks, extras
    for key, check in (("meters", validate_meters), ("fio_dirs", disks.targets), ("network", extras.network_plan)):
        if not site[key]:
            continue
        try:
            check(site)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            if issues is None:
                raise
            issues[key] = str(exc)
            site[key] = []
    return site


def hosts_from(text, expected_trays=18):
    hosts = [s.strip() for s in text.splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", h) for h in hosts):
        raise ValueError("hosts.txt 每行只能有一个管理 IP 或主机名")
    if len(hosts) != expected_trays or len(set(h.lower() for h in hosts)) != expected_trays:
        raise ValueError(f"GB300 验收配置要求恰好 {expected_trays} 个不同计算托盘（含主控）")
    return hosts


def terminate(proc):
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=10)
    except sp.TimeoutExpired:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
    except ProcessLookupError:
        proc.wait()


# Keep the SSH stdin open while a remote burn job runs. EOF also covers a
# controller process crash. Only signal the process group created for this job.
OWNED_JOB = r'''
setsid "$@" </dev/null &
job=$!
stop_job() {
    kill -TERM -- "-$job" 2>/dev/null || true
    for _ in {1..20}; do kill -0 -- "-$job" 2>/dev/null || return; sleep .2; done
    kill -KILL -- "-$job" 2>/dev/null || true
}
trap 'stop_job; exit 130' TERM HUP INT
while kill -0 "$job" 2>/dev/null; do
    read -r -t 1 line
    rc=$?
    if (( rc <= 128 )); then stop_job; exit 130; fi
done
wait "$job"
'''


class Run:
    terminate = staticmethod(terminate)

    def __init__(self, module, seconds, hosts, site):
        self.module, self.seconds, self.hosts, self.site = module, seconds, hosts, site
        self.script_dir = REPO_ROOT
        self.user = os.environ["SSH_USER"]
        self.hpc = os.environ["HPC_BENCH_DIR"]
        self.dcgm = Path(os.environ["DCGM_LOG_DIR"])
        if not re.fullmatch(r"[a-zA-Z_][\w.-]*", self.user) or not self.hpc.startswith("/"):
            raise ValueError("请检查 SSH_USER / HPC_BENCH_DIR")
        self.started = stamp()
        now_dt = dt.datetime.now()
        run_ts = now_dt.strftime("%Y%m%d_%H%M%S")
        self.session_id = os.environ.get("SESSION_ID") or run_ts
        self.log_base = Path(os.environ["LOG_BASE"]).resolve()
        self.report = Path(os.environ["REPORT_DIR"]).resolve()
        self.session_dir = Path(
            os.environ.get("SESSION_DIR") or (self.report / f"session_{self.session_id}")
        ).resolve()
        prefix = specs.module_dir_prefix(module)
        candidate = f"{prefix}_{run_ts}"
        if (self.session_dir / candidate).exists() or (self.log_base / f"session_{self.session_id}" / candidate).exists():
            candidate = f"{prefix}_{run_ts}_{now_dt.strftime('%f')}"
        self.name = candidate
        self.root = self.log_base / f"session_{self.session_id}" / self.name
        self.module_report = self.session_dir / self.name
        self.head = self.root / HEAD
        self.hostfile = self.root / "hosts.txt"
        self.online = []
        self.records = []
        self.metrics = []
        self.snapshot = {}
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.load_failed = threading.Event()
        self.env = {k: v for k, v in os.environ.items() if k not in ("REDFISH_USER", "REDFISH_PASS")}
        self.env["LC_ALL"] = "C"
        self.env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        self.env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
        self.env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
        self.baseline = {}

    @property
    def trays(self):
        return self.site["trays"]

    @property
    def gpus_per_tray(self):
        return self.site["gpus_per_tray"]

    @property
    def total_gpus(self):
        return self.trays * self.gpus_per_tray

    def trip(self, item, reason):
        self.cancel.set()
        self.add(HEAD, item, ("FAIL", reason))

    def abort_load(self, item, reason):
        """Stop peer jobs in this joint workload, without signalling a safety trip."""
        self.load_failed.set()
        self.add(HEAD, item, ("FAIL", reason))

    def blocker(self, start=0, host=None, items=None):
        """Reason the current step cannot proceed, scoped to its own prerequisites."""
        for r in self.records[start:]:
            if host is not None and r["host"] != host:
                continue
            if items is not None and r["item"] not in items:
                continue
            if r["status"] != "PASS" and (not r["optional"] or r["status"] in ("FAIL", "ERROR")):
                return f"{r['host']} {r['item']} {r['status']} {r['detail']}"
        return ""

    def folder(self, host):
        return self.head if host == HEAD else self.root / "raw" / host

    def prepare(self):
        from gb300.excel_report import collect_session_runs
        existing = collect_session_runs(self.session_dir, check_baseline_only=True)
        self.baseline = existing.get("00_env", {})
        for prior in existing.values():
            if (prior.get("scope") != "rack"
                    or list(prior["trays"]) != self.hosts
                    or prior["site"].get("rack_id") != self.site.get("rack_id")):
                raise ValueError("会话与当前范围、托盘清单或机柜编号不一致，请使用独立 SESSION_ID")
        self.root.mkdir(parents=True, exist_ok=False)
        self.head.mkdir()
        self.module_report.mkdir(parents=True, exist_ok=True)
        (self.root / "trays").mkdir()
        for host in self.hosts:
            self.folder(host).mkdir(parents=True)
        self.hostfile.write_text("\n".join(self.hosts) + "\n", encoding="utf-8")
        self.log(f"{self.name}  原始日志 {self.root}")

    def log(self, text):
        line = f"[{stamp()}] {text}"
        with self.lock, (self.head / "run_summary.log").open("a", encoding="utf-8") as f:
            print(line, file=f)
            print(line, flush=True)

    def add(self, host, item, result, *, rc=None, elapsed=None, evidence="", optional=False):
        status, detail = result
        row = dict(host=host, item=item, status=status, detail=str(detail),
                   rc=rc, seconds=elapsed, evidence=evidence, optional=optional, at=stamp())
        with self.lock, (self.head / "events.jsonl").open("a", encoding="utf-8") as f:
            self.records.append(row)
            print(json.dumps(row, ensure_ascii=False), file=f)
        return status

    def metric(self, category, host, entity, name, value, unit="", status="", note=""):
        row = dict(category=category, host=host, entity=entity, name=name,
                   value=value, unit=unit, status=status, note=note, at=stamp())
        with self.lock:
            self.metrics.append(row)

    def ssh(self, host, args):
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3", f"{self.user}@{host}", shlex.join(args)]

    def cmd(self, host, file, args, check=ck.collected, limit=120, *, optional=False,
            allow_skip=False, cwd=None, binary=False, supervised=False, check_stderr=False):
        """Stream stdout and stderr separately, never via a pipeline that hides exit codes."""
        if self.cancel.is_set():
            return ""
        if supervised and self.load_failed.is_set():
            self.add(host, file, ("SKIP", "同一联合负载的其他任务已失败"))
            return ""
        path = self.folder(host) / file
        path.parent.mkdir(parents=True, exist_ok=True)
        err = path.with_name(path.name + ".stderr")
        if supervised:
            args = ["bash", "-c", OWNED_JOB, "gb300-job", *args]
        if host != HEAD:
            args = self.ssh(host, ["env", "LC_ALL=C", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "timeout", "-k", "15", str(limit), *args])
        started = time.monotonic()
        reason = ""
        with path.open("wb") as out, err.open("wb") as errors:
            try:
                with sp.Popen(args, stdout=out, stderr=errors, cwd=cwd, env=self.env,
                              stdin=sp.PIPE if supervised else sp.DEVNULL, start_new_session=True) as p:
                    while p.poll() is None:
                        if self.cancel.is_set() or (supervised and self.load_failed.is_set()) or time.monotonic() - started > limit + 30:
                            reason = ("安全保护或人工中断" if self.cancel.is_set() else
                                      "联合负载中其他任务失败" if supervised and self.load_failed.is_set() else "超时")
                            if supervised:
                                p.stdin.close()
                                try:
                                    p.wait(timeout=8)
                                except sp.TimeoutExpired:
                                    terminate(p)
                            else:
                                terminate(p)
                            break
                        try:
                            p.wait(timeout=0.5)
                        except sp.TimeoutExpired:
                            continue
                    rc = p.returncode
            except OSError as exc:
                errors.write(str(exc).encode())
                rc = 127
        elapsed = round(time.monotonic() - started, 3)
        raw = "" if binary else path.read_text(encoding="utf-8", errors="replace")
        err_text = err.read_text(encoding="utf-8", errors="replace").strip()
        if reason or rc in (124, 137):
            result = ("INCOMPLETE", reason or "命令超时或被终止")
        elif rc:
            hint = err_text.splitlines()[-1][:200] if err_text else ""
            result = ("ERROR", f"退出码 {rc} {hint}，见 {err.name}")
            if rc == 235 and file == "dcgm.log":
                result = ("ERROR", "dcgmi 无法连接 nv-hostengine，检查 nvidia-dcgm 服务和访问权限")
            elif rc in (226, 205) and raw and ("diag" in file or "targeted" in file):
                diag = ck.evaluate(check, raw)
                if diag[0] == "FAIL":
                    result = diag
            elif rc in (127, 77):
                hint = err_text.splitlines()[-1][:120] if err_text else "工具不可用或当前平台不支持"
                result = ("SKIP", hint)
            elif allow_skip and re.search(
                r"Operation not permitted|Permission denied|not supported|not found|No such file|"
                r"Could not open device|not been booted with systemd",
                err_text, re.I):
                hint = err_text.splitlines()[-1][:120]
                result = ("SKIP", f"跳过（{hint}）")
        else:
            # HPC launchers can put communication diagnostics on stderr. Keep both archives intact.
            evidence = raw + "\n" + err_text if check_stderr and err_text else raw
            result = ck.evaluate(check, path if binary else evidence)
        self.add(host, file, result, rc=rc, elapsed=elapsed, evidence=file, optional=optional)
        return raw if rc == 0 and not reason else ""

    def parallel(self, phase, fn, hosts=None):
        if self.cancel.is_set():
            return
        self.log(phase)
        def safe(h):
            try:
                fn(h)
            except Exception:
                self.add(h, phase, ("ERROR", traceback.format_exc()))
        target = self.online if hosts is None else hosts
        with ThreadPoolExecutor(max_workers=max(1, min(18, len(target)))) as pool:
            list(pool.map(safe, target))

    def status(self, host=None):
        return ck.worst(row["status"] for row in self.records
                        if (host is None or row["host"] == host)
                        and (not row["optional"] or row["status"] in ("FAIL", "ERROR")))

    def archive(self):
        for h in self.hosts:
            if h not in self.online:
                self.add(h, "coverage", ("INCOMPLETE", "未取得托盘身份，缺失实测数据"))
            rows = [r for r in self.records if r["host"] == h]
            (self.folder(h) / "results.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                with tarfile.open(self.root / "trays" / f"{h}_{self.module}.tar.gz", "w:gz",
                                  compresslevel=2) as tar:
                    tar.add(self.folder(h), arcname=h)
            except OSError as exc:
                self.add(h, "archive", ("ERROR", str(exc)))
        if self.cancel.is_set():
            self.add(HEAD, "interrupt", ("INCOMPLETE", "中断或保护停载，保留已采集数据"))
        status = self.status()
        by_host = {h: self.status(h) for h in self.hosts}
        counts = Counter(r["status"] for r in self.records if not r["optional"])
        opt_counts = Counter(r["status"] for r in self.records if r["optional"])
        self.log(f"{status}  已识别托盘 {len(self.online)}/{self.trays}  逐项结果见 summary.csv")
        summary = dict(run=self.name, module=self.module, module_title=specs.module_title(self.module),
                       session_id=self.session_id, started=self.started, finished=stamp(), status=status,
                       requested_seconds=self.seconds, trays=by_host, head=self.status(HEAD),
                       counts=dict(counts), optional_counts=dict(opt_counts),
                       site=self.site, snapshot=self.snapshot, scope="rack", baseline_run=self.baseline.get("run"),
                       metrics=self.metrics, results=self.records)
        (self.root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
        (self.root / "checklist_metrics.json").write_text(
            json.dumps(self.metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.records:
            with (self.root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=self.records[0].keys())
                writer.writeheader()
                for row in self.records:
                    writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                                     else v for k, v in row.items()})
        metric_fields = ["category", "host", "entity", "name", "value", "unit", "status", "note", "at"]
        with (self.root / "checklist_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=metric_fields)
            writer.writeheader()
            for row in self.metrics:
                writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                                 else v for k, v in row.items()})
        with (self.root / "summary.txt").open("w", encoding="utf-8") as f:
            print(self.name, status, f"识别 {len(self.online)}/{self.trays}，托盘状态不含整柜项", file=f)
            print("必测检查记录", " ".join(f"{key}={counts[key]}" for key in
                  ("PASS", "FAIL", "ERROR", "INCOMPLETE", "SKIP")), file=f)
            if opt_counts:
                print("选测检查记录", " ".join(f"{key}={opt_counts[key]}" for key in
                      ("PASS", "FAIL", "ERROR", "INCOMPLETE", "SKIP")), file=f)
            print(" ".join(f"{h}={s}" for h, s in by_host.items()), file=f)
            print("仅为已执行项目初筛。选测 FAIL 或 ERROR 同样不通过，未设下限的性能只记录。", file=f)
            skipped = [r for r in self.records if r["status"] == "SKIP"]
            if skipped:
                print(f"\n[SKIP 汇总 ({len(skipped)} 项)]", file=f)
                for r in skipped:
                    flag = "选测 " if r["optional"] else ""
                    print(f"  {flag}{r['host']} {r['item']} SKIP {r['detail']}", file=f)
            print("\n[明细]", file=f)
            for r in sorted(self.records, key=lambda x: (x["status"] == "PASS", x["optional"],
                                                         x["host"], x["item"])):
                if r["status"] != "PASS" or r["detail"] != "已采集":
                    flag = "选测 " if r["optional"] else ""
                    print(f"{flag}{r['host']} {r['item']} {r['status']} {r['detail']}", file=f)
        tar_dest = self.module_report / "raw_logs_archive.tar.gz"
        tmp = self.module_report / "raw_logs_archive.tar.gz.part"
        with tarfile.open(tmp, "w:gz", compresslevel=2) as tar:
            for path in self.root.iterdir():
                if path.name != "raw":
                    tar.add(path, arcname=f"{self.name}/{path.name}")
        tmp.replace(tar_dest)
        (self.module_report / "summary_report.txt").write_bytes((self.root / "summary.txt").read_bytes())
        (self.module_report / "check_details.csv").write_bytes((self.root / "summary.csv").read_bytes()
                                                               if (self.root / "summary.csv").is_file() else b"")
        (self.module_report / "run_data.json").write_bytes((self.root / "summary.json").read_bytes())
        (self.module_report / "metrics.csv").write_bytes((self.root / "checklist_metrics.csv").read_bytes())
        (self.session_dir / f"batch_{self.module[:2]}.status").unlink(missing_ok=True)

        extra_outputs = []
        try:
            if self.module in ("00_env", "09_recovery"):
                from gb300 import inventory_doc
                inv_md = inventory_doc.build_inventory_dossier(self)
                if inv_md:
                    extra_outputs.append(f"清册 {inv_md}")
            from gb300 import report_gen
            xlsx_path, md_path, txt_path = report_gen.generate_outputs(self.session_dir)
            if xlsx_path:
                extra_outputs.append(f"表格 {xlsx_path}")
            if md_path:
                extra_outputs.append(f"报告 {md_path} / {txt_path}")
        except Exception as exc:
            extra_outputs.append(f"汇总生成失败: {exc}")
            status = "ERROR"

        print(f"测试目录 {self.module_report}\n"
              f"初筛报告 {self.module_report / 'summary_report.txt'}\n"
              f"实测指标 {self.module_report / 'metrics.csv'}\n"
              f"原始归档 {tar_dest}"
              + ("\n" + "\n".join(extra_outputs) if extra_outputs else ""),
              flush=True)
        return 130 if self.cancel.is_set() else (0 if status == "PASS" else 1)


def main():
    parser = argparse.ArgumentParser(description="GB300 NVL72 整柜测试")
    parser.add_argument("module", choices=MODULES)
    parser.add_argument("seconds", type=int, nargs="?")
    args = parser.parse_args()
    durations = {"03_power": 600, "04_burnin_12h": 43200}
    try:
        seconds = args.seconds if args.seconds is not None else durations.get(args.module)
        if seconds is not None and (args.module not in durations or not 1 <= seconds <= 2147483647):
            parser.error("只有 03/04 接受正整数秒数")
        issues = {}
        site = load_site(Path(os.environ["ACCEPT_CONFIG"]).resolve(), issues=issues)
        hosts = hosts_from(Path(os.environ["HOSTS_FILE"]).read_text(encoding="utf-8-sig"),
                           expected_trays=site["trays"])
        run = Run(args.module, seconds, hosts, site)
        run.prepare()
        if os.name == "posix":
            import fcntl
            guard = (run.log_base / ".gb300.lock").open("a")
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
            signal.signal(sig, lambda *_: run.cancel.set())
        try:
            for key, detail in issues.items():
                if args.module[:2] in SECTION_USERS[key]:
                    run.add(HEAD, key, ("INCOMPLETE", f"配置无效 {detail}"))
            modules.execute(run)
        except Exception:
            run.add(HEAD, "controller", ("ERROR", traceback.format_exc()))
        try:
            return run.archive()
        except Exception:
            if run.cancel.is_set():
                traceback.print_exc()
                return 130
            raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"初始化或归档失败 {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
