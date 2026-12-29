"""Environment, cluster readiness, and offline download bundle checker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gb300 import acceptance as runner

BUNDLE_ITEMS = [
    ("debs", "cuda-keyring", "debs/cuda-keyring_1.1-1_all.deb", True,
     "CUDA 13 Ubuntu 24.04 ARM64(SBSA) APT Keyring"),
    ("debs", "dcgm-debs", "debs/dcgm/datacenter-gpu-manager-4-*_arm64.deb", False,
     "DCGM 4.8.0-2 ARM64 宿主机离线包 (含 multinode-cuda13)"),
    ("images", "hpc-benchmarks-img", "images/hpc-benchmarks_26.11_arm64.tar*", False,
     "NGC hpc-benchmarks:26.11 linux/arm64 镜像包 (HPL-MxP / NCCL / NVSHMEM / fp64emu2)"),
    ("images", "pytorch-img", "images/pytorch_26.*_arm64.tar*", False,
     "NGC pytorch:26.12-py3 linux/arm64 镜像包 (16384^3 稠密 GEMM 与 CUDA 13.5 编译环境)"),
    ("images", "dcgm-img", "images/dcgm_4.8.0-ubuntu24.04_arm64.tar*", False,
     "NGC dcgm:4.8.0-ubuntu24.04 linux/arm64 镜像包 (单托盘诊断兜底)"),
    ("sources", "nvbandwidth", "sources/nvbandwidth*.tar.gz", True,
     "NVIDIA nvbandwidth 源码包 (v1.0.0)"),
    ("sources", "nvloom", "sources/nvloom*.tar.gz", False,
     "NVIDIA nvloom 源码包 (v2.3.0，MNNVL 并发织物压测)"),
    ("sources", "stream", "sources/STREAM*.tar.gz", True,
     "STREAM 内存带宽基准源码包"),
    ("sources", "cutlass", "sources/cutlass*.tar.gz", False,
     "NVIDIA CUTLASS 源码包 (v4.9.1，编译 SM103a FP4 cutlass_profiler)"),
    ("sources", "gdrcopy", "sources/gdrcopy*.tar.gz", False,
     "NVIDIA GDRCopy 源码包 (v2.7，可选)"),
    ("sources", "open-nvdebug", "sources/open-nvdebug*.tar.gz", False,
     "NVIDIA open-nvdebug 诊断归档工具源码包 (v2.2.0，可选)"),
    ("sources", "cuda-samples", "sources/cuda-samples*.tar.gz", False,
     "NVIDIA CUDA Samples 源码包 (v13.5，可选)"),
    ("sources", "nccl-tests", "sources/nccl-tests*.tar.gz", False,
     "NVIDIA nccl-tests 独立源码包 (v2.22.0，可选)"),
]

APT_EXPECTED_PKGS = (
    "fio", "stress-ng", "iperf3", "nvme-cli", "ipmitool",
    "numactl", "perftest", "ethtool", "pciutils", "openmpi-bin",
)

PROBE_SCRIPT = r'''
hpc=$1; cutlass_bin=$2; stream_bin=$3; fma_bin=$4; nvdebug_bin=$5
echo "HOST=$(hostname)"
echo "ARCH=$(uname -m)"
echo "KERNEL=$(uname -r)"
echo "PAGESIZE=$(getconf PAGESIZE 2>/dev/null || echo NA)"
if [[ -r /etc/os-release ]]; then
  . /etc/os-release
  echo "OS=${PRETTY_NAME:-unknown}"
fi
for c in nvidia-smi nvidia-imex-ctl dcgmi nvcc mpirun nvbandwidth ipmitool nvme fio \
         iperf3 ib_write_bw ib_write_lat rdma stress-ng numactl stdbuf gcc ethtool \
         docker enroot "$cutlass_bin" "$stream_bin" "$nvdebug_bin"; do
  [[ -z "$c" ]] && continue
  if command -v "$c" >/dev/null 2>&1; then
    echo "CMD_OK=$c"
  else
    echo "CMD_MISS=$c"
  fi
done
if [[ -n "$fma_bin" ]] && command -v "$fma_bin" >/dev/null 2>&1; then
  echo "CMD_OK=cpu_fma_bin"
fi
for f in "$hpc/hpl-mxp.sh" "$hpc/stream-gpu-test.sh" \
         "$hpc/microbenchmarks/gemm_tests.sh" \
         "$hpc/microbenchmarks/nccl_tests.sh" \
         "$hpc/microbenchmarks/nvshmem_device_tests.sh"; do
  if [[ -x "$f" ]]; then
    echo "FILE_OK=$(basename "$f")"
  else
    echo "FILE_MISS=$(basename "$f")"
  fi
done
if compgen -G "/usr/lib*/datacenter-gpu-manager*/plugins/*/libMultinode*" >/dev/null 2>&1 || \
   compgen -G "/usr/libexec/datacenter-gpu-manager*/plugins/*/libMultinode*" >/dev/null 2>&1 || \
   compgen -G "/usr/lib/*-linux-gnu/datacenter-gpu-manager*/plugins/*/libMultinode*" >/dev/null 2>&1; then
  echo "MULTINODE_PLUGIN=1"
else
  echo "MULTINODE_PLUGIN=0"
fi
if python3 -c "import torch" >/dev/null 2>&1; then
  echo "PYTORCH=1"
else
  echo "PYTORCH=0"
fi
if dmesg >/dev/null 2>&1; then
  echo "DMESG_READ=1"
else
  echo "DMESG_READ=0"
fi
for svc in nvidia-persistenced nvidia-imex nvidia-dcgm; do
  st=$(systemctl is-active "$svc" 2>/dev/null || echo "unknown")
  echo "SVC_${svc}=$st"
done
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU_COUNT=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | wc -l)"
  echo "DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)"
fi
if command -v dcgmi >/dev/null 2>&1; then
  echo "DCGM_VER=$(dcgmi -v 2>/dev/null | tr '\n' ' ' | sed -E 's/[[:space:]]+/ /g')"
fi
if command -v nvcc >/dev/null 2>&1; then
  echo "NVCC_VER=$(nvcc --version 2>/dev/null | grep -Eo 'release [0-9]+\.[0-9]+' || echo ok)"
fi
'''


def _fmt_bytes(num):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if num < 1024 or unit == "GiB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{num} B"
        num /= 1024.0
    return f"{num:.1f} GiB"


def check_bundle(bundle_dir: Path, verify_hash: bool = False):
    """Inspect offline download directory completeness and optional SHA256SUMS."""
    report = {
        "exists": bundle_dir.is_dir(),
        "path": str(bundle_dir),
        "items": [],
        "apt_debs_count": 0,
        "apt_matched": [],
        "apt_missing": [],
        "hpc_deliverable_ok": False,
        "sha256_ok": None,
        "ready": False,
    }
    if not bundle_dir.is_dir():
        return report

    found_keys = set()
    for cat, key, pattern, required, desc in BUNDLE_ITEMS:
        matches = sorted(p for p in bundle_dir.glob(pattern) if p.is_file() and p.stat().st_size > 0)
        present = bool(matches)
        if present:
            found_keys.add(key)
        size = sum(p.stat().st_size for p in matches)
        report["items"].append({
            "category": cat,
            "key": key,
            "required": required,
            "present": present,
            "files": [p.name for p in matches],
            "size_bytes": size,
            "size_human": _fmt_bytes(size) if present else "-",
            "description": desc,
        })

    # Either DCGM host debs OR NGC hpc-benchmarks ARM64 image satisfies core deliverable check
    report["hpc_deliverable_ok"] = bool({"dcgm-debs", "hpc-benchmarks-img"} & found_keys)

    apt_dir = bundle_dir / "apt_arm64"
    apt_files = sorted(apt_dir.glob("*.deb")) if apt_dir.is_dir() else []
    report["apt_debs_count"] = len(apt_files)
    for pkg in APT_EXPECTED_PKGS:
        if any(f.name.startswith(pkg + "_") for f in apt_files):
            report["apt_matched"].append(pkg)
        else:
            report["apt_missing"].append(pkg)

    sums_file = bundle_dir / "SHA256SUMS"
    if verify_hash and sums_file.is_file():
        bad = []
        for line in sums_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            expected_hash, rel = parts[0].lower(), parts[1].lstrip("*./")
            target = bundle_dir / rel
            if not target.is_file():
                bad.append(f"缺失:{rel}")
                continue
            h = hashlib.sha256()
            with target.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest().lower() != expected_hash:
                bad.append(f"校验不符:{rel}")
        report["sha256_ok"] = len(bad) == 0
        report["sha256_errors"] = bad

    req_ok = all(it["present"] for it in report["items"] if it["required"])
    hash_ok = report["sha256_ok"] is not False
    report["ready"] = req_ok and report["hpc_deliverable_ok"] and hash_ok
    return report


def _parse_kv_output(text):
    info = {"cmds": set(), "files": set(), "services": {}}
    for line in text.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if k == "CMD_OK":
            info["cmds"].add(v)
        elif k == "FILE_OK":
            info["files"].add(v)
        elif k.startswith("SVC_"):
            info["services"][k[4:]] = v
        else:
            info[k] = v
    return info


def probe_host(host, user, local, hpc, site):
    cmd = ["bash", "-c", PROBE_SCRIPT, "probe", hpc,
           site["cutlass_bin"], site["stream_bin"],
           site.get("cpu_fma_bin", ""), os.environ.get("NVDEBUG_BIN", "nvdebug")]
    if not local:
        cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
               "-o", "ConnectTimeout=8", f"{user}@{host}", shlex.join(cmd)]
    try:
        res = sp.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode != 0:
            return {"host": host, "reachable": False, "error": (res.stderr or res.stdout).strip()[:160]}
        parsed = _parse_kv_output(res.stdout)
        parsed["host"] = host
        parsed["reachable"] = True
        return parsed
    except Exception as exc:
        return {"host": host, "reachable": False, "error": str(exc)[:160]}


def evaluate_modules(probes, site):
    """Determine per-module readiness across probed hosts."""
    online = [p for p in probes if p.get("reachable")]
    if not online:
        return {m: ("BLOCKED", "无可达计算托盘") for m in runner.MODULES}

    def all_have_cmd(c):
        return all(c in p["cmds"] for p in online)

    def all_have_file(f):
        return all(f in p["files"] for p in online)

    has_container = any("docker" in p["cmds"] or "enroot" in p["cmds"] for p in online)
    hpc_ok = all_have_file("hpl-mxp.sh") and all_have_file("nccl_tests.sh") and all_have_file("gemm_tests.sh")
    gemm_dense_ok = all_have_cmd(site["cutlass_bin"]) or all(p.get("PYTORCH") == "1" for p in online)
    fma_ok = all_have_cmd("gcc") or all_have_cmd("cpu_fma_bin")
    multinode_ok = site["trays"] == 1 or all(p.get("MULTINODE_PLUGIN") == "1" for p in online)

    status = {}
    # 00_env
    miss_00 = [c for c in ("nvidia-smi", "lspci") if not all_have_cmd(c) and c != "lspci"]
    if not all_have_cmd("nvidia-smi"):
        status["00_env"] = ("BLOCKED", "缺少 nvidia-smi（GPU 驱动未就绪）")
    else:
        notes = []
        if not all_have_cmd("dcgmi"):
            notes.append("无 dcgmi(将 SKIP)")
        if not all_have_cmd("nvcc"):
            notes.append("无 nvcc(将 SKIP)")
        if site["trays"] > 1 and not all_have_cmd("nvidia-imex-ctl"):
            status["00_env"] = ("BLOCKED", "多托盘模式缺少 nvidia-imex-ctl")
        else:
            status["00_env"] = ("READY", "就绪" + (f"（{', '.join(notes)}）" if notes else ""))

    # 01_gpu
    if not all_have_cmd("nvidia-smi"):
        status["01_gpu"] = ("BLOCKED", "缺少 nvidia-smi")
    else:
        notes = []
        if not all_have_cmd("dcgmi"):
            notes.append("dcgmi 未装(容器或 SKIP)")
        if not all_have_cmd("nvbandwidth"):
            notes.append("nvbandwidth 未装")
        if not hpc_ok:
            notes.append("裸机 HPC-Benchmarks 未就位" + ("(可用容器运行)" if has_container else "(将 SKIP)"))
        if not gemm_dense_ok:
            notes.append("无 cutlass_profiler/PyTorch(稠密 GEMM 将 SKIP)")
        status["01_gpu"] = ("READY", "就绪" + (f"（{'; '.join(notes)}）" if notes else "（全满配）"))

    # 02_comm_nvlink
    if not all_have_cmd("nvidia-smi"):
        status["02_comm_nvlink"] = ("BLOCKED", "缺少 nvidia-smi")
    elif site["trays"] > 1 and (not all_have_cmd("dcgmi") or not multinode_ok):
        status["02_comm_nvlink"] = ("PARTIAL", "缺少 DCGM 多节点插件(mndiag/nvloom 将受影响)")
    else:
        notes = []
        if not hpc_ok:
            notes.append("裸机 NCCL/NVSHMEM 脚本未就位" + ("(可用容器)" if has_container else "(将 SKIP)"))
        status["02_comm_nvlink"] = ("READY", "就绪" + (f"（{'; '.join(notes)}）" if notes else "（全满配）"))

    # 03_power & 04_burnin_12h
    for mod in ("03_power", "04_burnin_12h"):
        if not all_have_cmd("dcgmi"):
            status[mod] = ("PARTIAL" if has_container else "BLOCKED",
                           "宿主机无 dcgmi" + ("（可通过 DCGM 容器运行）" if has_container else "（需安装 DCGM）"))
        elif site["trays"] > 1 and not multinode_ok:
            status[mod] = ("BLOCKED", "多托盘压测需安装 datacenter-gpu-manager-4-multinode-cuda13")
        else:
            notes = []
            if not all_have_cmd("ipmitool"):
                notes.append("无 ipmitool(BMC SDR 将 SKIP)")
            if not site["meters"] and not os.environ.get("POWER_SHELF_IP"):
                notes.append("未配 meters(机柜功率/液冷将 SKIP)")
            status[mod] = ("READY", "就绪" + (f"（{'; '.join(notes)}）" if notes else "（全满配）"))

    # 05_cpu
    if not all_have_cmd("stress-ng"):
        status["05_cpu"] = ("PARTIAL" if has_container else "BLOCKED",
                            "缺少 stress-ng" + ("（可用工具容器）" if has_container else ""))
    else:
        status["05_cpu"] = ("READY", "就绪" + ("" if fma_ok else "（无 gcc，单核 FMA 将 SKIP）"))

    # 06_memory
    if not all_have_cmd("stress-ng") and not all_have_cmd(site["stream_bin"]):
        status["06_memory"] = ("PARTIAL" if has_container else "BLOCKED",
                               "缺少 stream 与 stress-ng" + ("（可用工具容器）" if has_container else ""))
    else:
        notes = []
        if not all_have_cmd(site["stream_bin"]):
            notes.append(f"无 {site['stream_bin']}(STREAM 将 SKIP)")
        if not all_have_cmd("numactl"):
            notes.append("无 numactl(分路 STREAM 将 SKIP)")
        status["06_memory"] = ("READY", "就绪" + (f"（{'; '.join(notes)}）" if notes else "（全满配）"))

    # 07_storage
    notes_07 = []
    if not all_have_cmd("nvme"):
        notes_07.append("无 nvme-cli")
    if not all_have_cmd("fio"):
        notes_07.append("无 fio")
    if not site["fio_dir"] and not site.get("fio_dirs"):
        notes_07.append("未配置 fio_dirs(仅测 SMART，fio 将 SKIP)")
    status["07_storage"] = ("READY", "就绪" + (f"（{'; '.join(notes_07)}）" if notes_07 else "（全满配）"))

    # 08_network
    notes_08 = []
    if not site["network"]:
        notes_08.append("未配置 network 测试地址(仅做网卡清点，流量压测将 SKIP)")
    else:
        if any(r.get("kind") == "tcp" for r in site["network"]) and not all_have_cmd("iperf3"):
            notes_08.append("缺少 iperf3")
        if any(r.get("kind") == "rdma" for r in site["network"]) and not all_have_cmd("ib_write_bw"):
            notes_08.append("缺少 perftest(ib_write_bw)")
    status["08_network"] = ("READY", "就绪" + (f"（{'; '.join(notes_08)}）" if notes_08 else "（全满配）"))

    # 09_recovery
    status["09_recovery"] = status["00_env"]
    return status


def run_preflight(mode="all", bundle_dir=None, force_local=False, verify_hash=False, json_out=""):
    hosts_path = Path(os.environ.get("HOSTS_FILE", REPO_ROOT / "configs" / "hosts.txt")).resolve()
    site_path = Path(os.environ.get("ACCEPT_CONFIG", REPO_ROOT / "configs" / "site.json")).resolve()
    b_dir = Path(bundle_dir or os.environ.get("OFFLINE_BUNDLE_DIR", REPO_ROOT / "offline_bundle")).resolve()
    hpc_dir = os.environ.get("HPC_BENCH_DIR", "/opt/hpc-benchmarks")
    ssh_user = os.environ.get("SSH_USER", "root")

    print("=" * 74)
    print("  NVIDIA GB300 NVL72 整柜验收环境与离线依赖齐套性预检")
    print("=" * 74)

    overall_ok = True
    summary = {"mode": mode, "config": {}, "bundle": None, "cluster": None, "modules": {}}

    # 1. Local repo & config check
    py_ok = sys.version_info >= (3, 10)
    local_bins = {b: shutil.which(b) is not None for b in ("bash", "ssh", "tar", "timeout")}
    tools_ok = (REPO_ROOT / "tools" / "cpu_fma_fp64.c").is_file() and (REPO_ROOT / "tools" / "gpu_gemm_bench.py").is_file()
    try:
        site = runner.load_site(site_path)
        site_err = ""
    except Exception as exc:
        site = runner.DEFAULTS.copy()
        site_err = str(exc)
        overall_ok = False

    hosts = []
    hosts_note = ""
    is_example_hosts = False
    if hosts_path.is_file():
        try:
            hosts = runner.hosts_from(hosts_path.read_text(encoding="utf-8-sig"), expected_trays=site["trays"])
            if all(h.startswith("192.0.2.") for h in hosts):
                is_example_hosts = True
                hosts_note = "当前为示例保留地址 (192.0.2.x)，上机前请替换为真实托盘管理 IP"
            else:
                hosts_note = f"已配置 {len(hosts)} 个唯一托盘 (预期 {site['trays']})"
        except Exception as exc:
            hosts_note = f"格式或数量不符: {exc}"
            if mode == "cluster" and not force_local:
                overall_ok = False
    else:
        hosts_note = f"未创建 ({hosts_path})，可从 configs/hosts.txt.example 复制"

    print(f"[1] 主控与配置检查")
    print(f"  - Python 版本      : {sys.version.split()[0]} ({'OK' if py_ok else '需 >=3.10'})")
    print(f"  - 基础命令         : " + ", ".join(f"{k}={'OK' if v else 'MISS'}" for k, v in local_bins.items()))
    print(f"  - 内置微基准源码   : {'OK' if tools_ok else '缺失 tools/*'}")
    print(f"  - 站点配置         : {site_path} -> {'错误: ' + site_err if site_err else ('已加载' if site_path.is_file() else '使用内置 GB300 默认值')}")
    print(f"    规格设定         : {site['trays']} 托盘 × {site['gpus_per_tray']} 卡 = {site['trays']*site['gpus_per_tray']} GPU | 页大小 {site['page_size']} B | TDP {site['gpu_limit_w']} W")
    print(f"  - 托盘清单         : {hosts_note}")
    summary["config"] = {
        "python_ok": py_ok,
        "site_path": str(site_path),
        "site_valid": not site_err,
        "hosts_path": str(hosts_path),
        "hosts_count": len(hosts),
        "hosts_note": hosts_note,
    }

    # 2. Offline bundle check
    if mode in ("all", "bundle"):
        print(f"\n[2] 离线下载包齐套性检查 ({b_dir})")
        b_rep = check_bundle(b_dir, verify_hash=verify_hash)
        summary["bundle"] = b_rep
        if not b_rep["exists"]:
            print("  - 状态             : 未发现本地 offline_bundle 目录")
            print("  - 说明             : 若被测机柜已预装软件或已导入容器镜像可忽略；如需在有网机下载离线包，请运行:")
            print("                       bash scripts/download_offline_deps.sh --all")
            if mode == "bundle":
                overall_ok = False
        else:
            for it in b_rep["items"]:
                tag = "OK  " if it["present"] else ("MISS" if it["required"] else "OPT ")
                sz = f"({it['size_human']})" if it["present"] else ""
                print(f"  - [{tag}] {it['key']:<20} {sz:<12} {it['description']}")
            hpc_tag = "OK" if b_rep["hpc_deliverable_ok"] else "MISS"
            print(f"  - [{hpc_tag:<4}] HPC-Benchmarks 26.11 交付物（裸机 deb 或 NGC 镜像二选一）")
            print(f"  - [INFO] Ubuntu 24.04 ARM64 工具 deb 缓存: {b_rep['apt_debs_count']} 个包 "
                  f"(已覆盖 {len(b_rep['apt_matched'])}/{len(APT_EXPECTED_PKGS)}: {', '.join(b_rep['apt_matched']) or '无'})")
            if b_rep["sha256_ok"] is not None:
                print(f"  - [{'OK' if b_rep['sha256_ok'] else 'FAIL'}] SHA256SUMS 完整性校验")
            if mode == "bundle" and not b_rep["ready"]:
                overall_ok = False

    # 3. Live host / cluster probe
    if mode in ("all", "cluster") and os.name == "posix":
        use_local = force_local or site.get("local_mode") or not hosts or is_example_hosts
        targets = ["localhost"] if use_local else hosts
        scope_desc = "当前本机 (local probe)" if use_local else f"全部 {len(targets)} 台计算托盘 (SSH 并行探测)"
        print(f"\n[3] 运行环境与工具链探测 — {scope_desc}")
        with ThreadPoolExecutor(max_workers=max(1, min(18, len(targets)))) as pool:
            probes = list(pool.map(lambda h: probe_host(h, ssh_user, use_local, hpc_dir, site), targets))
        summary["cluster"] = [
            {k: (sorted(v) if isinstance(v, set) else v) for k, v in p.items()} for p in probes
        ]
        online = [p for p in probes if p.get("reachable")]
        offline = [p for p in probes if not p.get("reachable")]
        print(f"  - 连通托盘         : {len(online)}/{len(targets)}")
        for bad in offline[:5]:
            print(f"    [离线/SSH失败] {bad['host']}: {bad.get('error', '')}")
        if offline and not use_local:
            overall_ok = False
        if online:
            sample = online[0]
            print(f"  - 操作系统 / 架构  : {sample.get('OS', 'unknown')} | {sample.get('ARCH', '?')} | Kernel {sample.get('KERNEL', '?')} | PageSize={sample.get('PAGESIZE', '?')}")
            print(f"  - GPU / 驱动 / CUDA: 每托盘可见 GPU={sample.get('GPU_COUNT', '0')} | Driver={sample.get('DRIVER', '未检出')} | {sample.get('NVCC_VER', 'nvcc未检出')}")
            print(f"  - DCGM / 多节点插件: {'已安装' if 'dcgmi' in sample['cmds'] else '未安装'} | Multinode插件={'已就绪' if sample.get('MULTINODE_PLUGIN') == '1' else '未检出'}")
            print(f"  - 常驻服务状态     : " + ", ".join(f"{k}={v}" for k, v in sample["services"].items()))
            key_tools = ("nvidia-smi", "nvidia-imex-ctl", "dcgmi", "nvbandwidth", "mpirun",
                         site["cutlass_bin"], site["stream_bin"], "stress-ng", "numactl",
                         "nvme", "fio", "iperf3", "ib_write_bw", "ib_write_lat", "ipmitool", "docker")
            present_t = [t for t in key_tools if all(t in p["cmds"] for p in online)]
            missing_t = [t for t in key_tools if not all(t in p["cmds"] for p in online)]
            print(f"  - 已就绪命令       : {', '.join(present_t) if present_t else '无'}")
            print(f"  - 未检出命令(可SKIP): {', '.join(missing_t) if missing_t else '全部齐全'}")
            hpc_files = ("hpl-mxp.sh", "gemm_tests.sh", "nccl_tests.sh", "nvshmem_device_tests.sh", "stream-gpu-test.sh")
            present_h = [f for f in hpc_files if all(f in p["files"] for p in online)]
            print(f"  - HPC-Benchmarks   : ({hpc_dir}) 已就绪 {len(present_h)}/{len(hpc_files)} 项"
                  + (f" [{', '.join(present_h)}]" if present_h else "（若使用容器镜像运行可忽略）"))

        mod_status = evaluate_modules(probes, site)
        summary["modules"] = {k: {"status": v[0], "detail": v[1]} for k, v in mod_status.items()}
        print("\n[4] 10 大验收模块就绪度评估")
        for mod in runner.MODULES:
            st, detail = mod_status[mod]
            print(f"  - {mod:<16} [{st:<7}] {detail}")
    elif mode in ("all", "cluster"):
        print("\n[3] 当前为非 Linux 主机，跳过本地 Linux 工具链探测（请部署至主控托盘后运行检测）")

    print("=" * 74)
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"预检 JSON 报告已保存: {out_p}")
    return 0 if overall_ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="GB300 NVL72 环境与离线下载包齐套性检测")
    parser.add_argument("--mode", choices=("all", "bundle", "cluster"), default="all",
                        help="all=全面检查, bundle=仅核验离线下载包目录, cluster=仅核验主控与托盘环境")
    parser.add_argument("--bundle-dir", default="", help="指定离线下载包目录（默认 ./offline_bundle）")
    parser.add_argument("--local", action="store_true", help="仅探测当前本机，不通过 SSH 连接托盘清单")
    parser.add_argument("--verify-hash", action="store_true", help="校验 offline_bundle/SHA256SUMS 文件哈希")
    parser.add_argument("--json-out", default="", help="可选：将结构化预检结果写入指定 JSON 文件")
    args = parser.parse_args(argv)
    return run_preflight(mode=args.mode, bundle_dir=args.bundle_dir or None,
                         force_local=args.local, verify_hash=args.verify_hash,
                         json_out=args.json_out)


if __name__ == "__main__":
    sys.exit(main())
