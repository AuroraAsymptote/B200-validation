"""Environment, cluster readiness, and offline download bundle checker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gb300 import acceptance as runner

BUNDLE_ITEMS = [
    ("debs", "cuda-keyring", "debs/cuda-keyring_1.1-1_all.deb", True,
     "CUDA 13 Ubuntu 24.04 ARM64(SBSA) APT Keyring"),
    ("debs", "dcgm-debs", "debs/dcgm/datacenter-gpu-manager-4-*_arm64.deb", True,
     "DCGM 4.8.0-2 ARM64 宿主机离线包 (含 multinode-cuda13)"),
    ("images", "hpc-benchmarks-img", "images/hpc-benchmarks_26.11_arm64.tar.gz", True,
     "NGC hpc-benchmarks:26.11 linux/arm64 镜像包 (HPL-MxP / NCCL / NVSHMEM / fp64emu2)"),
    ("images", "pytorch-img", "images/pytorch_26.12-py3_arm64.tar.gz", True,
     "NGC pytorch:26.12-py3 linux/arm64 镜像包 (16384^3 稠密 GEMM 与 CUDA 13.5 编译环境)"),
    ("images", "dcgm-img", "images/dcgm_4.8.0-ubuntu24.04_arm64.tar.gz", True,
     "NGC dcgm:4.8.0-ubuntu24.04 linux/arm64 镜像包 (单托盘诊断兜底)"),
    ("sources", "argparse", "sources/argparse-v3.2.tar.gz", True, "nvbandwidth 离线依赖"),
    ("sources", "perftest", "sources/perftest-24.01.0.tar.gz", True, "GPU RDMA 读延迟及写带宽"),
    ("sources", "nvbandwidth", "sources/nvbandwidth*.tar.gz", True,
     "NVIDIA nvbandwidth 源码包 (v1.0.0)"),
    ("sources", "nvloom", "sources/nvloom*.tar.gz", True,
     "NVIDIA nvloom 源码包 (v2.3.0，MNNVL 并发织物压测)"),
    ("sources", "stream", "sources/STREAM*.tar.gz", True,
     "STREAM 内存带宽基准源码包"),
    ("sources", "cutlass", "sources/cutlass*.tar.gz", True,
     "NVIDIA CUTLASS 源码包 (v4.9.1，编译 SM103a FP4 cutlass_profiler)"),
    ("sources", "gdrcopy", "sources/gdrcopy*.tar.gz", True,
     "NVIDIA GDRCopy 源码包 (v2.7，附带源码)"),
    ("sources", "open-nvdebug", "sources/open-nvdebug*.tar.gz", True,
     "NVIDIA open-nvdebug 诊断归档工具源码包 (v2.2.0，附带源码)"),
    ("sources", "cuda-samples", "sources/cuda-samples*.tar.gz", True,
     "NVIDIA CUDA Samples 源码包 (v13.5，附带源码)"),
    ("sources", "nccl-tests", "sources/nccl-tests*.tar.gz", True,
     "NVIDIA nccl-tests 独立源码包 (v2.22.0，附带源码)"),
]

APT_EXPECTED_PKGS = (
    "fio", "stress-ng", "iperf3", "nvme-cli", "ipmitool",
    "numactl", "libibumad-dev", "libibverbs-dev", "librdmacm-dev", "lshw", "ethtool", "pciutils", "openmpi-bin", "gcc", "g++",
    "cmake", "make", "iproute2", "iputils-ping", "rdma-core", "dmidecode",
)

PROBE_SCRIPT = r'''
hpc=$1; cutlass_bin=$2; stream_bin=$3; nvdebug_bin=$4
export PATH="/opt/gb300/bin:/usr/local/cuda/bin:$PATH"
for c in ib_write_bw ib_read_lat; do
  help=$("/opt/gb300/bin/$c" --help 2>&1 || true)
  [[ "$help" == *--use_cuda=* ]] && echo "CUDA_$c=1"
  [[ "$help" == *--use_cuda_dmabuf* ]] && echo "DMABUF_$c=1"
done
pid=$(systemctl show nvidia-dcgm -p MainPID --value 2>/dev/null)
if [[ "$pid" =~ ^[1-9][0-9]*$ ]] && grep -azqx 'DCGM_MPIRUN_ALLOW_RUN_AS_ROOT=1' "/proc/$pid/environ"; then
  echo DCGM_ROOT=1
fi
for parser in "$hpc/microbenchmarks/gemm_parse_results.sh" "$hpc/gemm_tests/gemm_parse_results.sh" "$hpc/gemm_parse_results.sh"; do
  [[ -x "$parser" ]] && echo FILE_OK=gemm_parse_results.sh
done
echo "NVME=$(nvme list -o json 2>/dev/null | python3 -c 'import json,sys; print(json.dumps({v["DevicePath"]:[v["ModelNumber"].strip(), (v.get("Firmware") or v.get("FirmwareRevision") or "").strip()] for v in json.load(sys.stdin)["Devices"]}))' 2>/dev/null)"
for file in "${@:9}"; do
  [[ -f "$file" && ! -L "$file" && -r "$file" && $(stat -c%s "$file") -ge 4294967296 && $(stat -c%b "$file") -ge 8388608 ]] && echo "PROBE_FILE=$file"
done
echo "HOST=$(hostname)"
echo "ARCH=$(uname -m)"
echo "KERNEL=$(uname -r)"
echo "PAGESIZE=$(getconf PAGESIZE 2>/dev/null || echo NA)"
if [[ -r /etc/os-release ]]; then
  . /etc/os-release
  echo "OS=${PRETTY_NAME:-unknown}"
fi
for c in nvidia-smi nvidia-imex-ctl dcgmi nvcc mpirun nvbandwidth ipmitool nvme fio \
         iperf3 ib_write_bw ib_read_lat rdma stress-ng numactl stdbuf gcc ethtool \
         ip lsblk findmnt timeout setsid taskset ping lspci dmidecode ibv_devinfo docker enroot "$cutlass_bin" "$stream_bin" "$nvdebug_bin"; do
  [[ -z "$c" ]] && continue
  if command -v "$c" >/dev/null 2>&1; then
    echo "CMD_OK=$c"
  else
    echo "CMD_MISS=$c"
  fi
done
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
if dpkg-query -W -f='${Status}' datacenter-gpu-manager-4-multinode-cuda13 2>/dev/null | grep -q 'install ok installed' || \
   compgen -G "/usr/lib*/datacenter-gpu-manager*/plugins/*/libMultinode*" >/dev/null 2>&1 || \
   compgen -G "/usr/libexec/datacenter-gpu-manager*/plugins/*/libMultinode*" >/dev/null 2>&1 || \
   compgen -G "/usr/lib/*-linux-gnu/datacenter-gpu-manager*/plugins/*/libMultinode*" >/dev/null 2>&1; then
  echo "MULTINODE_PLUGIN=1"
else
  echo "MULTINODE_PLUGIN=0"
fi
echo "BOOT=$(cat /proc/sys/kernel/random/boot_id)"
[[ -c /dev/nvidia-caps-imex-channels/channel$6 ]] && echo IMEX_DEVICE=1
for f in gpu_gemm_bench.py cpu_fma_fp64.c; do
  [[ -r "$5/$f" ]] && echo "$f=$(sha256sum "$5/$f" | cut -d' ' -f1)"
done
probe_image() {
  [[ -n "$1" ]] || return 1
  [[ "$(docker image inspect -f '{{.Os}}/{{.Architecture}}' "$1" 2>/dev/null)" == linux/arm64 ]] || return 1
  docker run --pull=never --rm --network none --gpus all --entrypoint bash "$1" -c "$2" >/dev/null 2>&1
}
probe_image "$7" 'cd /workspace && test -x hpl-mxp.sh && test -x stream-gpu-test.sh &&
    test -x microbenchmarks/gemm_tests.sh && test -x microbenchmarks/nccl_tests.sh &&
    test -x microbenchmarks/nvshmem_device_tests.sh && command -v mpirun && command -v ssh &&
    test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" -eq 4 &&
    (test -x microbenchmarks/gemm_parse_results.sh || test -x gemm_tests/gemm_parse_results.sh || test -x gemm_parse_results.sh)' && echo HPC_IMAGE=1
probe_image "$8" 'python3 -B -c "import torch; assert torch.cuda.device_count() == 4 and torch.distributed.is_nccl_available() and hasattr(torch, \"_scaled_mm\")"' && echo TORCH_IMAGE=1
if [[ -z "$8" ]] && python3 -B -c 'import torch; assert torch.cuda.device_count() == 4 and torch.distributed.is_nccl_available() and hasattr(torch, "_scaled_mm")' >/dev/null 2>&1; then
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
if dcgm_ver=$(dcgmi -v 2>/dev/null); then
  echo "DCGM_VER=$(tr '\n' ' ' <<< "$dcgm_ver")"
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


IMAGES = {
    "hpc-benchmarks_26.11_arm64.tar.gz": "nvcr.io/nvidia/hpc-benchmarks:26.11",
    "pytorch_26.12-py3_arm64.tar.gz": "nvcr.io/nvidia/pytorch:26.12-py3",
    "dcgm_4.8.0-ubuntu24.04_arm64.tar.gz": "nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04",
}


def check_image(path, tag):
    """Check docker-save metadata without unpacking layers onto the host."""
    metadata, files = {}, set()
    with tarfile.open(path, "r|gz") as tar:
        for entry in tar:
            name = entry.name.removeprefix("./")
            if not entry.isfile() or not entry.size:
                continue
            files.add(name)
            if entry.size < 4 * 1024**2 and (name.endswith(".json") or name.startswith("blobs/sha256/")):
                raw = tar.extractfile(entry).read()
                if raw.lstrip().startswith((b"{", b"[")):
                    metadata[name] = json.loads(raw)
    for image in metadata.get("manifest.json", []):
        if tag in (image.get("RepoTags") or []):
            config = metadata[image["Config"]]
            return (config["os"] == "linux" and config["architecture"] == "arm64"
                    and bool(image["Layers"]) and set(image["Layers"]) <= files)
    return False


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

    report["hpc_deliverable_ok"] = "hpc-benchmarks-img" in found_keys
    pinned = {path: digest for digest, path in
              (line.split() for line in (REPO_ROOT/"configs/offline.sha256").read_text().splitlines())}
    required_dcgm = {Path(p).name for p in pinned if p.startswith("debs/dcgm/")}
    report["dcgm_missing"] = sorted(n for n in required_dcgm if not (bundle_dir/"debs/dcgm"/n).is_file())
    problems = report["content_errors"] = []
    for rel in [*pinned, "fp4_kernel.txt", "Packages", "apt_offline.sh", "install_on_gb300.sh"]:
        if not (bundle_dir/rel).is_file():
            problems.append(f"缺少 {rel}")

    apt_dir = bundle_dir / "apt_arm64"
    apt_files = sorted(apt_dir.glob("*.deb")) if apt_dir.is_dir() else []
    report["apt_debs_count"] = len(apt_files)
    for pkg in APT_EXPECTED_PKGS:
        if any(f.name.startswith(pkg + "_") and f.name.endswith(("_all.deb", "_arm64.deb"))
               and f.stat().st_size for f in apt_files):
            report["apt_matched"].append(pkg)
        else:
            report["apt_missing"].append(pkg)

    sums_file = bundle_dir / "SHA256SUMS"
    if verify_hash:
        bad = []
        hashes = {}
        pending = {p.relative_to(bundle_dir).as_posix() for folder in ("debs", "apt_arm64", "images", "sources")
                   for p in (bundle_dir/folder).rglob("*") if p.is_file()}
        pending.update(("install_on_gb300.sh", "apt_offline.sh", "fp4_kernel.txt", "Packages"))
        if not sums_file.is_file():
            bad.append("缺少 SHA256SUMS")
        for line in sums_file.read_text(encoding="utf-8").splitlines() if sums_file.is_file() else ():
            match = re.fullmatch(r"([a-fA-F0-9]{64}) [ *](.+)", line)
            if not match:
                bad.append("清单行格式无效")
                continue
            expected_hash, rel = match[1].lower(), match[2].removeprefix("./")
            target = bundle_dir / rel
            if (rel not in pending or not target.is_file() or target.is_symlink()
                    or not target.resolve().is_relative_to(bundle_dir.resolve())):
                bad.append(f"路径无效或重复:{rel}")
                continue
            if rel in pinned and pinned[rel] != expected_hash:
                bad.append(f"与发布版本哈希不符:{rel}")
            hashes[rel] = expected_hash
            pending.remove(rel)
            h = hashlib.sha256()
            with target.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest().lower() != expected_hash:
                bad.append(f"校验不符:{rel}")
        bad.extend(f"未校验:{rel}" for rel in sorted(pending))
        report["sha256_ok"] = len(bad) == 0
        report["sha256_errors"] = bad

    if verify_hash and report["sha256_ok"] and not problems:
        for filename, tag in IMAGES.items():
            try:
                ok = check_image(bundle_dir/"images"/filename, tag)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, tarfile.TarError):
                ok = False
            if not ok:
                problems.append(f"镜像内容、架构或标签不符 {tag}")
        try:
            # Check every index entry, including transitive dependencies.
            index = (bundle_dir/"Packages").read_text(encoding="utf-8")
            listed = set()
            for record in index.strip().split("\n\n"):
                fields = dict(re.findall(r"^([\w-]+): (.+)$", record, re.M))
                name = fields["Filename"].removeprefix("./")
                if fields["Architecture"] not in ("all", "arm64") or hashes.get(name) != fields["SHA256"]:
                    problems.append(f"APT 索引与包不符 {name}")
                listed.add(name)
            if listed != {k for k in hashes if k.startswith(("apt_arm64/", "debs/dcgm/"))}:
                problems.append("APT 索引不完整")
            if (bundle_dir/"fp4_kernel.txt").read_bytes() != (REPO_ROOT/"configs/fp4_kernel.txt").read_bytes():
                problems.append("FP4 内核版本不符")
            for helper in ("apt_offline.sh", "install_on_gb300.sh"):
                if (bundle_dir/helper).read_bytes() != (REPO_ROOT/"scripts"/helper).read_bytes():
                    problems.append(f"安装脚本版本不符 {helper}")
            if not problems:
                sp.run(["bash", str(REPO_ROOT/"scripts/apt_offline.sh"), "check", str(bundle_dir)],
                       stdout=sp.DEVNULL, check=True)
        except (KeyError, OSError, ValueError, sp.CalledProcessError) as exc:
            problems.append(f"无法离线解析 ARM64 依赖 {exc}")
    req_ok = all(it["present"] for it in report["items"] if it["required"])
    hash_ok = report["sha256_ok"] is not False
    report["ready"] = (req_ok and not problems and report["hpc_deliverable_ok"] and hash_ok and bool(required_dcgm)
                       and not report["dcgm_missing"] and not report["apt_missing"]
                       and (bundle_dir / "install_on_gb300.sh").is_file())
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
        elif k == "PROBE_FILE":
            info.setdefault("probe_files", []).append(v)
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
           os.environ.get("NVDEBUG_BIN", "nvdebug"),
           str(REPO_ROOT/"tools"), str(site["imex_channel"]),
           site["hpc_image"] or os.environ.get("GB300_HPC_IMAGE", ""),
           site["pytorch_image"] or os.environ.get("GB300_PYTORCH_IMAGE", ""),
           *(f"{entry['path']}/probe.bin" for entry in site["fio_dirs"])]
    if not local:
        cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "ConnectTimeout=8", f"{user}@{host}", shlex.join(cmd)]
    try:
        res = sp.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0:
            return {"host": host, "reachable": False, "error": (res.stderr or res.stdout).strip()[:160]}
        parsed = _parse_kv_output(res.stdout)
        parsed["host"] = host
        parsed["reachable"] = True
        return parsed
    except Exception as exc:
        return {"host": host, "reachable": False, "error": str(exc)[:160]}


def evaluate_modules(probes, site, local=False):
    from gb300 import disks, extras, power, rack
    online = [p for p in probes if p.get("reachable")]
    expected = 1 if local else site["trays"]
    if (len(online) != expected or len(probes) != len(online)
            or len({p.get("BOOT") for p in online if p.get("BOOT")}) != expected):
        return {m: ("BLOCKED", "托盘数量、连通性或启动 ID 不符合清单") for m in runner.MODULES}
    missing = {m[:2]: set() for m in runner.MODULES}

    def require(mods, cond, item):
        if not cond:
            for m in mods.split():
                missing[m].add(item)

    if not local and hasattr(os, "geteuid") and os.geteuid() == 0:
        require("00 02 03", online[0].get("DCGM_ROOT") == "1", "主控 nv-hostengine 未配置 root MPI")
    if not local and os.name == "posix":
        require("00 01 02 03 04 09", online[0].get("BOOT") == Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "主控必须是 T01")
    use_hpc_image = site["hpc_image"] or os.environ.get("GB300_HPC_IMAGE")
    for p in online:
        for tool in ("ib_write_bw", "ib_read_lat"):
            require("08 09", p.get("CUDA_" + tool) == "1", tool + " 缺少 CUDA")
            if any(r.get("use_cuda_dmabuf") for r in site["network"]):
                require("08 09", p.get("DMABUF_" + tool) == "1", tool + " 缺少 DMA-BUF")
        require("00 03 04 07 09", len(set(p.get("probe_files", []))) == 3, "逐盘 probe.bin 未就绪")
        nvme = json.loads(p.get("NVME") or "{}")
        require("00 07 09", len(nvme) == 3 and set(nvme) == {d.get("device") for d in site["fio_dirs"]}
                and all(fw and site["firmware"].get(name) == fw for name, fw in nvme.values()),
                "NVMe 盘位、型号和固件基线")
        cmds = p["cmds"]
        require("00 01 02 03 04 08 09", "nvidia-smi" in cmds and
                p.get("GPU_COUNT") == str(site["gpus_per_tray"]), "GPU 数量/驱动")
        require("00 01 02 03 04 05 06 07 08 09", p.get("ARCH") == "aarch64" and
                p.get("PAGESIZE") == str(site["page_size"]), "架构/页大小")
        require("00 01 02 03 04 09", p.get("IMEX_DEVICE") == "1" and
                all(p["services"].get(s) == "active" for s in ("nvidia-imex", "nvidia-dcgm", "nvidia-persistenced"))
                and "nvidia-imex-ctl" in cmds, "IMEX 通道/服务或 DCGM 服务")
        require("00 02 03 04", p.get("MULTINODE_PLUGIN") == "1", "DCGM 多节点插件")
        require("00 01 02 03 04 09", bool(p.get("DCGM_VER", "").strip()), "dcgmi 无法连接 nv-hostengine")
        for mods, tools in (("00 01 02 03 04 09", ["dcgmi", "mpirun", "nvcc"]),
                            ("00 03 04 09", ["ipmitool", "nvme", "fio", "lsblk", "findmnt"]),
                            ("00 08 09", ["lspci", "rdma", "ip", "ibv_devinfo", "ethtool"]),
                            ("07", ["nvme", "fio", "lsblk", "findmnt"]),
                            ("03 04 05 06", ["stress-ng", "setsid"]),
                            ("05 06", ["numactl"]), ("06", [site["stream_bin"]]),
                            ("08 09", ["ping", "iperf3", "ib_write_bw", "ib_read_lat"]),
                            ("01 02", ["nvbandwidth"])):
            for tool in tools:
                require(mods, tool in cmds, tool)
        require("01 02 03 04 05 06", p.get("DMESG_READ") == "1", "dmesg 读取权限")
        hpc = {"hpl-mxp.sh", "stream-gpu-test.sh", "gemm_tests.sh", "nccl_tests.sh",
               "nvshmem_device_tests.sh", "gemm_parse_results.sh"}
        require("00 01 02 04 09", p.get("HPC_IMAGE") == "1" if use_hpc_image else hpc <= p["files"],
                "HPC ARM64 镜像不可用" if use_hpc_image else "原生 HPC 套件不完整")
        for mod, helper in (("05", "cpu_fma_fp64.c"), ("00 01 03 04", "gpu_gemm_bench.py")):
            src = REPO_ROOT/"tools"/helper
            require(mod, src.is_file() and p.get(helper) == hashlib.sha256(src.read_bytes()).hexdigest(),
                    f"{helper} 路径或版本")
        require("05", {"gcc", "taskset"} <= cmds, "FMA 编译器/绑核")
        require("01", site["cutlass_bin"] in cmds, "FP4 CUTLASS profiler")
        torch_key = "TORCH_IMAGE" if site["pytorch_image"] or os.environ.get("GB300_PYTORCH_IMAGE") else "PYTORCH"
        require("00 01 03 04", p.get(torch_key) == "1", "分布式 PyTorch / FP8")
    require("00 09", site["rack_id"] and site["power_modules"] and all(site["firmware"].get(k) for k in
            ("bios", "bmc", "driver", "vbios", "imex", "ofed", "nvlink", "oob", "cx8", "bf3", "psu")) and
            (site["nmx_url"] or os.access(site["rack_probe"], os.X_OK)), "管理采集与固件基线")
    require("00", all(site["manual_evidence"].get(k) for k in rack.MANUAL_KEYS), "人工证据编号")
    require("03 04", not power.meter_requirements(site), "功耗、液冷和冗余监控")
    if not local:
        for i, meter in enumerate(site["meters"]):
            try:
                faults = power.meter_faults(meter, power.sample(meter, site["ca_file"]))
                require("03 04", not faults, f"仪表 {i} 越界 {faults}")
            except (ValueError, OSError, KeyError, TypeError, IndexError, http.client.HTTPException) as exc:
                require("03 04", False, f"仪表 {i} 无法采集 {type(exc).__name__}")
    for mods, check in (("00 03 04 07 09", disks.targets), ("00 08 09", extras.network_plan)):
        try:
            check(site)
        except (ValueError, KeyError, TypeError) as exc:
            require(mods, False, str(exc))
    return {m: ("BLOCKED", "、".join(sorted(missing[m[:2]]))) if missing[m[:2]]
            else ("READY", "本机依赖就绪，未检查整柜" if local else "预检就绪，启动实测见 00") for m in runner.MODULES}


def run_preflight(mode="all", bundle_dir=None, force_local=False, verify_hash=False, json_out=""):
    hosts_path = Path(os.environ.get("HOSTS_FILE", REPO_ROOT / "configs" / "hosts.txt")).resolve()
    site_path = Path(os.environ.get("ACCEPT_CONFIG", REPO_ROOT / "configs" / "site.json")).resolve()
    b_dir = Path(bundle_dir or os.environ.get("OFFLINE_BUNDLE_DIR", REPO_ROOT / "offline_bundle")).resolve()
    hpc_dir = os.environ.get("HPC_BENCH_DIR", "/opt/hpc-benchmarks")
    ssh_user = os.environ.get("SSH_USER") or getpass.getuser()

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
        b_rep = check_bundle(b_dir, verify_hash=verify_hash or mode == "bundle")
        summary["bundle"] = b_rep
        if not b_rep["exists"]:
            print("  - 状态             : 未发现本地 offline_bundle 目录")
            print("  - 说明             : 若被测机柜已预装软件或已导入容器镜像可忽略；如需在有网机下载离线包，请运行:")
            print("                       bash scripts/download_offline_deps.sh --all-with-images")
            if mode == "bundle":
                overall_ok = False
        else:
            for it in b_rep["items"]:
                tag = "OK  " if it["present"] else ("MISS" if it["required"] else "OPT ")
                sz = f"({it['size_human']})" if it["present"] else ""
                print(f"  - [{tag}] {it['key']:<20} {sz:<12} {it['description']}")
            hpc_tag = "OK" if b_rep["hpc_deliverable_ok"] else "MISS"
            print(f"  - [{hpc_tag:<4}] HPC-Benchmarks ARM64 镜像")
            print(f"  - [INFO] Ubuntu 24.04 ARM64 工具 deb 缓存: {b_rep['apt_debs_count']} 个包 "
                  f"(已覆盖 {len(b_rep['apt_matched'])}/{len(APT_EXPECTED_PKGS)}: {', '.join(b_rep['apt_matched']) or '无'})")
            if b_rep["sha256_ok"] is not None:
                print(f"  - [{'OK' if b_rep['sha256_ok'] else 'FAIL'}] SHA256SUMS 完整性校验")
            for key in ("apt_missing", "dcgm_missing", "sha256_errors", "content_errors"):
                if b_rep.get(key):
                    print(f"  - {key}: {b_rep[key]}")
            if (mode == "bundle" or verify_hash) and not b_rep["ready"]:
                overall_ok = False

    # 3. Live host / cluster probe
    if mode in ("all", "cluster") and os.name == "posix":
        use_local = force_local or not hosts or is_example_hosts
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
                         "nvme", "fio", "iperf3", "ib_write_bw", "ib_read_lat", "ipmitool", "docker")
            present_t = [t for t in key_tools if all(t in p["cmds"] for p in online)]
            missing_t = [t for t in key_tools if not all(t in p["cmds"] for p in online)]
            print(f"  - 已就绪命令       : {', '.join(present_t) if present_t else '无'}")
            print(f"  - 未检出命令: {', '.join(missing_t) if missing_t else '全部齐全'}")
            image = site["hpc_image"] or os.environ.get("GB300_HPC_IMAGE")
            if image:
                count = sum(p.get("HPC_IMAGE") == "1" for p in online)
                print(f"  - HPC-Benchmarks   : {image} 已就绪 {count}/{len(targets)} 台")
            else:
                print(f"  - HPC-Benchmarks   : 使用原生套件 {hpc_dir}")

        mod_status = evaluate_modules(probes, site, local=use_local)
        if (offline or not tools_ok or not py_ok or not all(local_bins.values()) or
                any(row[0] != "READY" for row in mod_status.values()) or (use_local and not force_local)):
            overall_ok = False
        summary["modules"] = {k: {"status": v[0], "detail": v[1]} for k, v in mod_status.items()}
        print("\n[4] 10 大验收模块就绪度评估")
        for mod in runner.MODULES:
            st, detail = mod_status[mod]
            print(f"  - {mod:<16} [{st:<7}] {detail}")
    elif mode in ("all", "cluster"):
        overall_ok = False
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
