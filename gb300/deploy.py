"""T01 checks the rack first, then streams only missing components over SSH."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import tarfile

from .acceptance import REPO_ROOT, hosts_from
from .preflight import IMAGES

SOURCES = {"stream": ["STREAM-6703f75"], "nvbandwidth": ["argparse-v3.2", "nvbandwidth-v1.0.0"],
           "perftest": ["perftest-24.01.0"], "cutlass_profiler": ["cutlass-v4.9.1"]}
HELPERS = ("gpu_gemm_bench.py", "cpu_fma_fp64.c")
META = ("install_on_gb300.sh", "apt_offline.sh", "fp4_kernel.txt", "Packages")

# Only these two helpers are executed from the project directory on workers.
WORKER = r'''
dest=$1/tools
shift
tmp=$(mktemp -d /opt/.gb300-test.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
tar --no-same-owner -xf -
if [[ $1 == --check-only ]]; then
    sha256sum --quiet -c SHA256SUMS
    for f in tools/*; do
        if ! cmp -s "$f" "$dest/${f##*/}"; then echo 'NEED helpers'; break; fi
    done
    bash install_on_gb300.sh --check-only
else
    bash install_on_gb300.sh
    mkdir -p "$dest"
    for f in tools/*; do
        cmp -s "$f" "$dest/${f##*/}" || install -m 644 "$f" "$dest/"
    done
fi
'''
IDENTITY = 'echo "BOOT $(cat /proc/sys/kernel/random/boot_id)"\n'


def send_bundle(pipe, bundle, needs):
    sums = {path: digest for digest, path in
            (line.split() for line in (bundle/"SHA256SUMS").read_text().splitlines())}
    files = list(META)
    files.extend("images/" + f for f in IMAGES if f in needs)
    files.extend("sources/" + f + ".tar.gz" for k in SOURCES if k in needs for f in SOURCES[k])
    packages = {item[4:] for item in needs if item.startswith("deb:")}
    if packages:
        files.extend(p for p in sums if re.fullmatch(r"(apt_arm64|debs/dcgm)/[^/]+\.deb", p)
                     and Path(p).name.split("_")[0] in packages)
    manifest = "".join(f"{sums[p]}  {p}\n" for p in files).encode()
    with tarfile.open(fileobj=pipe, mode="w|", bufsize=1024*1024) as tar:
        tar.copybufsize = 1024*1024
        for name in HELPERS:
            tar.add(REPO_ROOT/"tools"/name, "tools/"+name)
        for path in files:
            tar.add(bundle/path, path, recursive=False)
        entry = tarfile.TarInfo("SHA256SUMS")
        entry.size = len(manifest)
        tar.addfile(entry, io.BytesIO(manifest))


def tray(index, host, user, bundle, root_mpi, log, needs=None):
    check = needs is None
    args = ["--check-only"] if check else []
    if index == 1:
        script = 'exec bash "$@"'
        args.insert(0, str(bundle/"install_on_gb300.sh"))
        if root_mpi:
            args.append("--dcgm-root")
    else:
        script = WORKER
        args = [str(REPO_ROOT), "--check-only" if check else "--install"]
    cmd = ([] if user == "root" else ["sudo", "-n"]) + ["bash", "-ec", IDENTITY+script, "_", *args]
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15", user+"@"+host, shlex.join(cmd)]
    with log.open("w") as out, sp.Popen(ssh, stdin=sp.PIPE, stdout=out, stderr=sp.STDOUT) as proc:
        try:
            with proc.stdin:
                if index != 1:
                    send_bundle(proc.stdin, bundle, needs or set())
        except BrokenPipeError:
            pass
        code = proc.wait()
    output = log.read_text(errors="replace")
    boot = re.search(r"^BOOT (\S+)$", output, re.M)
    done = "安装检查完成" if check else "安装完成，请在主控执行整柜预检。"
    if code or not boot or done not in output.splitlines():
        raise ValueError(output.strip().split("\n")[-1][:200] or "未收到完成标志")
    items = set(re.findall(r"^NEED (\S+)$", output, re.M))
    items.update("deb:" + p for p in re.findall(r"^DEB (\S+)$", output, re.M))
    return boot[1], items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="仅列出缺项")
    parser.add_argument("--dcgm-root", action="store_true", help="仅 T01 启用 DCGM root MPI")
    opts = parser.parse_args()
    hosts = hosts_from(Path(os.environ["HOSTS_FILE"]).read_text(encoding="utf-8-sig"))
    user = os.environ["SSH_USER"]
    if not re.fullmatch(r"[a-zA-Z_][\w.-]*", user) or any(h.startswith("192.0.2.") for h in hosts):
        raise ValueError("请核对 SSH_USER 并替换 hosts.txt 中全部示例地址")
    bundle = Path(os.environ["OFFLINE_BUNDLE_DIR"]).resolve()
    for name in ("install_on_gb300.sh", "apt_offline.sh", "fp4_kernel.txt"):
        original = REPO_ROOT/("configs" if name == "fp4_kernel.txt" else "scripts")/name
        if original.read_bytes() != (bundle/name).read_bytes():
            raise ValueError(f"离线包 {name} 与程序版本不符，请按手册重建索引和校验清单")
    logs = Path(os.environ["REPORT_DIR"])/("deploy_"+os.environ["SESSION_ID"])
    logs.mkdir(parents=True, exist_ok=True, mode=0o700)
    print(f"部署日志 {logs}", flush=True)
    boot_ids, plans = {}, {}
    for check in (True, False):
        stage = "检查" if check else "部署"
        failed = []
        with ThreadPoolExecutor(max_workers=18 if check else 4) as pool:
            jobs = {}
            for i, host in enumerate(hosts, 1):
                if not check and not plans[i]:
                    continue
                log = logs/f"T{i:02d}_{stage}.log"
                job = pool.submit(tray, i, host, user, bundle, opts.dcgm_root, log, plans.get(i))
                jobs[job] = (i, host)
            for job in as_completed(jobs):
                i, host = jobs[job]
                try:
                    boot_ids[i], plans[i] = job.result()
                    status = "完成"
                    if check:
                        items = sorted(p for p in plans[i] if not p.startswith("deb:"))
                        status = "待补 " + ", ".join(items) if items else "已就绪，跳过"
                except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
                    failed.append(f"T{i:02d}")
                    status = f"失败 {exc}"
                print(f"[{stage}] T{i:02d} {host}  {status}", flush=True)
        if failed:
            print(f"{stage}失败 {', '.join(sorted(failed))}。" + ("未开始安装。" if check else "排除问题后重跑部署。"))
            return 1
        if check:
            if boot_ids[1] != Path("/proc/sys/kernel/random/boot_id").read_text().strip() or len(set(boot_ids.values())) != 18:
                raise ValueError("首行必须是当前 T01，且 18 行要指向不同的托盘。未开始安装。")
            count = sum(bool(v) for v in plans.values())
            print(f"检查完成 18/18，{count} 台需补齐，{18-count} 台已就绪。", flush=True)
            if opts.check_only:
                return 0
    print("整柜部署完成 18/18。请在 T01 核对现场配置，确认可以开测后执行 bash run_gb300.sh --start。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
