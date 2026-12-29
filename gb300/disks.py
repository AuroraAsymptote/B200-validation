"""One test file, mounted filesystem and physical namespace per approved slot."""
import json
import re

from gb300 import checks as ck


def targets(site):
    rows = site["fio_dirs"]
    if len(rows) != 3 or {row.get("slot") for row in rows} != {"D0", "D1", "D2"}:
        raise ValueError("需要 D0/D1 两块数据盘和 D2 系统盘")
    if len({row["device"] for row in rows}) != 3 or len({row["path"] for row in rows}) != 3:
        raise ValueError("重复设备或路径")
    for row in rows:
        if not re.fullmatch(r"/dev/nvme\d+n\d+", row["device"]):
            raise ValueError("device 需指定完整 NVMe 命名空间")
        if not re.fullmatch(r"/[A-Za-z0-9_./-]+", row["path"]) or ".." in row["path"].split("/"):
            raise ValueError("测试目录路径不安全")
        flag = row.get("allow_write", False)
        if type(flag) is not bool or (row["slot"] == "D2" and flag):
            raise ValueError("仅数据盘可显式授权写入")
    if len({re.match(r"/dev/nvme\d+", row["device"])[0] for row in rows}) != 3:
        raise ValueError("同一控制器不能占多个盘位")
    return sorted(rows, key=lambda r: r["slot"])


def inventory(run, host, raw):
    try:
        devices = json.loads(raw)["Devices"]
        parsed = {d["DevicePath"]: [str(d["SerialNumber"]).strip(), str(d["ModelNumber"]).strip(),
                                    int(d["PhysicalSize"]), str(d.get("Firmware") or d.get("FirmwareRevision") or "").strip()] for d in devices}
        rows = targets(run.site)
        if (len(devices) != 3 or set(parsed) != {r["device"] for r in rows}
                or len({v[0] for v in parsed.values()}) != 3 or not all(v[0] for v in parsed.values())):
            raise ValueError("盘数、序列号或设备映射异常")
        for row in rows:
            device = row["device"]
            sn, model, capacity, fw = parsed[device]
            tb = capacity / 1e12
            expected = 1.92 if row["slot"] == "D2" else 3.84
            if abs(tb - expected) > 0.02 or not model or not fw or fw != run.site["firmware"].get(model):
                raise ValueError(f"{device} {sn} 容量或固件不匹配 {tb} TB {model} {fw}")
            run.metric("10_storage", host, device, "capacity_tb", round(tb, 4), "TB", note=f"{model} {sn}")
            run.metric("10_storage", host, device, "slot", row["slot"])
        run.snapshot.setdefault(host, {})["drives"] = parsed
        run.add(host, "nvme_inventory", ("PASS", "容量、序列号、固件和槽位已核对"))
        return rows
    except (KeyError, TypeError, ValueError) as exc:
        run.add(host, "nvme_inventory", ("INCOMPLETE", str(exc)))
        return []


# cd into the checked directory. Relative I/O stays pinned to this mount.
GUARD = r'''
set -euo pipefail
base=$1; expected=$2; slot=$3
[[ -d "$base" && "$(realpath -e -- "$base")" == "$base" ]] || exit 31
cd -- "$base"
disk_of() {
    local src
    src=$(findmnt -nro SOURCE -T "$1")
    [[ -b "$src" ]] || return 1
    lsblk -srnpo NAME,TYPE "$src" | awk '$2=="disk" {print $1}' | sort -u
}
[[ "$(disk_of .)" == "$expected" ]] || exit 32
root_disk=$(disk_of /)
[[ "$root_disk" =~ ^/dev/nvme[0-9]+n[0-9]+$ ]] || exit 33
if [[ "$slot" == D2 ]]; then
    [[ "$root_disk" == "$expected" ]] || exit 34
else
    [[ "$root_disk" != "$expected" ]] || exit 35
fi
[[ -f probe.bin && ! -L probe.bin && -r probe.bin ]] || exit 36
[[ "$(stat -c %s probe.bin)" -ge 4294967296 && "$(disk_of probe.bin)" == "$expected" ]] || exit 37
(( $(stat -c %b probe.bin) * 512 >= 4294967296 )) || exit 37
# Linux counts completed reads in 512-byte sectors. Preallocation alone can return zeros.
sectors="/sys/class/block/${expected##*/}/stat"
read -r _ _ before _ < "$sectors"
check_read() {
    read -r _ _ after _ < "$sectors"
    echo "namespace=${expected} read_sectors_delta=$((after-before))" >&2
    (( after - before >= 8388608 )) || { echo "NVMe 实读不足 4 GiB" >&2; exit 40; }
}
'''

READ = GUARD + r'''
fio --readonly --allow_file_create=0 --filename=probe.bin --output-format=json \
    --ioengine=libaio --direct=1 --size=4G --group_reporting \
    --name=read --rw=read --bs=1M --iodepth=32 \
    --name=randread --stonewall --rw=randread --bs=4k --iodepth=64 --runtime=30 --time_based
check_read
'''

WRITE = GUARD + r'''
[[ "$slot" == D0 || "$slot" == D1 ]] || exit 38
[[ $(df -PB1 . | awk 'NR==2 {print $4}') -ge 8589934592 ]] || exit 39
dir=$(mktemp -d ./gb300.XXXXXXXX)
trap 'rm -f -- "$dir/probe"; rmdir -- "$dir"' EXIT
fio --output-format=json --filename="$dir/probe" --ioengine=libaio --direct=1 \
    --size=4G --group_reporting \
    --name=write --rw=write --bs=1M --iodepth=32 --verify=crc32c --do_verify=1 --verify_state_save=0 \
    --name=read --stonewall --rw=read --bs=1M --iodepth=32 \
    --name=randread --stonewall --rw=randread --bs=4k --iodepth=64 --runtime=30 --time_based \
    --name=randwrite --stonewall --rw=randwrite --bs=4k --iodepth=64 --runtime=30 --time_based
check_read
'''

BURN = GUARD + r'''
fio --readonly --allow_file_create=0 --filename=probe.bin --name=burn_ro \
    --ioengine=libaio --direct=1 --size=4G --rw=randread --bs=64k --iodepth=32 \
    --time_based --runtime="$4" --output-format=json
check_read
'''
