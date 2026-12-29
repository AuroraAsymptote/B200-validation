"""Authoritative GB300 NVL72 theoretical peaks, review thresholds, and module directory names."""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPECS_JSON_PATH = REPO_ROOT / "configs" / "gb300_theoretical_specs.json"

# Intuitive, human-readable directory names per test module (pure ASCII for tool safety)
MODULE_META = {
    "00_env": {
        "dir_prefix": "00_env_inventory",
        "title": "环境清点与固件基线",
        "focus": "18托盘软硬件清点、BIOS/VBIOS/网卡固件一致性、72卡同域Fabric与IMEX就绪",
    },
    "01_gpu": {
        "dir_prefix": "01_gpu_compute_hbm",
        "title": "GPU体检、极限算力与HBM",
        "focus": "DCGM L1/L4体检、fp64emu2/TF32/BF16/FP8/FP4极限算力、HBM3e与C2C带宽、单托盘及72卡HPL-MxP",
    },
    "02_comm_nvlink": {
        "dir_prefix": "02_nvlink_collective",
        "title": "NVLink全互联与集合通信",
        "focus": "单托盘CE/SM P2P、72卡5112对MNNVBandwidth、NCCL集合通信(NVLS)、NVSHMEM与NVLoom压力",
    },
    "03_power": {
        "dir_prefix": "03_peak_power_thermal",
        "title": "整柜峰值功耗与液冷散热",
        "focus": "targeted_power、mnubergemm脉冲与72卡持续GEMM/AllReduce、1Hz温控/降频遥测与PDU/CDU读数",
    },
    "04_burnin_12h": {
        "dir_prefix": "04_burnin_stability",
        "title": "整柜长稳综合压测与恢复复验",
        "focus": "GPU+NVSwitch+Grace_CPU+LPDDR5X+NVMe整柜并发长稳烤机、全量硬件误码差分与烤机后精度复验",
    },
    "05_cpu": {
        "dir_prefix": "05_cpu_compute",
        "title": "Grace_CPU单核FMA与全核压测",
        "focus": "36颗Grace分路单核FP64 SIMD FMA极限吞吐、2592核逐核校验与全核stress-ng矩阵压测与EDAC/RAS监控",
    },
    "06_memory": {
        "dir_prefix": "06_memory_bandwidth",
        "title": "LPDDR5X主存带宽与校验",
        "focus": "整托盘及分路本地/跨路STREAM Triad固定满核带宽、80%容量VM数据校验与EDAC UE",
    },
    "07_storage": {
        "dir_prefix": "07_nvme_storage",
        "title": "NVMe_Gen5存储健康与读写",
        "focus": "36块E1.S与18块M.2容量、PCIe Gen5x4(32GT/s)协商速率、SMART健康与fio读写带宽/IOPS",
    },
    "08_network": {
        "dir_prefix": "08_external_network_rdma",
        "title": "CX8_RDMA与BF3外部网络",
        "focus": "72张CX-8(800G)单轨及多轨并发GPUDirect RDMA吞吐/8B延迟、BF3(2x200G)TCP吞吐、FEC与掉链差分",
    },
    "09_recovery": {
        "dir_prefix": "09_reboot_recovery",
        "title": "整柜重启恢复核查",
        "focus": "授权整柜重启后18托盘boot_id更新、72卡UUID零丢失及Fabric/IMEX自动恢复一致性",
    },
}


def load_specs():
    return json.loads(SPECS_JSON_PATH.read_text(encoding="utf-8"))


def module_dir_prefix(module: str) -> str:
    return MODULE_META.get(module, {}).get("dir_prefix", module)


def module_title(module: str) -> str:
    return MODULE_META.get(module, {}).get("title", module)
