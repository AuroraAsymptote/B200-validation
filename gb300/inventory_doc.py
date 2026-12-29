"""Build structured hardware/software version & model inventory dossiers from 00_env logs."""
import csv
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def _read(folder: Path, name: str) -> str:
    p = folder / name
    return p.read_text(encoding="utf-8", errors="replace").strip() if p.is_file() else ""


def _kv_lines(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _colon_lines(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            k_s = k.strip()
            if k_s not in out:
                out[k_s] = v.strip()
    return out


def _parse_gpu_xml_details(xml_text: str) -> list:
    if not xml_text or "<" not in xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    cards = []
    drv = (root.findtext("driver_version") or "").strip()
    cuda_v = (root.findtext("cuda_version") or "").strip()
    for idx, g in enumerate(root.findall("gpu")):
        fab = g.find("gpu_fabric") if g.find("gpu_fabric") is not None else g.find("fabric")
        f_state = (fab.findtext("state") if fab is not None else "") or "N/A"
        f_status = (fab.findtext("status") if fab is not None else "") or "N/A"
        c_uuid = ""
        if fab is not None:
            c_uuid = (fab.findtext("cluster_uuid") or fab.findtext("clusterUuid") or "").strip()
        pwr = g.find("gpu_power_readings") or g.find("power_readings")
        p_lim = ""
        if pwr is not None:
            p_lim = (pwr.findtext("current_power_limit") or pwr.findtext("power_limit")
                     or pwr.findtext("default_power_limit") or "").strip()
        fb = g.find("fb_memory_usage")
        mem_tot = (fb.findtext("total") if fb is not None else "") or ""
        cards.append({
            "index": idx,
            "bdf": g.attrib.get("id", ""),
            "model": (g.findtext("product_name") or "").strip(),
            "arch": (g.findtext("product_architecture") or "").strip(),
            "uuid": (g.findtext("uuid") or "").strip(),
            "serial": (g.findtext("serial") or "").strip() or "N/A",
            "board_part_number": (g.findtext("board_part_number") or "").strip() or "N/A",
            "vbios": (g.findtext("vbios_version") or "").strip(),
            "inforom": (g.findtext("inforom_version/img_version") or "").strip(),
            "mem_total": mem_tot.strip(),
            "power_limit": p_lim,
            "fabric_state": f_state.strip(),
            "fabric_status": f_status.strip(),
            "cluster_uuid": c_uuid or "N/A",
            "driver_version": drv,
            "cuda_version": cuda_v,
        })
    return cards


def build_inventory_dossier(run) -> Path:
    """Extract full hardware models, serials & software/firmware versions across all trays."""
    trays_data = []
    gpu_rows = []
    nic_rows = []
    nvme_rows = []
    asset_csv_rows = []

    for idx, h in enumerate(run.hosts):
        tray_tag = f"T{idx + 1:02d}"
        f = run.folder(h)
        online = h in run.online

        os_kv = _kv_lines(_read(f, "os.log").replace('"', ""))
        os_name = os_kv.get("PRETTY_NAME") or os_kv.get("NAME") or ("离线" if not online else "N/A")
        kernel = _read(f, "kernel.log") or "N/A"
        pagesize = _read(f, "page_size.log") or "N/A"

        bios_kv = _kv_lines(_read(f, "bios_sysfs.log"))
        sw_kv = _kv_lines(_read(f, "sw_versions.log"))
        svc_kv = _kv_lines(_read(f, "services.log"))
        lscpu_kv = _colon_lines(_read(f, "lscpu.log"))
        bmc_kv = _colon_lines(_read(f, "bmc_info.log"))

        mem_raw = _read(f, "meminfo.log")
        mm = re.search(r"MemTotal:\s+(\d+)", mem_raw)
        mem_gib = round(int(mm[1]) / 2**20, 1) if mm else 0.0

        inv_csv = list(csv.reader(_read(f, "inventory.csv").splitlines(), skipinitialspace=True))
        xml_cards = _parse_gpu_xml_details(_read(f, "fabric.xml"))

        # Parse active NVLink count per GPU
        links_txt = _read(f, "links.log")
        nvl_per_gpu = {}
        nvl_rate = ""
        cur_g = None
        for line in links_txt.splitlines():
            gm = re.match(r"GPU\s+(\d+):", line.strip())
            if gm:
                cur_g = int(gm[1])
                nvl_per_gpu.setdefault(cur_g, 0)
            elif cur_g is not None and "Link" in line:
                rm = re.search(r"([\d.]+)\s*GB/s", line, re.I)
                if rm and float(rm[1]) > 0:
                    nvl_per_gpu[cur_g] = nvl_per_gpu.get(cur_g, 0) + 1
                    nvl_rate = f"{rm[1]} GB/s"

        driver_ver = (inv_csv[0][4].strip() if inv_csv and len(inv_csv[0]) >= 5
                      else (xml_cards[0]["driver_version"] if xml_cards else "N/A"))
        vbios_set = sorted({r[5].strip() for r in inv_csv if len(r) >= 6 and r[5].strip()})
        vbios_ver = "/".join(vbios_set) if vbios_set else (xml_cards[0]["vbios"] if xml_cards else "N/A")

        nvcc_txt = _read(f, "nvcc.log")
        cm = re.search(r"release\s+([\d.]+)", nvcc_txt)
        cuda_ver = cm[1] if cm else (xml_cards[0]["cuda_version"] if xml_cards and xml_cards[0]["cuda_version"] else sw_kv.get("cuda_driver", "N/A"))

        dcgm_txt = _read(f, "dcgm.log")
        dm = re.search(r"Version\s*:\s*([\d.]+)|\b(4\.\d+(?:\.\d+)?)\b", dcgm_txt)
        dcgm_ver = (dm[1] or dm[2]) if dm else sw_kv.get("dcgm_ver", "N/A")

        bmc_ver = bmc_kv.get("Firmware Revision") or sw_kv.get("bmc_fw", "N/A")
        cpu_model = (lscpu_kv.get("Model name") or lscpu_kv.get("BIOS Model name")
                     or lscpu_kv.get("Architecture") or "N/A")
        cpu_arch = lscpu_kv.get("Architecture") or sw_kv.get("arch", "N/A")
        cpu_sockets = lscpu_kv.get("Socket(s)") or "N/A"
        cpu_cores = lscpu_kv.get("CPU(s)") or "N/A"
        numa_nodes = lscpu_kv.get("NUMA node(s)") or "N/A"

        tray_rec = {
            "tray": tray_tag,
            "host": h,
            "online": online,
            "product_name": bios_kv.get("product_name") or bios_kv.get("board_name") or "N/A",
            "sys_vendor": bios_kv.get("sys_vendor") or "N/A",
            "product_serial": bios_kv.get("product_serial") or sw_kv.get("product_serial") or "N/A",
            "bios_version": bios_kv.get("bios_version") or "N/A",
            "bios_date": bios_kv.get("bios_date") or "N/A",
            "bmc_firmware": bmc_ver,
            "os": os_name,
            "kernel": kernel,
            "arch": cpu_arch,
            "page_size": pagesize,
            "cpu_model": cpu_model,
            "cpu_sockets": cpu_sockets,
            "cpu_cores": cpu_cores,
            "numa_nodes": numa_nodes,
            "mem_gib": mem_gib,
            "gpu_count": len(inv_csv) or len(xml_cards),
            "gpu_model": (inv_csv[0][2].strip() if inv_csv and len(inv_csv[0]) >= 3
                          else (xml_cards[0]["model"] if xml_cards else "N/A")),
            "driver_version": driver_ver,
            "cuda_version": cuda_ver,
            "vbios_version": vbios_ver,
            "dcgm_version": dcgm_ver,
            "imex_version": sw_kv.get("imex_ver") or "N/A",
            "imex_service": svc_kv.get("nvidia-imex") or "N/A",
            "persistenced_service": svc_kv.get("nvidia-persistenced") or "N/A",
            "dcgm_service": svc_kv.get("nvidia-dcgm") or "N/A",
            "doca_ofed_version": sw_kv.get("ofed_ver") or sw_kv.get("mlx5_ver") or "N/A",
            "openmpi_version": sw_kv.get("mpi_ver") or "N/A",
            "container_runtime": sw_kv.get("container_ver") or "N/A",
        }
        trays_data.append(tray_rec)
        asset_csv_rows.append({
            "tray": tray_tag, "host": h, "component_type": "COMPUTE_TRAY",
            "slot": tray_tag, "model": tray_rec["product_name"],
            "serial_or_uuid": tray_rec["product_serial"],
            "firmware_or_version": f"BIOS={tray_rec['bios_version']} BMC={bmc_ver}",
            "spec_summary": f"CPU={cpu_model} ({cpu_sockets}S/{cpu_cores}C) RAM={mem_gib}GiB OS={os_name} Kernel={kernel}",
        })

        # Per-GPU records
        max_g = max(len(inv_csv), len(xml_cards))
        for gi in range(max_g):
            c_row = inv_csv[gi] if gi < len(inv_csv) else []
            x_row = xml_cards[gi] if gi < len(xml_cards) else {}
            g_idx = int(c_row[0]) if len(c_row) >= 1 and c_row[0].strip().isdigit() else gi
            g_uuid = (c_row[1].strip() if len(c_row) >= 2 else x_row.get("uuid", "N/A"))
            g_model = (c_row[2].strip() if len(c_row) >= 3 else x_row.get("model", "N/A"))
            g_mem = (f"{c_row[3].strip()} MiB" if len(c_row) >= 4 else x_row.get("mem_total", "N/A"))
            g_vbios = (c_row[5].strip() if len(c_row) >= 6 else x_row.get("vbios", "N/A"))
            g_serial = x_row.get("serial", "N/A")
            g_part = x_row.get("board_part_number", "N/A")
            g_bdf = x_row.get("bdf", "N/A")
            g_plim = x_row.get("power_limit", "N/A")
            g_links = nvl_per_gpu.get(g_idx, "N/A")
            g_fab = f"{x_row.get('fabric_state', 'N/A')}/{x_row.get('fabric_status', 'N/A')}"
            g_cu = x_row.get("cluster_uuid", "N/A")
            g_rec = {
                "tray": tray_tag, "host": h, "gpu_index": g_idx, "model": g_model,
                "uuid": g_uuid, "serial": g_serial, "part_number": g_part, "bdf": g_bdf,
                "vbios": g_vbios, "visible_mem": g_mem, "power_limit": g_plim,
                "active_nvlinks": g_links, "nvlink_rate": nvl_rate or "N/A",
                "fabric": g_fab, "cluster_uuid": g_cu,
            }
            gpu_rows.append(g_rec)
            asset_csv_rows.append({
                "tray": tray_tag, "host": h, "component_type": "GPU",
                "slot": f"GPU{g_idx}", "model": g_model,
                "serial_or_uuid": f"SN={g_serial} UUID={g_uuid}",
                "firmware_or_version": f"VBIOS={g_vbios} Driver={driver_ver}",
                "spec_summary": f"Mem={g_mem} Limit={g_plim} NVLink={g_links} Fabric={g_fab}",
            })

        # Per-NIC records (from nic_fw.log + pci.log)
        pci_map = {}
        for pl in _read(f, "pci.log").splitlines():
            if "15b3:" in pl.lower() or "mellanox" in pl.lower() or "nvidia" in pl.lower():
                parts = pl.split(" ", 1)
                if len(parts) == 2 and ("network" in parts[1].lower() or "infiniband" in parts[1].lower() or "ethernet" in parts[1].lower()):
                    pci_map[parts[0].strip()] = parts[1].strip()
        for nl in _read(f, "nic_fw.log").splitlines():
            if " | fw=" not in nl:
                continue
            segs = [s.strip() for s in nl.split("|")]
            dev_name = segs[0]
            kv = dict(s.split("=", 1) for s in segs[1:] if "=" in s)
            bdf_short = re.sub(r"^0000:", "", kv.get("pci", ""))
            model_desc = kv.get("model") or pci_map.get(bdf_short) or pci_map.get(kv.get("pci", "")) or "Mellanox/NVIDIA SuperNIC"
            n_rec = {
                "tray": tray_tag, "host": h, "device": dev_name,
                "bdf": kv.get("pci", "N/A"),
                "model": model_desc,
                "fw_ver": kv.get("fw", "N/A"),
                "board_id": kv.get("board", "N/A"),
                "rate": kv.get("rate", "N/A"),
                "state": kv.get("state", "N/A"),
            }
            nic_rows.append(n_rec)
            asset_csv_rows.append({
                "tray": tray_tag, "host": h, "component_type": "NIC_DPU",
                "slot": dev_name, "model": model_desc,
                "serial_or_uuid": f"BoardID={n_rec['board_id']} BDF={n_rec['bdf']}",
                "firmware_or_version": f"FW={n_rec['fw_ver']}",
                "spec_summary": f"Rate={n_rec['rate']} State={n_rec['state']}",
            })

        # Per-NVMe records (merge nvme.json + nvme_sysfs.log)
        seen_nvme = set()
        nvme_json_txt = _read(f, "nvme.json")
        sysfs_nvme_map = {}
        for sl in _read(f, "nvme_sysfs.log").splitlines():
            if "|" not in sl:
                continue
            sparts = [x.strip() for x in sl.split("|")]
            if len(sparts) >= 7:
                sysfs_nvme_map[sparts[0]] = {
                    "model": sparts[1], "serial": sparts[2], "fw": sparts[3],
                    "speed": sparts[4], "width": sparts[5], "cap_tb": sparts[6],
                }
        if nvme_json_txt:
            try:
                for d in json.loads(nvme_json_txt).get("Devices", []):
                    dp = d.get("DevicePath", "")
                    ctrl_m = re.match(r"/dev/(nvme\d+)", dp)
                    cname = ctrl_m[1] if ctrl_m else dp
                    s_info = sysfs_nvme_map.get(cname, {})
                    sz_tb = round((d.get("PhysicalSize") or d.get("UsedBytes") or 0) / 1e12, 3)
                    rec = {
                        "tray": tray_tag, "host": h, "device": dp or f"/dev/{cname}",
                        "model": str(d.get("ModelNumber") or s_info.get("model") or "N/A").strip(),
                        "serial": str(d.get("SerialNumber") or s_info.get("serial") or "N/A").strip(),
                        "firmware": str(d.get("Firmware") or s_info.get("fw") or "N/A").strip(),
                        "capacity_tb": sz_tb or s_info.get("cap_tb", "N/A"),
                        "pcie_link": f"{s_info.get('speed', 'N/A')} {s_info.get('width', '')}".strip(),
                    }
                    nvme_rows.append(rec)
                    seen_nvme.add(cname)
            except Exception:
                pass
        for cname, s_info in sorted(sysfs_nvme_map.items()):
            if cname in seen_nvme:
                continue
            nvme_rows.append({
                "tray": tray_tag, "host": h, "device": f"/dev/{cname}",
                "model": s_info["model"], "serial": s_info["serial"], "firmware": s_info["fw"],
                "capacity_tb": s_info["cap_tb"],
                "pcie_link": f"{s_info['speed']} {s_info['width']}".strip(),
            })
        for nr in [r for r in nvme_rows if r["host"] == h]:
            asset_csv_rows.append({
                "tray": tray_tag, "host": h, "component_type": "NVME_SSD",
                "slot": nr["device"], "model": nr["model"],
                "serial_or_uuid": f"SN={nr['serial']}",
                "firmware_or_version": f"FW={nr['firmware']}",
                "spec_summary": f"Cap={nr['capacity_tb']}TB PCIe={nr['pcie_link']}",
            })

    # Version consistency summary across online trays
    online_trays = [t for t in trays_data if t["online"]]
    consistency = {}
    for key, label in (
        ("os", "操作系统版本"),
        ("kernel", "Linux 内核版本"),
        ("page_size", "内核页大小"),
        ("bios_version", "主板 BIOS 版本"),
        ("bmc_firmware", "BMC 固件版本"),
        ("gpu_model", "GPU 硬件型号"),
        ("driver_version", "NVIDIA GPU 驱动版本"),
        ("cuda_version", "CUDA 版本"),
        ("vbios_version", "GPU VBIOS 版本"),
        ("dcgm_version", "DCGM 版本"),
        ("imex_version", "IMEX 版本"),
        ("doca_ofed_version", "DOCA / OFED 网络驱动版本"),
    ):
        vals = sorted({str(t[key]) for t in online_trays if t.get(key) and t[key] != "N/A"})
        consistency[key] = {
            "label": label,
            "values": vals or ["未采集/N/A"],
            "consistent": len(vals) == 1 and len(online_trays) == run.trays and all(
                t.get(key) and t[key] != "N/A" for t in online_trays),
        }

    doc = {
        "session_id": run.session_id,
        "scope": "rack",
        "rack_id": run.site.get("rack_id"),
        "rack_devices": run.snapshot.get(run.hosts[0], {}).get("rack_serials", []),
        "run_name": run.name,
        "generated_at": run.started,
        "online_trays": len(online_trays),
        "expected_trays": run.trays,
        "total_gpus_detected": len(gpu_rows),
        "total_nics_detected": len(nic_rows),
        "total_nvmes_detected": len(nvme_rows),
        "version_consistency": consistency,
        "trays": trays_data,
        "gpus": gpu_rows,
        "nics": nic_rows,
        "nvmes": nvme_rows,
    }

    # Build Markdown dossier
    md = [
        "# NVIDIA GB300 NVL72 整柜软硬件型号、序列号与版本清册",
        "",
        f"- **采集会话**：`session_{run.session_id}` / `{run.name}`",
        f"- **在线计算托盘**：`{len(online_trays)} / {run.trays}` 台",
        f"- **已识别硬件总数**：GPU **`{len(gpu_rows)}`** 张 | RDMA/SuperNIC 设备 **`{len(nic_rows)}`** 个 | NVMe 硬盘 **`{len(nvme_rows)}`** 块",
        "",
        "## 一、整柜软件、驱动与固件版本基线总表",
        "",
        "| 软件 / 固件项 | 实测版本号 / 状态 | 跨托盘一致性 |",
        "|---|---|---|",
    ]
    for k, info in consistency.items():
        v_str = " ; ".join(info["values"])
        c_str = "一致" if info["consistent"] else "**不一致 [需复核]**"
        md.append(f"| {info['label']} | `{v_str}` | {c_str} |")
    if online_trays:
        t0 = online_trays[0]
        md.append(f"| OpenMPI / 容器运行时 | `MPI: {t0['openmpi_version']}` / `Container: {t0['container_runtime']}` | 已记录 |")
        md.append(f"| 关键守护服务 (首托盘示例) | `imex={t0['imex_service']}, dcgm={t0['dcgm_service']}, persistenced={t0['persistenced_service']}` | 详见第 2 表 |")

    md += [
        "",
        "## 二、计算托盘主机、CPU 与内存硬件明细",
        "",
        "| 托盘 | 主机名/IP | 整机/主板型号 | 主机序列号 | BIOS 版本 (日期) | BMC 固件 | CPU 型号 | 插槽/核数 | 可见内存 (GiB) | 页大小 | 常驻服务 (imex/dcgm/persist) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in trays_data:
        svcs = f"{t['imex_service']}/{t['dcgm_service']}/{t['persistenced_service']}"
        md.append(
            f"| `{t['tray']}` | `{t['host']}` | {t['product_name']} | `{t['product_serial']}` | "
            f"`{t['bios_version']}` ({t['bios_date']}) | `{t['bmc_firmware']}` | {t['cpu_model']} | "
            f"{t['cpu_sockets']}S / {t['cpu_cores']}C | {t['mem_gib']} | `{t['page_size']}` | `{svcs}` |"
        )

    md += [
        "",
        "## 三、GPU 逐卡硬件型号、UUID、序列号与 NVLink 5 清册",
        "",
        "| 托盘 | GPU | 硬件型号 | GPU UUID | 硬件序列号 (SN) | VBIOS 版本 | 可见显存 | 功率上限 | 有效 NVLink | Fabric 注册 / ClusterUUID |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in gpu_rows:
        md.append(
            f"| `{g['tray']}` | `GPU{g['gpu_index']}` | {g['model']} | `{g['uuid']}` | `{g['serial']}` | "
            f"`{g['vbios']}` | {g['visible_mem']} | {g['power_limit']} | {g['active_nvlinks']} ({g['nvlink_rate']}) | "
            f"`{g['fabric']}` / `{g['cluster_uuid']}` |"
        )

    md += [
        "",
        "## 四、外部网卡（ConnectX-8 / BlueField-3）硬件与固件清册",
        "",
        "| 托盘 | 设备名 | PCIe BDF | 网卡硬件型号 | 固件版本 (FW) | Board ID / PSID | 链路状态 | 协商速率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if nic_rows:
        for n in nic_rows:
            md.append(
                f"| `{n['tray']}` | `{n['device']}` | `{n['bdf']}` | {n['model']} | "
                f"`{n['fw_ver']}` | `{n['board_id']}` | `{n['state']}` | {n['rate']} |"
            )
    else:
        md.append("| - | - | - | 未识别到 `/sys/class/infiniband` RDMA 设备 | - | - | - | - |")

    md += [
        "",
        "## 五、本地 NVMe 存储（E1.S 数据盘 / M.2 系统盘）型号、序列号与固件清册",
        "",
        "| 托盘 | 设备路径 | 硬盘硬件型号 | 硬盘序列号 (SN) | 固件版本 (FW) | 原始容量 (TB) | PCIe 协商速率与宽度 |",
        "|---|---|---|---|---|---|---|",
    ]
    if nvme_rows:
        for d in nvme_rows:
            md.append(
                f"| `{d['tray']}` | `{d['device']}` | {d['model']} | `{d['serial']}` | "
                f"`{d['firmware']}` | {d['capacity_tb']} | `{d['pcie_link']}` |"
            )
    else:
        md.append("| - | - | 未识别到 NVMe 控制器 | - | - | - | - |")

    md_text = "\n".join(md) + "\n"

    for out_dir in (run.root, run.module_report):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "hardware_software_inventory.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "hardware_software_inventory.md").write_text(md_text, encoding="utf-8")
        if asset_csv_rows:
            with (out_dir / "hardware_software_inventory.csv").open("w", newline="", encoding="utf-8-sig") as cf:
                writer = csv.DictWriter(cf, fieldnames=list(asset_csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(asset_csv_rows)

    # Also place top-level copy in session_dir right next to the Excel checklist & summary report
    run.session_dir.mkdir(parents=True, exist_ok=True)
    top_md = run.session_dir / f"GB300_NVL72_软硬件配置与版本清册_{run.session_id}.md"
    top_json = run.session_dir / f"GB300_NVL72_软硬件配置与版本清册_{run.session_id}.json"
    top_md.write_text(md_text, encoding="utf-8")
    top_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return top_md
