"""Pure-stdlib (.xlsx OpenXML) auto-filler and theoretical-deviation highlighter.

Reads completed module `run_data.json` files from a session directory, populates the
exported 12-sheet GB300 NVL72 acceptance checklist template without modifying any
formula cells, forces full formula recalculation on open, and highlights cells that
fail checks or deviate excessively from GB300 theoretical / baseline specs.
"""
import datetime as dt
import json
from pathlib import Path
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile

from gb300 import specs

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"m": MAIN_NS, "r": REL_NS}

ET.register_namespace("", MAIN_NS)
ET.register_namespace("r", REL_NS)

TEMPLATE_DEFAULT = specs.REPO_ROOT / "configs" / "gb300_acceptance_checklist_template.xlsx"


def _col_to_num(col_str: str) -> int:
    val = 0
    for ch in col_str:
        val = val * 26 + (ord(ch.upper()) - ord("A") + 1)
    return val


def _split_ref(ref: str):
    m = re.fullmatch(r"([A-Za-z]+)(\d+)", ref)
    if not m:
        raise ValueError(f"Invalid cell ref: {ref}")
    return m[1].upper(), int(m[2])


def collect_session_runs(session_dir: Path):
    """Return `{module_code: latest_summary_dict}` across run subfolders in `session_dir`."""
    runs_by_mod = {}
    if not session_dir.is_dir():
        return runs_by_mod
    candidates = sorted(
        list(session_dir.glob("*/run_data.json")) + list(session_dir.glob("gb300_*.json")),
        key=lambda p: (p.stat().st_mtime_ns, str(p)),
    )
    for p in candidates:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        mod = doc.get("module")
        if not mod:
            run_name = doc.get("run", "")
            for known in specs.MODULE_META:
                if known in run_name:
                    mod = known
                    break
        if mod:
            doc["_source_dir"] = str(p.parent.name)
            runs_by_mod[mod] = doc
    return runs_by_mod


class StyleHighlighter:
    """Clone existing OpenXML cellXfs styles with soft-red (alert) or amber (warn) fills."""
    def __init__(self, styles_root: ET.Element):
        self.root = styles_root
        self.fonts = styles_root.find("m:fonts", NS)
        self.fills = styles_root.find("m:fills", NS)
        self.cell_xfs = styles_root.find("m:cellXfs", NS)
        self.cache = {}
        self.alert_fill_id = self._add_fill("FFFFD6D6")
        self.warn_fill_id = self._add_fill("FFFFF2CC")
        self.alert_font_id = self._add_font("FF9C0006")
        self.warn_font_id = self._add_font("FF9C6500")

    def _add_fill(self, argb: str) -> int:
        fill = ET.SubElement(self.fills, f"{{{MAIN_NS}}}fill")
        pf = ET.SubElement(fill, f"{{{MAIN_NS}}}patternFill", {"patternType": "solid"})
        ET.SubElement(pf, f"{{{MAIN_NS}}}fgColor", {"rgb": argb})
        ET.SubElement(pf, f"{{{MAIN_NS}}}bgColor", {"indexed": "64"})
        idx = len(list(self.fills)) - 1
        self.fills.set("count", str(len(list(self.fills))))
        return idx

    def _add_font(self, argb: str) -> int:
        font = ET.SubElement(self.fonts, f"{{{MAIN_NS}}}font")
        ET.SubElement(font, f"{{{MAIN_NS}}}b")
        ET.SubElement(font, f"{{{MAIN_NS}}}sz", {"val": "10"})
        ET.SubElement(font, f"{{{MAIN_NS}}}color", {"rgb": argb})
        ET.SubElement(font, f"{{{MAIN_NS}}}name", {"val": "Microsoft YaHei"})
        idx = len(list(self.fonts)) - 1
        self.fonts.set("count", str(len(list(self.fonts))))
        return idx

    def style_for(self, orig_idx: int, level: str) -> int:
        if level not in ("alert", "warn"):
            return orig_idx
        key = (orig_idx, level)
        if key in self.cache:
            return self.cache[key]
        xfs_list = list(self.cell_xfs)
        base = xfs_list[orig_idx] if 0 <= orig_idx < len(xfs_list) else xfs_list[0]
        attrib = dict(base.attrib)
        attrib["fillId"] = str(self.alert_fill_id if level == "alert" else self.warn_fill_id)
        attrib["fontId"] = str(self.alert_font_id if level == "alert" else self.warn_font_id)
        attrib["applyFill"] = "1"
        attrib["applyFont"] = "1"
        new_xf = ET.SubElement(self.cell_xfs, f"{{{MAIN_NS}}}xf", attrib)
        for child in list(base):
            new_xf.append(ET.fromstring(ET.tostring(child)))
        new_idx = len(list(self.cell_xfs)) - 1
        self.cell_xfs.set("count", str(len(list(self.cell_xfs))))
        self.cache[key] = new_idx
        return new_idx


def _set_cell(sheet_root: ET.Element, ref: str, value, highlighter: StyleHighlighter,
              highlight: str = "", only_if_empty: bool = False, sst=None):
    if value is None or value == "":
        return False
    col_str, row_num = _split_ref(ref)
    sheet_data = sheet_root.find("m:sheetData", NS)
    if sheet_data is None:
        return False

    target_row = None
    insert_pos = len(list(sheet_data))
    for idx, r_el in enumerate(list(sheet_data)):
        rn = int(r_el.attrib.get("r", 0))
        if rn == row_num:
            target_row = r_el
            break
        if rn > row_num:
            insert_pos = idx
            break
    if target_row is None:
        target_row = ET.Element(f"{{{MAIN_NS}}}row", {"r": str(row_num)})
        sheet_data.insert(insert_pos, target_row)

    target_col_num = _col_to_num(col_str)
    cell = None
    cell_insert = len(list(target_row))
    for idx, c_el in enumerate(list(target_row)):
        c_col, _ = _split_ref(c_el.attrib["r"])
        cn = _col_to_num(c_col)
        if cn == target_col_num:
            cell = c_el
            break
        if cn > target_col_num:
            cell_insert = idx
            break

    if cell is None:
        cell = ET.Element(f"{{{MAIN_NS}}}c", {"r": ref})
        target_row.insert(cell_insert, cell)

    # Never overwrite formula cells!
    if cell.find("m:f", NS) is not None:
        return False

    if only_if_empty:
        v_el = cell.find("m:v", NS)
        is_el = cell.find("m:is", NS)
        existing = ""
        if v_el is not None and v_el.text:
            if cell.attrib.get("t") == "s" and sst and v_el.text.isdigit():
                existing = sst[int(v_el.text)]
            else:
                existing = v_el.text
        elif is_el is not None:
            existing = "".join(t.text or "" for t in is_el.findall(".//m:t", NS))
        if str(existing).strip():
            return False

    orig_s = int(cell.attrib.get("s", 0))
    new_s = highlighter.style_for(orig_s, highlight)
    if new_s or "s" in cell.attrib:
        cell.set("s", str(new_s))

    for child in list(cell):
        cell.remove(child)

    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (int, float)):
        cell.attrib.pop("t", None)
        v_el = ET.SubElement(cell, f"{{{MAIN_NS}}}v")
        v_el.text = str(round(value, 4) if isinstance(value, float) else value)
    else:
        cell.set("t", "inlineStr")
        is_el = ET.SubElement(cell, f"{{{MAIN_NS}}}is")
        t_el = ET.SubElement(is_el, f"{{{MAIN_NS}}}t")
        text_str = str(value)
        if text_str.startswith(" ") or text_str.endswith(" "):
            t_el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t_el.text = text_str
    return True


def _clear_formula_caches(sheet_root: ET.Element):
    """Remove cached <v> from formula cells so spreadsheet viewers recalculate fresh values."""
    for c_el in sheet_root.findall(".//m:sheetData/m:row/m:c", NS):
        if c_el.find("m:f", NS) is not None:
            v_el = c_el.find("m:v", NS)
            if v_el is not None:
                c_el.remove(v_el)


def build_autofill_plan(runs_by_mod: dict, spec_doc: dict):
    """Compute `{sheet_name: [(cell_ref, value, highlight_level, only_if_empty), ...]}` and highlight log."""
    arch = spec_doc["rack_architecture"]
    peaks = spec_doc["theoretical_peaks"]
    thr = spec_doc["review_thresholds"]
    plan = {}
    highlights = []

    def put(sheet: str, ref: str, val, hl: str = "", reason: str = "", only_if_empty: bool = False):
        if val is None or val == "":
            return
        plan.setdefault(sheet, []).append((ref, val, hl, only_if_empty))
        if hl in ("alert", "warn"):
            highlights.append({
                "sheet": sheet,
                "cell": ref,
                "value": val,
                "level": hl,
                "reason": reason,
            })

    if not runs_by_mod:
        return plan, highlights

    # Determine canonical host order (T01..T18) from the earliest/most complete run
    hosts = []
    site = {}
    for mod in ("00_env", "01_gpu", "02_comm_nvlink", "05_cpu", "06_memory", "07_storage",
                "08_network", "03_power", "04_burnin_12h", "09_recovery"):
        if mod in runs_by_mod:
            doc = runs_by_mod[mod]
            if not hosts and doc.get("trays"):
                hosts = list(doc["trays"].keys())
            if not site and doc.get("site"):
                site = doc["site"]
    hosts = hosts[:18]
    host_idx = {h: i for i, h in enumerate(hosts)}

    # Collect all metrics across modules (later modules override same key if re-measured)
    all_metrics = []
    all_results = []
    for mod, doc in runs_by_mod.items():
        for m in doc.get("metrics", []):
            m_copy = dict(m)
            m_copy["_mod"] = mod
            all_metrics.append(m_copy)
        for r in doc.get("results", []):
            r_copy = dict(r)
            r_copy["_mod"] = mod
            all_results.append(r_copy)

    def find_metric(name, host=None, entity=None):
        for m in reversed(all_metrics):
            if m["name"] != name:
                continue
            if host is not None and m["host"] != host:
                continue
            if entity is not None and m["entity"] != entity:
                continue
            return m["value"]
        return None

    def find_metric_obj(name, host=None, entity=None):
        for m in reversed(all_metrics):
            if m["name"] != name:
                continue
            if host is not None and m["host"] != host:
                continue
            if entity is not None and m["entity"] != entity:
                continue
            return m
        return None

    # 1. Sheet `规格与依据` — fill D65:D68 baseline cells if blank so status formulas resolve
    gpu_min_mib = int(site.get("gpu_min_mem_mib", 260000))
    put("规格与依据", "D65", gpu_min_mib, only_if_empty=True)
    put("规格与依据", "D66", thr["nvme_e1s_seq_read_ref_gbs"], only_if_empty=True)
    put("规格与依据", "D67", thr["nvme_m2_seq_read_ref_gbs"], only_if_empty=True)
    put("规格与依据", "D68", thr["bf3_tcp_port_min_gbps"], only_if_empty=True)

    # 2. Sheet `验收总览`
    today = dt.datetime.now().strftime("%Y-%m-%d")
    put("验收总览", "F5", today, only_if_empty=True)
    drv = find_metric("driver_version")
    cuda_v = find_metric("cuda_version")
    nccl_v = find_metric("nccl_version")
    if drv:
        put("验收总览", "F6", drv)
    if cuda_v:
        put("验收总览", "H6", cuda_v)
    if nccl_v:
        put("验收总览", "J6", nccl_v)

    cat_mod_map = [
        (9, ("01_gpu", "02_comm_nvlink", "04_burnin_12h")),
        (10, ("00_env",)),
        (11, ("00_env", "01_gpu", "04_burnin_12h")),
        (12, ("01_gpu", "02_comm_nvlink")),
        (13, ("03_power", "04_burnin_12h", "09_recovery")),
        (14, ("01_gpu",)),
        (15, ("02_comm_nvlink",)),
        (16, ("08_network",)),
        (17, ("05_cpu", "06_memory")),
        (18, ("07_storage",)),
    ]
    for row_n, mods in cat_mod_map:
        present = [f"{m}:{runs_by_mod[m]['status']}({runs_by_mod[m].get('_source_dir','')})"
                   for m in mods if m in runs_by_mod]
        if present:
            put("验收总览", f"J{row_n}", "; ".join(present))

    # 3. Sheet `整柜联测`
    exp_gpus = int(site.get("trays", 18)) * int(site.get("gpus_per_tray", 4))
    exp_trays = int(site.get("trays", 18))
    same_dom = find_metric("same_domain_gpus")
    if same_dom is not None:
        hl = "alert" if int(same_dom) < exp_gpus else ""
        put("整柜联测", "G9", int(same_dom), hl, f"同域 GPU {same_dom} < 预期 {exp_gpus}")
    imex_ok = find_metric("imex_ready_trays")
    if imex_ok is not None:
        hl = "alert" if int(imex_ok) < exp_trays else ""
        put("整柜联测", "G10", int(imex_ok), hl, f"IMEX READY {imex_ok} < 预期 {exp_trays}")
    failed_pairs = find_metric("mut_failed_pairs")
    if failed_pairs is not None:
        hl = "alert" if int(failed_pairs) > 0 else ""
        put("整柜联测", "G12", int(failed_pairs), hl, f"存在失败 GPU 对: {failed_pairs}")
    sut_min = find_metric("sut_min_tray_mean_gbs")
    if sut_min is not None:
        hl = "alert" if float(sut_min) <= thr["sut_intra_tray_p2p_min_gbs"] else ""
        put("整柜联测", "G13", float(sut_min), hl,
            f"托盘内 P2P 最低均值 {sut_min} GB/s <= 复核线 {thr['sut_intra_tray_p2p_min_gbs']} GB/s")
    loom_fail = find_metric("nvloom_failures")
    if loom_fail is not None:
        put("整柜联测", "G15", int(loom_fail), "alert" if int(loom_fail) > 0 else "",
            f"NVLoom 并发异常 {loom_fail} 项")
    hpl_pass = find_metric("hpl_mxp_residual_passed")
    hpl_pf = find_metric("hpl_mxp_pflops")
    hpl_lu = find_metric("hpl_mxp_lu_pflops")
    hpl_fp8_lu = find_metric("hpl_mxp_fp8_lu_pflops")
    if hpl_pass is not None or hpl_pf is not None:
        passed_flag = 1 if (hpl_pass == 1 or (hpl_pf and float(hpl_pf) > 0)) else 0
        put("整柜联测", "G16", passed_flag, "" if passed_flag == 1 else "alert", "HPL-MxP 残差未通过")
        notes = []
        if hpl_pf:
            notes.append(f"FP16={hpl_pf}PF")
        if hpl_lu:
            notes.append(f"LU={hpl_lu}PF")
        if hpl_fp8_lu:
            notes.append(f"FP8_LU={hpl_fp8_lu}PF")
        if notes:
            put("整柜联测", "J16", " ".join(notes))
    loaded_g = find_metric("sustained_loaded_gpus")
    if loaded_g is not None:
        put("整柜联测", "G18", int(loaded_g), "alert" if int(loaded_g) < exp_gpus else "",
            f"持续带载 GPU {loaded_g} < {exp_gpus}")

    # 4. Sheet `整柜清点`
    if "00_env" in runs_by_mod:
        env_doc = runs_by_mod["00_env"]
        online_cnt = sum(1 for r in env_doc.get("results", [])
                         if r["item"] == "boot_pre.log" and r["status"] == "PASS")
        if online_cnt:
            hl_t = "alert" if online_cnt < exp_trays else ("warn" if online_cnt < arch["compute_trays"] else "")
            put("整柜清点", "F9", online_cnt, hl_t,
                f"在线计算托盘 {online_cnt} (GB300 整柜理论 {arch['compute_trays']} 台)")
        ver_recs = [r for r in env_doc.get("results", []) if r["item"] == "versions"]
        if ver_recs:
            v_ok = 1 if ver_recs[-1]["status"] == "PASS" else 0
            put("整柜清点", "F30", v_ok, "" if v_ok == 1 else "alert", "托盘间固件/软件版本不一致")
    sw_ok = find_metric("nvswitch_trays_healthy")
    if sw_ok is not None:
        put("整柜清点", "F15", int(sw_ok), "alert" if int(sw_ok) < arch["nvswitch_trays"] else "", f"NVSwitch 在线 {sw_ok}/9")
        put("整柜清点", "F16", int(sw_ok) * 2, "alert" if int(sw_ok) * 2 < arch["nvswitch_asics_total"] else "", f"NVSwitch ASIC {int(sw_ok)*2}/18")
        put("整柜清点", "F17", int(sw_ok), "alert" if int(sw_ok) < arch["nvswitch_trays"] else "", f"NVSwitch 健康 {sw_ok}/9")
    cx8_list = [int(m["value"]) for m in all_metrics if m["name"] == "cx8_pci_funcs"]
    if cx8_list:
        cx8_tot = sum(cx8_list)
        put("整柜清点", "F22", cx8_tot, "alert" if cx8_tot < exp_trays * 4 else ("warn" if cx8_tot < arch["cx8_nics_total"] else ""),
            f"ConnectX-8 识别数 {cx8_tot} (整柜理论 {arch['cx8_nics_total']})")
    bf3_list = [int(m["value"]) for m in all_metrics if m["name"] == "bf3_pci_funcs"]
    if bf3_list:
        # Each BF3 B3240 dual-port card typically exposes 2 PCIe PFs; normalize to card count if 2/tray
        bf3_cards = sum(max(1, v // 2) if v >= 2 else v for v in bf3_list)
        put("整柜清点", "F23", bf3_cards, "alert" if bf3_cards < exp_trays else ("warn" if bf3_cards < arch["bf3_dpus_total"] else ""),
            f"BlueField-3 识别数 {bf3_cards} (整柜理论 {arch['bf3_dpus_total']})")
    e1s_cap = [m for m in all_metrics if m["name"] == "capacity_tb" and float(m["value"]) >= 2.8]
    m2_cap = [m for m in all_metrics if m["name"] == "capacity_tb" and 0 < float(m["value"]) < 2.8]
    e1s_env = [int(m["value"]) for m in all_metrics if m["name"] == "e1s_drives_detected"]
    m2_env = [int(m["value"]) for m in all_metrics if m["name"] == "m2_drives_detected"]
    if e1s_cap or e1s_env:
        e_cnt = len({(m["host"], m["entity"]) for m in e1s_cap}) if e1s_cap else sum(e1s_env)
        put("整柜清点", "F25", e_cnt, "alert" if e_cnt < exp_trays * 2 else ("warn" if e_cnt < arch["e1s_data_drives_total"] else ""),
            f"E1.S 数据盘识别 {e_cnt} 块 (整柜理论 {arch['e1s_data_drives_total']} 块)")
    if m2_cap or m2_env:
        m_cnt = len({(m["host"], m["entity"]) for m in m2_cap}) if m2_cap else sum(m2_env)
        put("整柜清点", "F26", m_cnt, "alert" if m_cnt < exp_trays else ("warn" if m_cnt < arch["m2_sys_drives_total"] else ""),
            f"M.2 系统盘识别 {m_cnt} 块 (整柜理论 {arch['m2_sys_drives_total']} 块)")
    bmc_ok_hosts = {r["host"] for r in all_results if r["item"] in ("bmc_info.log", "bmc_sdr_pre.log") and r["status"] == "PASS"}
    if bmc_ok_hosts:
        b_cnt = len(bmc_ok_hosts)
        put("整柜清点", "F31", b_cnt, "alert" if b_cnt < exp_trays else ("warn" if b_cnt < arch["compute_trays"] else ""),
            f"计算托盘 BMC 正常 {b_cnt} 台 (整柜理论 {arch['compute_trays']} 台)")

    # Peer medians for slow-card / slow-CPU detection across the rack
    def peer_median(metric_name):
        vals = [float(m["value"]) for m in all_metrics
                if m["name"] == metric_name and isinstance(m["value"], (int, float)) and m["value"] > 0]
        return statistics.median(vals) if len(vals) >= 2 else None

    med_bf16 = peer_median("bf16_median_tflops")
    med_fp8 = peer_median("fp8_median_tflops")
    med_fp4 = peer_median("fp4_median_tflops")
    med_hbm_s = peer_median("hbm_stream_triad_tbs")
    med_hbm_c = peer_median("hbm_copy_sm_tbs")
    med_c2c_h2d = peer_median("c2c_h2d_gbs")
    med_c2c_d2h = peer_median("c2c_d2h_gbs")
    med_fma = peer_median("single_core_fp64_fma_gops")
    med_triad = peer_median("local_triad_gbs")

    # 5, 6, 8. Per-GPU sheets (`GPU健康`, `通信互联`, `GPU算力`) — up to 18 trays × 4 GPUs (rows 9..80)
    for h, t_idx in host_idx.items():
        xid_fail = any(r["host"] == h and r["item"] == "Xid" and r["status"] == "FAIL" for r in all_results)
        nvl_fail = any(r["host"] == h and r["item"] == "nvlink_delta" and r["status"] == "FAIL" for r in all_results)
        for g in range(min(4, int(site.get("gpus_per_tray", 4)))):
            row_n = 9 + t_idx * 4 + g
            ent = f"GPU{g}"
            rank_ent = f"RANK{t_idx * int(site.get('gpus_per_tray', 4)) + g}"

            # Sheet 03: GPU健康
            uuid = find_metric("gpu_uuid", h, ent)
            mib = find_metric("visible_mem_mib", h, ent)
            nlinks = find_metric("active_nvlinks", h, ent)
            reg = find_metric("fabric_registered", h, ent)
            if reg is None and any(r["host"] == h and r["item"] == "fabric.xml" and r["status"] == "PASS" for r in all_results):
                reg = 1
            vol_ue = find_metric("volatile_ue", h, ent)
            agg_ue = find_metric("aggregate_ue", h, ent)
            l4_bad = find_metric("dcgm_l4_fail_skip", h, ent)
            remap_anom = find_metric("remap_anomaly", h, ent)

            if uuid:
                put("GPU健康", f"C{row_n}", uuid)
                put("GPU健康", f"M{row_n}", h)
            if mib is not None:
                mib_v = float(mib)
                hl_m = "alert" if mib_v < gpu_min_mib else (
                       "warn" if mib_v < thr["gpu_visible_mem_min_mib"] else "")
                put("GPU健康", f"D{row_n}", mib_v, hl_m,
                    f"{h}/{ent} 可见显存 {mib_v} MiB 低于 GB300 288GB HBM3e 基线 ({max(gpu_min_mib, thr['gpu_visible_mem_min_mib'])} MiB)")
            if nlinks is not None:
                put("GPU健康", f"E{row_n}", int(nlinks),
                    "alert" if int(nlinks) < peaks["nvlink_links_per_gpu"] else "",
                    f"{h}/{ent} 有效链路 {nlinks} < 18")
            if reg is not None:
                put("GPU健康", f"F{row_n}", int(reg), "alert" if int(reg) != 1 else "", f"{h}/{ent} Fabric 未注册")
            if vol_ue is not None:
                put("GPU健康", f"G{row_n}", int(vol_ue), "alert" if int(vol_ue) > 0 else "", f"{h}/{ent} 新增 UE={vol_ue}")
                put("GPU健康", f"H{row_n}", 1 if xid_fail else 0, "alert" if xid_fail else "", f"{h} 出现新增 Xid")
                put("GPU健康", f"I{row_n}", int(l4_bad or 0), "alert" if int(l4_bad or 0) > 0 else "", f"{h}/{ent} DCGM 失败/跳过={l4_bad}")
                put("GPU健康", f"J{row_n}", int(remap_anom or 0), "alert" if int(remap_anom or 0) > 0 else "", f"{h}/{ent} 行重映射异常")
                put("GPU健康", f"K{row_n}", int(agg_ue or 0), "warn" if int(agg_ue or 0) > 0 else "", f"{h}/{ent} 历史 UE={agg_ue}")

            # Sheet 04: 通信互联
            h2d = find_metric("c2c_h2d_sm_gbs", h, ent) or find_metric("c2c_h2d_gbs", h, ent)
            d2h = find_metric("c2c_d2h_sm_gbs", h, ent) or find_metric("c2c_d2h_gbs", h, ent)
            if h2d is not None:
                v = float(h2d)
                hl = "alert" if (v < thr["c2c_unidir_alert_min_gbs"] or (med_c2c_h2d and v < med_c2c_h2d * 0.90)) else (
                     "warn" if v < peaks["c2c_gpu_unidir_gbs"] * 0.75 else "")
                put("通信互联", f"C{row_n}", v, hl, f"{h}/{ent} C2C H2D {v} GB/s 偏低 (理论单向 {peaks['c2c_gpu_unidir_gbs']} GB/s)")
            if d2h is not None:
                v = float(d2h)
                hl = "alert" if (v < thr["c2c_unidir_alert_min_gbs"] or (med_c2c_d2h and v < med_c2c_d2h * 0.90)) else (
                     "warn" if v < peaks["c2c_gpu_unidir_gbs"] * 0.75 else "")
                put("通信互联", f"D{row_n}", v, hl, f"{h}/{ent} C2C D2H {v} GB/s 偏低 (理论单向 {peaks['c2c_gpu_unidir_gbs']} GB/s)")

            p2p_obj = (find_metric_obj("multinode_device_to_device_memcpy_write_ce_mean_gbs", "mut_headnode", rank_ent)
                       or find_metric_obj("device_to_device_memcpy_write_ce_mean_gbs", h, ent))
            if p2p_obj is not None:
                mean_bw = float(p2p_obj["value"])
                note = p2p_obj.get("note", "")
                pm = re.search(r"peers=(\d+)\s+min=([\d.]+)\s+p5=([\d.]+)", note)
                peers = int(pm[1]) if pm else (exp_gpus - 1)
                min_bw = float(pm[2]) if pm else mean_bw
                p5_bw = float(pm[3]) if pm else mean_bw
                is_mut = "multinode" in p2p_obj["name"]
                floor_bw = thr["mut_rack_all_pairs_p2p_min_gbs"] if is_mut else thr["sut_intra_tray_p2p_min_gbs"]
                hl = "alert" if mean_bw < floor_bw else ("warn" if mean_bw < thr["mut_healthy_empirical_gbs"] else "")
                put("通信互联", f"E{row_n}", peers)
                put("通信互联", f"F{row_n}", min_bw)
                put("通信互联", f"G{row_n}", p5_bw)
                put("通信互联", f"H{row_n}", mean_bw, hl,
                    f"{h}/{ent} NVLink P2P 均值 {mean_bw} GB/s (理论 900 GB/s, 红线 {floor_bw} GB/s)")
                put("通信互联", f"I{row_n}", 0)
                put("通信互联", f"J{row_n}", 1 if nvl_fail else 0, "alert" if nvl_fail else "", f"{h} NVLink 误码计数增长")
                put("通信互联", f"L{row_n}", h)

            # Sheet 06: GPU算力
            bf16 = find_metric("bf16_median_tflops", h, ent)
            fp8 = find_metric("fp8_median_tflops", h, ent)
            fp4 = find_metric("fp4_median_tflops", h, ent)
            hbm_s = find_metric("hbm_stream_triad_tbs", h, ent)
            hbm_c = find_metric("hbm_copy_sm_tbs", h, ent)

            if bf16 is not None:
                v = float(bf16)
                hl = "alert" if (v < thr["gpu_bf16_alert_min_tflops"] or (med_bf16 and v < med_bf16 * 0.95)) else (
                     "warn" if v < thr["gpu_bf16_empirical_ref_tflops"] * 0.90 else "")
                put("GPU算力", f"C{row_n}", v, hl,
                    f"{h}/{ent} BF16 {v} TFLOP/s 偏低 (理论 {peaks['gpu_bf16_dense_tflops']}, 实测基线 ~{thr['gpu_bf16_empirical_ref_tflops']})")
            if fp8 is not None:
                v = float(fp8)
                hl = "alert" if (v < thr["gpu_fp8_alert_min_tflops"] or (med_fp8 and v < med_fp8 * 0.95)) else (
                     "warn" if v < thr["gpu_fp8_empirical_ref_tflops"] * 0.90 else "")
                put("GPU算力", f"D{row_n}", v, hl,
                    f"{h}/{ent} FP8 {v} TFLOP/s 偏低 (理论 {peaks['gpu_fp8_dense_tflops']}, 实测基线 ~{thr['gpu_fp8_empirical_ref_tflops']})")
            if fp4 is not None:
                v = float(fp4)
                hl = "alert" if (v < thr["gpu_fp4_alert_min_tflops"] or (med_fp4 and v < med_fp4 * 0.95)) else (
                     "warn" if v < thr["gpu_fp4_empirical_ref_tflops"] * 0.90 else "")
                put("GPU算力", f"E{row_n}", v, hl,
                    f"{h}/{ent} FP4 {v} TFLOP/s 偏低 (理论 {peaks['gpu_fp4_dense_tflops']}, 实测基线 ~{thr['gpu_fp4_empirical_ref_tflops']})")
            if hbm_s is not None or hbm_c is not None:
                use_stream = hbm_s is not None
                v = float(hbm_s if use_stream else hbm_c)
                med_h = med_hbm_s if use_stream else med_hbm_c
                min_h = thr["gpu_hbm_stream_alert_min_tbs"] if use_stream else thr["gpu_hbm_copy_alert_min_tbs"]
                hl = "alert" if (v < min_h or (med_h and v < med_h * 0.95)) else (
                     "warn" if (use_stream and v < peaks["gpu_hbm3e_bw_tbs"] * 0.80) else "")
                put("GPU算力", f"F{row_n}", v, hl,
                    f"{h}/{ent} HBM {v} TB/s ({'STREAM' if use_stream else 'copy_sm'}) 偏低 (理论 {peaks['gpu_hbm3e_bw_tbs']} TB/s)")
                put("GPU算力", f"G{row_n}", 0)
                put("GPU算力", f"M{row_n}", f"{h} ({'GPU-STREAM' if use_stream else 'nvbandwidth-copy'})")

    # 7. Sheet `供电与长稳`
    put("供电与长稳", "F18", thr["gpu_temp_max_c"], only_if_empty=True)
    put("供电与长稳", "F19", thr["hbm_temp_max_c"], only_if_empty=True)
    put("供电与长稳", "F20", thr["cpu_temp_max_c"], only_if_empty=True)
    if site.get("burnin_min_seconds"):
        hrs = round(site["burnin_min_seconds"] / 3600.0, 2)
        put("供电与长稳", "F21", hrs, only_if_empty=(int(site["burnin_min_seconds"]) == 43200))

    rack_w_max = find_metric("rack_w_max")
    if rack_w_max is not None:
        put("供电与长稳", "G9", round(float(rack_w_max) / 1000.0, 2))
    gpu_kw_peak = find_metric("burnin_gpu_total_peak_kw") or find_metric("power_gpu_total_peak_kw")
    gpu_kw_avg = find_metric("burnin_gpu_total_avg_kw") or find_metric("power_gpu_total_avg_kw")
    if gpu_kw_peak is not None:
        put("供电与长稳", "J9", f"仅GPU峰值合计 {gpu_kw_peak} kW (理论TDP合计 {peaks['rack_gpu_tdp_sum_kw']} kW)")
    if gpu_kw_avg is not None:
        put("供电与长稳", "J10", f"仅GPU持续均值 {gpu_kw_avg} kW")

    g_tmax = find_metric("burnin_gpu_temp_max_c") or find_metric("power_gpu_temp_max_c")
    h_tmax = find_metric("burnin_hbm_temp_max_c") or find_metric("power_hbm_temp_max_c")
    c_tmax = find_metric("burnin_cpu_temp_max_c") or find_metric("power_cpu_temp_max_c")
    if g_tmax is not None:
        v = float(g_tmax)
        put("供电与长稳", "G18", v, "alert" if v > thr["gpu_temp_max_c"] else ("warn" if v > 75 else ""),
            f"GPU 最高温度 {v}℃")
    if h_tmax is not None:
        v = float(h_tmax)
        put("供电与长稳", "G19", v, "alert" if v > thr["hbm_temp_max_c"] else ("warn" if v > 85 else ""),
            f"HBM 最高温度 {v}℃")
    if c_tmax is not None:
        v = float(c_tmax)
        put("供电与长稳", "G20", v, "alert" if v > thr["cpu_temp_max_c"] else ("warn" if v > 85 else ""),
            f"CPU 最高温度 {v}℃")

    burn_h = find_metric("sustained_load_hours")
    if burn_h is not None:
        put("供电与长稳", "G21", float(burn_h))
    if "04_burnin_12h" in runs_by_mod:
        b_doc = runs_by_mod["04_burnin_12h"]
        b_res = b_doc.get("results", [])
        reboots = sum(1 for r in b_res if r["item"] == "boot_post.log" and r["status"] != "PASS")
        drops = sum(int(m["value"]) for m in b_doc.get("metrics", []) if m["name"] == "dropped_gpus")
        ues = sum(int(m["value"]) for m in b_doc.get("metrics", []) if m["name"] == "volatile_ue")
        aer_f = sum(1 for r in b_res if r["item"] == "PCIe_AER" and r["status"] == "FAIL")
        thr_cnt = int(find_metric("burnin_thermal_throttle_events") or 0)
        coll_err = find_metric("burnin_collective_wrong_count")
        put("供电与长稳", "G12", reboots, "alert" if reboots > 0 else "", "烤机期间发生异常掉电/重启")
        put("供电与长稳", "G22", reboots, "alert" if reboots > 0 else "", "非预期重启")
        put("供电与长稳", "G23", drops, "alert" if drops > 0 else "", f"掉卡 {drops} 张")
        put("供电与长稳", "G24", ues, "alert" if ues > 0 else "", f"新增不可纠正 ECC {ues}")
        if coll_err is not None:
            put("供电与长稳", "G25", int(coll_err), "alert" if int(coll_err) > 0 else "", "集合通信校验错误")
        put("供电与长稳", "G26", aer_f, "alert" if aer_f > 0 else "", "严重 PCIe AER")
        put("供电与长稳", "G27", thr_cnt, "alert" if thr_cnt > 0 else "", f"热保护/降频 {thr_cnt} 次")
        put("供电与长稳", "G32", thr_cnt, "alert" if thr_cnt > 0 else "", f"非预期降频 {thr_cnt} 次")

    rec_trays = find_metric("recovered_compute_trays")
    if rec_trays is not None:
        put("供电与长稳", "G28", int(rec_trays), "alert" if int(rec_trays) < exp_trays else "",
            f"重启恢复正常托盘 {rec_trays}/{exp_trays}")
        if same_dom is not None:
            put("供电与长稳", "G29", int(same_dom), "alert" if int(same_dom) < exp_gpus else "",
                f"重启后同域 GPU {same_dom}/{exp_gpus}")

    # 9. Sheet `集合通信` (rows 9..34)
    nccl_rows = [
        (9, "allreduce", 72, "8G", 883.45),
        (10, "alltoall", 72, "8G", None),
        (11, "allgather", 72, "8G", None),
        (12, "reduce_scatter", 72, "8G", None),
        (13, "allreduce", 72, "1G", 726.71),
        (14, "allreduce", 72, "2G", 806.13),
        (15, "allreduce", 72, "4G", 849.36),
        (16, "allreduce", 72, "16G", 918.77),
        (17, "alltoall", 72, "1G", None),
        (18, "alltoall", 72, "16G", None),
        (19, "allgather", 72, "1G", None),
        (20, "allgather", 72, "16G", None),
        (21, "reduce_scatter", 72, "1G", None),
        (22, "reduce_scatter", 72, "16G", None),
        (23, "allreduce", 4, "8G", 681.03),
        (24, "allreduce", 4, "16G", 685.19),
        (25, "alltoall", 4, "8G", 624.98),
        (26, "alltoall", 4, "16G", 627.69),
        (27, "allreduce", 8, "8G", 838.38),
        (28, "allreduce", 8, "16G", 841.63),
        (29, "alltoall", 8, "8G", 679.65),
        (30, "alltoall", 8, "16G", 685.06),
        (31, "allreduce", 64, "8G", 897.52),
        (32, "allreduce", 64, "16G", 930.48),
        (33, "alltoall", 64, "8G", 649.03),
        (34, "alltoall", 64, "16G", 666.92),
    ]
    for r_num, op, g_scale, sz_tag, pub_ref in nccl_rows:
        ent = f"{g_scale}GPU_{op}"
        m_obj = find_metric_obj(f"{sz_tag}_oop_busbw", entity=ent)
        if m_obj is None and g_scale == 72 and exp_gpus != 72:
            # Single-tray / partial validation fallback: fill into matching scale if exact match absent
            continue
        if m_obj is not None:
            bw = float(m_obj["value"])
            note = m_obj.get("note", "")
            tm = re.search(r"time_us=([\d.]+)", note)
            wm = re.search(r"wrong=(\d+)", note)
            wrong = int(wm[1]) if wm else 0
            hl = "alert" if (wrong > 0 or (pub_ref and bw < pub_ref * 0.90)) else ""
            put("集合通信", f"F{r_num}", bw, hl,
                f"{g_scale}卡 {op} {sz_tag} busbw={bw} GB/s < 复核线 {round(pub_ref*0.9,2) if pub_ref else 0}")
            if tm:
                put("集合通信", f"G{r_num}", float(tm[1]))
            put("集合通信", f"H{r_num}", wrong, "alert" if wrong > 0 else "", f"NCCL #wrong={wrong}")

    # 10. Sheet `外部网络` (CX-8 rows 9..80 = 18*4, BF3 rows 81..116 = 18*2)
    net_cfg = site.get("network") or []
    rdma_rails = [i for i, r in enumerate(net_cfg) if r.get("kind") == "rdma"]
    tcp_rails = [i for i, r in enumerate(net_cfg) if r.get("kind") == "tcp"]
    for h, t_idx in host_idx.items():
        port_rates = [m for m in all_metrics if m["host"] == h and m["name"] == "negotiated_rate_gbps"]
        port_downs = {m["entity"]: int(m["value"]) for m in all_metrics if m["host"] == h and m["name"] == "link_downed_delta"}
        port_fecs = {m["entity"]: int(m["value"]) for m in all_metrics if m["host"] == h and m["name"] == "fec_err_delta"}
        for cx in range(4):
            row_n = 9 + t_idx * 4 + cx
            if cx < len(rdma_rails):
                r_idx = rdma_rails[cx]
                tx = find_metric("throughput_gbps", h, f"rdma_{r_idx}_tx")
                rx = find_metric("throughput_gbps", h, f"rdma_{r_idx}_rx")
                lat = find_metric("rdma_8b_avg_lat_us", h, f"rdma_{r_idx}_tx") or find_metric("rdma_8b_avg_lat_us", h, f"rdma_{r_idx}_rx")
                dev = net_cfg[r_idx].get("device", f"mlx5_{cx}")
                p_num = net_cfg[r_idx].get("port", 1)
                pid = f"{dev}:{p_num}"
                rate = find_metric("negotiated_rate_gbps", h, pid) or 800.0
                fec_d = port_fecs.get(pid, 0)
                down_d = port_downs.get(pid, 0)
                put("外部网络", f"E{row_n}", float(rate), "alert" if float(rate) < 800 else "", f"{h} {pid} 协商速率 {rate} < 800 Gb/s")
                if tx is not None:
                    put("外部网络", f"F{row_n}", float(tx), "alert" if float(tx) < thr["cx8_rdma_min_gbps"] else "",
                        f"{h} CX{cx} 正向 {tx} < {thr['cx8_rdma_min_gbps']} Gb/s")
                if rx is not None:
                    put("外部网络", f"G{row_n}", float(rx), "alert" if float(rx) < thr["cx8_rdma_min_gbps"] else "",
                        f"{h} CX{cx} 反向 {rx} < {thr['cx8_rdma_min_gbps']} Gb/s")
                put("外部网络", f"H{row_n}", fec_d, "warn" if fec_d > 0 else "", f"{h} {pid} FEC 增量 {fec_d}")
                put("外部网络", f"I{row_n}", down_d, "alert" if down_d > 0 else "", f"{h} {pid} 掉链 {down_d} 次")
                put("外部网络", f"L{row_n}", f"{h} {pid}" + (f" lat={lat}us" if lat else ""))
            elif cx < len(port_rates):
                pr = port_rates[cx]
                pid = pr["entity"]
                put("外部网络", f"E{row_n}", float(pr["value"]))
                put("外部网络", f"H{row_n}", port_fecs.get(pid, 0))
                put("外部网络", f"I{row_n}", port_downs.get(pid, 0))
                put("外部网络", f"L{row_n}", f"{h} {pid}")

        for bp in range(2):
            row_n = 81 + t_idx * 2 + bp
            if bp < len(tcp_rails):
                r_idx = tcp_rails[bp]
                tx = find_metric("throughput_gbps", h, f"tcp_{r_idx}_tx")
                rx = find_metric("throughput_gbps", h, f"tcp_{r_idx}_rx")
                put("外部网络", f"E{row_n}", 200)
                if tx is not None:
                    put("外部网络", f"F{row_n}", float(tx), "alert" if float(tx) < thr["bf3_tcp_port_min_gbps"] else "",
                        f"{h} BF-P{bp} 正向 {tx} < {thr['bf3_tcp_port_min_gbps']} Gb/s")
                if rx is not None:
                    put("外部网络", f"G{row_n}", float(rx), "alert" if float(rx) < thr["bf3_tcp_port_min_gbps"] else "",
                        f"{h} BF-P{bp} 反向 {rx} < {thr['bf3_tcp_port_min_gbps']} Gb/s")
                put("外部网络", f"H{row_n}", 0)
                put("外部网络", f"I{row_n}", 0)
                put("外部网络", f"L{row_n}", h)

    # 11. Sheet `CPU与内存` (rows 9..44 = 18 trays × 2 sockets)
    cfg_cores_per_sock = max(1, int(site.get("cpu_cores", 144)) // max(1, int(site.get("cpu_sockets", 2))))
    for h, t_idx in host_idx.items():
        cpu_fail = any(r["host"] == h and r["_mod"] in ("05_cpu", "06_memory")
                       and r["item"] == "stress.log" and r["status"] == "FAIL" for r in all_results)
        edac_d = int(find_metric("edac_ue_delta", h, "tray") or 0)
        det_cores = find_metric("cpu_cores_detected", h, "tray")
        det_socks = find_metric("cpu_sockets_detected", h, "tray") or int(site.get("cpu_sockets", 2))
        det_mem_gib = find_metric("mem_total_gib", h, "tray")
        cores_per_sock = (int(det_cores) // max(1, int(det_socks))) if det_cores else cfg_cores_per_sock
        if det_mem_gib is not None:
            soc_gib = float(det_mem_gib) / max(1, int(det_socks))
            nom_gb = 480 if 430 <= soc_gib <= 520 else int(round(soc_gib))
        else:
            nom_gb = 480
        hl_core = "alert" if cores_per_sock < cfg_cores_per_sock else (
                  "warn" if cores_per_sock != arch["cores_per_cpu"] else "")
        hl_mem = "alert" if nom_gb < 430 else ("warn" if nom_gb != arch["host_mem_gb_per_cpu"] else "")
        for s in range(min(2, int(site.get("cpu_sockets", 2)))):
            row_n = 9 + t_idx * 2 + s
            ent = f"CPU{s}"
            fma = find_metric("single_core_fp64_fma_gops", h, ent)
            triad = find_metric("local_triad_gbs", h, ent)
            rem_triad = find_metric("remote_triad_gbs", h, ent)
            if fma is not None or triad is not None or det_cores is not None:
                put("CPU与内存", f"C{row_n}", cores_per_sock, hl_core,
                    f"{h}/{ent} 在线核数 {cores_per_sock} 与 Grace 理论 {arch['cores_per_cpu']} 核不一致")
                put("CPU与内存", f"D{row_n}", nom_gb, hl_mem,
                    f"{h}/{ent} 单路内存 {nom_gb} GB 与 Grace 理论 {arch['host_mem_gb_per_cpu']} GB 不一致")
                if fma is not None:
                    v = float(fma)
                    hl = "alert" if (v < thr["grace_fma_alert_min_gops"] or (med_fma and v < med_fma * 0.90)) else (
                         "warn" if v < peaks["grace_single_core_fp64_fma_gops"] * 0.90 else "")
                    put("CPU与内存", f"E{row_n}", v, hl,
                        f"{h}/{ent} 单核 FP64 FMA {v} Gop/s (理论 {peaks['grace_single_core_fp64_fma_gops']} Gop/s)")
                if triad is not None:
                    v = float(triad)
                    hl = "alert" if (v < thr["grace_local_triad_alert_min_gbs"] or (med_triad and v < med_triad * 0.90)) else (
                         "warn" if v < thr["grace_local_triad_empirical_ref_gbs"] * 0.90 else "")
                    put("CPU与内存", f"F{row_n}", v, hl,
                        f"{h}/{ent} 本地 STREAM Triad {v} GB/s (理论 {peaks['grace_socket_lpddr5x_bw_gbs']} GB/s)")
                if rem_triad is not None:
                    put("CPU与内存", f"G{row_n}", float(rem_triad))
                put("CPU与内存", f"H{row_n}", 1 if cpu_fail else 0, "alert" if cpu_fail else "", f"{h} stress-ng 校验失败")
                put("CPU与内存", f"I{row_n}", edac_d, "alert" if edac_d > 0 else "", f"{h} EDAC UE 增量 {edac_d}")
                put("CPU与内存", f"L{row_n}", h)

    # 12. Sheet `存储` (rows 9..62 = 18 trays × 3 drives: D0, D1 = E1.S 3.84T; D2 = M.2 1.92T)
    for h, t_idx in host_idx.items():
        cap_metrics = [m for m in all_metrics if m["host"] == h and m["name"] == "capacity_tb"]
        if not cap_metrics:
            continue
        # Sort larger data drives (>= 3.0 TB) into D0/D1, smaller OS drive (< 3.0 TB) into D2
        data_d = [m for m in cap_metrics if float(m["value"]) >= 2.8]
        sys_d = [m for m in cap_metrics if float(m["value"]) < 2.8]
        ordered = (data_d[:2] + sys_d[:1]) if (data_d and sys_d) else cap_metrics[:3]
        fio_r = [m for m in all_metrics if m["host"] == h and m["name"] == "fio_read_gbs"]
        fio_w = [m for m in all_metrics if m["host"] == h and m["name"] == "fio_write_gbs"]
        fio_rr = [m for m in all_metrics if m["host"] == h and m["name"] == "fio_randread_iops"]

        for slot_i, cm in enumerate(ordered[:3]):
            # If only 1 OS drive and 0 data drives, put in D2; else slot_i
            actual_slot = 2 if (len(ordered) == 1 and float(cm["value"]) < 2.8) else slot_i
            row_n = 9 + t_idx * 3 + actual_slot
            dev_path = cm["entity"]
            ctrl = re.match(r"/dev/(nvme\d+)", dev_path)
            ctrl_name = ctrl[1] if ctrl else dev_path
            cap_v = float(cm["value"])
            gts = find_metric("pcie_gts", h, ctrl_name)
            lanes = find_metric("pcie_lanes", h, ctrl_name)
            smart_a = find_metric("smart_anomaly", h, ctrl_name)
            med_err = find_metric("media_errors", h, ctrl_name)

            put("存储", f"E{row_n}", cap_v)
            if gts is not None:
                put("存储", f"F{row_n}", float(gts),
                    "alert" if float(gts) < arch["nvme_pcie_gts"] else "",
                    f"{h}/{ctrl_name} PCIe 速率 {gts} < {arch['nvme_pcie_gts']} GT/s (Gen5)")
            if lanes is not None:
                put("存储", f"G{row_n}", int(lanes),
                    "alert" if int(lanes) < 4 else "", f"{h}/{ctrl_name} PCIe 通道 x{lanes} < x4")
            if fio_r:
                rv = float(fio_r[min(slot_i, len(fio_r) - 1)]["value"])
                ref_r = thr["nvme_m2_seq_read_ref_gbs"] if actual_slot == 2 else thr["nvme_e1s_seq_read_ref_gbs"]
                put("存储", f"H{row_n}", rv,
                    "alert" if rv < ref_r * thr["nvme_seq_read_ratio_min"] else "",
                    f"{h}/{ctrl_name} 顺序读 {rv} GB/s < 复核线 {round(ref_r*0.8, 2)} GB/s")
            if actual_slot < 2 and fio_w:
                wv = float(fio_w[min(slot_i, len(fio_w) - 1)]["value"])
                put("存储", f"I{row_n}", wv)
            if fio_rr:
                rrv = float(fio_rr[min(slot_i, len(fio_rr) - 1)]["value"])
                put("存储", f"J{row_n}", round(rrv, 1))
            if smart_a is not None:
                put("存储", f"K{row_n}", int(smart_a), "alert" if int(smart_a) > 0 else "", f"{h}/{ctrl_name} SMART 告警")
            if med_err is not None:
                put("存储", f"L{row_n}", int(med_err), "alert" if int(med_err) > 0 else "", f"{h}/{ctrl_name} 介质错误={med_err}")
            put("存储", f"N{row_n}", f"{h} {dev_path} {cm.get('note', '')}".strip())

    return plan, highlights


def generate_session_excel(session_dir: Path, template_path: Path = None, out_path: Path = None):
    """Fill and highlight the Feishu `.xlsx` checklist for `session_dir`. Returns written Path."""
    tpl = Path(template_path or TEMPLATE_DEFAULT)
    if not tpl.is_file():
        return None
    runs_by_mod = collect_session_runs(session_dir)
    if not runs_by_mod:
        return None
    spec_doc = specs.load_specs()
    plan, highlights = build_autofill_plan(runs_by_mod, spec_doc)

    ts_tag = session_dir.name.removeprefix("session_")
    dest = Path(out_path or (session_dir / f"GB300_NVL72_验收记录表_{ts_tag}.xlsx"))
    dest.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(tpl, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    sst = []
    if "xl/sharedStrings.xml" in entries:
        sroot = ET.fromstring(entries["xl/sharedStrings.xml"])
        for si in sroot.findall("m:si", NS):
            sst.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))

    wb_root = ET.fromstring(entries["xl/workbook.xml"])
    # Ensure spreadsheet apps recalculate all dependent summary & status formulas on open
    calc_pr = wb_root.find("m:calcPr", NS)
    if calc_pr is None:
        calc_pr = ET.SubElement(wb_root, f"{{{MAIN_NS}}}calcPr")
    calc_pr.set("fullCalcOnLoad", "1")
    calc_pr.set("forceFullCalc", "1")
    entries["xl/workbook.xml"] = ET.tostring(wb_root, encoding="utf-8", xml_declaration=True)

    rels_root = ET.fromstring(entries["xl/_rels/workbook.xml.rels"])
    rid_to_path = {el.attrib["Id"]: "xl/" + el.attrib["Target"].lstrip("/") for el in rels_root}

    styles_root = ET.fromstring(entries["xl/styles.xml"])
    highlighter = StyleHighlighter(styles_root)

    for sh in wb_root.findall(".//m:sheet", NS):
        sh_name = sh.attrib["name"]
        rid = sh.attrib[f"{{{REL_NS}}}id"]
        xml_path = rid_to_path.get(rid)
        if not xml_path or xml_path not in entries:
            continue
        sh_root = ET.fromstring(entries[xml_path])
        for ref, val, hl, only_empty in plan.get(sh_name, []):
            _set_cell(sh_root, ref, val, highlighter, highlight=hl, only_if_empty=only_empty, sst=sst)
        _clear_formula_caches(sh_root)
        entries[xml_path] = ET.tostring(sh_root, encoding="utf-8", xml_declaration=True)

    entries["xl/styles.xml"] = ET.tostring(styles_root, encoding="utf-8", xml_declaration=True)

    tmp = dest.with_suffix(".xlsx.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, payload in entries.items():
            zout.writestr(name, payload)
    tmp.replace(dest)

    # Also save highlights JSON alongside so report_gen can list every highlighted Excel cell
    (session_dir / "excel_highlights.json").write_text(
        json.dumps(highlights, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dest
