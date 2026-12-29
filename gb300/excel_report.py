"""Pure-stdlib (.xlsx OpenXML) auto-filler and theoretical-deviation highlighter.

Reads completed module `run_data.json` files from a session directory, populates the
exported 12-sheet GB300 NVL72 acceptance checklist template without modifying any
formula cells, forces full formula recalculation on open, and highlights cells that
fail checks or deviate excessively from GB300 theoretical / baseline specs.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import statistics
import tarfile
import xml.etree.ElementTree as ET
import zipfile
import zlib

from gb300 import checks, specs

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


def _archive_issue(path, mod, doc):
    """Check the selected run's evidence without extracting logs to disk."""
    # A stopped rerun can leave its directory behind before run_data.json is written.
    prefix = specs.module_dir_prefix(mod) + "_"
    for attempt in path.parent.parent.glob(prefix + "*"):
        if (attempt.name > path.parent.name and re.fullmatch(r"\d{8}_\d{6}(_\d{6})?", attempt.name[len(prefix):])
                and attempt.is_dir() and not (attempt / "run_data.json").is_file()):
            return f"后续运行 {attempt.name} 缺少 run_data.json"
    name = doc.get("run")
    if len(doc.get("trays", {})) != 18:
        return "整柜验收需要 18 台计算托盘的日志"
    required = {f"{name}/trays/{h}_{mod}.tar.gz" for h in doc["trays"]}
    required.add(f"{name}/mut_headnode/events.jsonl")
    summary = None
    try:
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                if member.isfile() and member.size:
                    required.discard(member.name)
                    if member.name == f"{name}/summary.json":
                        summary = json.load(archive.extractfile(member))
    except (OSError, EOFError, tarfile.TarError, zlib.error, ValueError) as exc:
        return f"原始日志包缺失或不可读 {path.name} ({exc})"
    if required:
        return f"{path.name} 缺少 {len(required)} 份主控或托盘日志，包括 {min(required)}"
    if summary != doc:
        return f"{path.name} 内的 summary.json 与本轮 run_data.json 不一致"


def collect_session_runs(session_dir: Path, *, check_baseline_only=False):
    """Select by recorded run times. Copying or unpacking can change file mtimes."""
    if not session_dir.is_dir():
        return {}
    candidates = list(session_dir.glob("*/run_data.json")) + list(session_dir.glob("gb300_*.json"))
    selected = {}
    identity = None
    for p in candidates:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError(f"不能解析会话记录 {p}") from exc
        mod = doc.get("module")
        if not mod:
            run_name = doc.get("run", "")
            for known in specs.MODULE_META:
                if known in run_name:
                    mod = known
                    break
        if mod:
            site = doc.get("site", {})
            current = (doc.get("scope"), site.get("rack_id"), tuple(doc.get("trays", {})))
            if identity is not None and identity != current:
                raise ValueError("同一会话不允许混用不同机柜、验证范围或托盘顺序")
            identity = current
            # Timestamps are UTC ISO strings. Never prefer a PASS on an ambiguous tie.
            order = (doc.get("started") or doc.get("finished", ""), doc.get("finished", ""),
                     doc.get("status") != "PASS", doc.get("run", p.parent.name))
            if mod not in selected or order > selected[mod][0]:
                selected[mod] = order, p, doc
    # The workbook also uses the last measurement when modules share a metric.
    runs_by_mod = {m: selected[m][2] for m in sorted(selected, key=lambda k: selected[k][0])}
    baseline = runs_by_mod.get("00_env")
    if baseline:
        for key, data in list(runs_by_mod.items()):
            if key == "00_env":
                continue
            if data.get("baseline_run") != baseline.get("run") or (data.get("status", "PASS") == "PASS" and any(
                    row.get("uuids") and row["uuids"] != baseline["snapshot"].get(h, {}).get("uuids")
                    for h, row in data.get("snapshot", {}).items())):
                del runs_by_mod[key]
        burn, recovery = runs_by_mod.get("04_burnin_12h"), runs_by_mod.get("09_recovery")
        if recovery and burn and recovery["started"] < burn["finished"]:
            del runs_by_mod["09_recovery"]
    for mod, doc in runs_by_mod.items():
        path = selected[mod][1]
        if doc.get("scope") == "rack" and (not check_baseline_only or mod == "00_env"):
            issue = _archive_issue(path.with_name("raw_logs_archive.tar.gz"), mod, doc)
            if issue:
                doc["status"] = checks.worst((doc.get("status"), "INCOMPLETE"))
                doc.setdefault("results", []).append(dict(host="mut_headnode", item="raw_logs_archive.tar.gz",
                                                          status="INCOMPLETE", detail=issue, optional=False))
                counts = doc.setdefault("counts", {})
                counts["INCOMPLETE"] = counts.get("INCOMPLETE", 0) + 1
        doc["_source_dir"] = path.parent.name
    # A launcher error or a safety stop may leave no new run_data.json.
    # Do not reuse a previous success for that attempt.
    for mod in specs.MODULE_META:
        marker = session_dir / f"batch_{mod[:2]}.status"
        if not marker.is_file() or not (line := marker.read_text(encoding="utf-8", errors="replace").strip()):
            continue
        status, _, reason = line.partition(" ")
        doc = runs_by_mod.get(mod)
        if check_baseline_only:
            if doc:
                doc["status"] = status
            continue
        runs_by_mod[mod] = dict(module=mod, scope="rack", status=status, trays={}, site={},
                                _source_dir=marker.name, _not_run=True, counts={status: 1},
                                results=[dict(host="mut_headnode", item="批次调度", status=status,
                                              detail=reason, optional=False)])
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

    def proven(host, item, module=None):
        rows = [r for r in all_results if r["host"] == host and r["item"] == item
                and (module is None or r["_mod"] == module)]
        return bool(rows) and all(r["status"] == "PASS" for r in rows)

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
    if hpl_pass is not None:
        passed_flag = int(hpl_pass == 1)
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
        if (proven("mut_headnode", "versions", "00_env") and proven("mut_headnode", "rack_devices", "00_env")
                and len(hosts) == exp_trays and all(proven(h, "firmware", "00_env") for h in hosts)):
            put("整柜清点", "F30", 1)
        if proven("mut_headnode", "physical_evidence", "00_env") and all(
                proven(h, "bmc_info.log", "00_env") and proven(h, "bmc_sdr_pre.log", "00_env") for h in hosts):
            put("整柜清点", "F31", len(hosts))
    for ref, key in (("F15", "nvswitch_trays_healthy"), ("F16", "nvswitch_asics"),
                     ("F17", "nvswitch_trays_healthy"), ("F18", "oob_healthy"),
                     ("F23", "bf3_cards"), ("F24", "oob_healthy")):
        put("整柜清点", ref, find_metric(key))
    for ref, key, per in (("F22", "cx8_devices", 4), ("F25", "e1s_drives_detected", 2),
                          ("F26", "m2_drives_detected", 1)):
        vals = [find_metric(key, h, "tray") for h in hosts]
        if len(vals) == exp_trays and None not in vals:
            put("整柜清点", ref, sum(vals), "alert" if sum(vals) != per * exp_trays else "", key)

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
            vol_ue = find_metric("volatile_ue_delta", h, ent)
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
            if proven(h, "Xid"):
                put("GPU健康", f"H{row_n}", 0)
            for col, val in (("I", l4_bad), ("J", remap_anom), ("K", agg_ue)):
                if val is not None:
                    put("GPU健康", f"{col}{row_n}", int(val),
                        ("warn" if col == "K" else "alert") if val else "", f"{h}/{ent} 健康项 {col}={val}")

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

            p2p_obj = find_metric_obj("multinode_device_to_device_memcpy_write_ce_mean_gbs", "mut_headnode", rank_ent)
            if p2p_obj is not None:
                mean_bw = float(p2p_obj["value"])
                note = p2p_obj.get("note", "")
                pm = re.search(r"peers=(\d+)\s+min=([\d.]+)\s+p5=([\d.]+)", note)
                peers = int(pm[1]) if pm else None
                min_bw = float(pm[2]) if pm else None
                p5_bw = float(pm[3]) if pm else None
                floor_bw = thr["mut_rack_all_pairs_p2p_min_gbs"]
                hl = "alert" if mean_bw < floor_bw else ("warn" if mean_bw < thr["mut_healthy_empirical_gbs"] else "")
                put("通信互联", f"E{row_n}", peers)
                put("通信互联", f"F{row_n}", min_bw)
                put("通信互联", f"G{row_n}", p5_bw)
                put("通信互联", f"H{row_n}", mean_bw, hl,
                    f"{h}/{ent} NVLink P2P 均值 {mean_bw} GB/s (理论 900 GB/s, 红线 {floor_bw} GB/s)")
                if find_metric("mut_verified") == 1 and peers == exp_gpus - 1:
                    put("通信互联", f"I{row_n}", 0)
                if proven(h, "nvlink_delta", "02_comm_nvlink"):
                    put("通信互联", f"J{row_n}", 0)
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
                if all(proven(h, f"{kind}_gpu{g}.log", "01_gpu") for kind in ("bf16", "fp8", "fp4")):
                    put("GPU算力", f"G{row_n}", 0)
                put("GPU算力", f"M{row_n}", f"{h} ({'GPU-STREAM' if use_stream else 'nvbandwidth-copy'})")

    # 7. Sheet `供电与长稳`
    for i, k in enumerate(("gpu", "hbm", "cpu"), 18):
        put("供电与长稳", f"F{i}", site.get("sensor_max_c", {}).get(k, thr[f"{k}_temp_max_c"]))
    put("供电与长稳", "F21", max(12, site.get("burnin_min_seconds", 43200) / 3600))

    def extreme(key, op=max):
        return op((m["value"] for m in all_metrics if m["name"] == key), default=None)

    for num, key, op in ((9, "rack_w", max), (13, "in_c", max), (14, "out_c", max),
                         (15, "flow", min), (16, "dp", min)):
        val = extreme(f"{key}_{op.__name__}", op)
        scale = 1000 if num == 9 else 1
        if val is not None:
            put("供电与长稳", f"G{num}", val / scale)
            for meter in site.get("meters", []):
                if key in meter.get("ranges", {}):
                    put("供电与长稳", f"F{num}", meter["ranges"][key][int(op is max)] / scale)
    put("供电与长稳", "G17", extreme("leak_events"))
    gpu_kw_peak = find_metric("burnin_gpu_total_peak_kw") or find_metric("power_gpu_total_peak_kw")
    gpu_kw_avg = find_metric("burnin_gpu_total_avg_kw") or find_metric("power_gpu_total_avg_kw")
    if gpu_kw_peak is not None:
        put("供电与长稳", "J9", f"仅GPU峰值合计 {gpu_kw_peak} kW (理论TDP合计 {peaks['rack_gpu_tdp_sum_kw']} kW)")
    if gpu_kw_avg is not None:
        put("供电与长稳", "J10", f"仅GPU持续均值 {gpu_kw_avg} kW")

    g_tmax = max((m["value"] for m in all_metrics if m["name"] in ("burnin_gpu_temp_max_c", "power_gpu_temp_max_c")), default=None)
    h_tmax = max((m["value"] for m in all_metrics if m["name"] in ("burnin_hbm_temp_max_c", "power_hbm_temp_max_c")), default=None)
    c_tmax = max((m["value"] for m in all_metrics if m["name"] in ("burnin_cpu_temp_max_c", "power_cpu_temp_max_c")), default=None)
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
        for ref, item in (("G22", "boot_post.log"), ("G26", "PCIe_AER")):
            if len(hosts) == exp_trays and all(proven(h, item, "04_burnin_12h") for h in hosts):
                put("供电与长稳", ref, 0)
        for ref, key, count in (("G23", "dropped_gpus", exp_trays),
                                ("G24", "volatile_ue_delta", exp_gpus),
                                ("G27", "burnin_thermal_throttle_events", 1)):
            vals = {(m["host"], m["entity"]): m["value"] for m in b_doc.get("metrics", [])
                    if m["name"] == key and m["value"] is not None}
            if len(vals) == count:
                put("供电与长稳", ref, sum(vals.values()), "alert" if any(vals.values()) else "", key)
        for m in b_doc.get("metrics", []):
            if m["name"] == "sustained_collective_errors":
                put("供电与长稳", "G25", m["value"])

    rec_trays = find_metric("recovered_compute_trays")
    if rec_trays is not None:
        put("供电与长稳", "G28", int(rec_trays), "alert" if int(rec_trays) < exp_trays else "",
            f"重启恢复正常托盘 {rec_trays}/{exp_trays}")
        same_dom = next((m["value"] for m in runs_by_mod.get("09_recovery", {}).get("metrics", [])
                         if m["name"] == "same_domain_gpus"), None)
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
        samples = [m for m in all_metrics if m["_mod"] == "02_comm_nvlink"
                   and m["entity"] == ent and m["name"] == f"{sz_tag}_oop_busbw"]
        if g_scale == 4 and {m["host"] for m in samples} != set(hosts):
            continue
        if samples:
            m_obj = min(samples, key=lambda m: float(m["value"]))
            bw = float(m_obj["value"])
            note = m_obj.get("note", "")
            tm = re.search(r"time_us=([\d.]+)", note)
            errs = [re.search(r"\bwrong=(\d+) ip_wrong=(\d+)", m.get("note", "")) for m in samples]
            wrong = sum(int(s[1]) + int(s[2]) for s in errs) if all(errs) else None
            hl = "alert" if (wrong or (pub_ref and bw < pub_ref * 0.90)) else ""
            put("集合通信", f"F{r_num}", bw, hl,
                f"{g_scale}卡 {op} {sz_tag} busbw={bw} GB/s < 复核线 {round(pub_ref*0.9,2) if pub_ref else 0}")
            if tm:
                put("集合通信", f"G{r_num}", float(tm[1]))
            put("集合通信", f"H{r_num}", wrong, "alert" if wrong else "", f"NCCL #wrong={wrong}")

    # 10. Sheet `外部网络` (CX-8 rows 9..80 = 18*4, BF3 rows 81..116 = 18*2)
    net_cfg = site.get("network") or []
    rdma_rails = [i for i, r in enumerate(net_cfg) if r.get("kind") == "rdma"]
    tcp_rails = [i for i, r in enumerate(net_cfg) if r.get("kind") == "tcp"]
    for h, t_idx in host_idx.items():
        for kind, rails, offset, per, rate_exp, bw_exp in (
                ("rdma", rdma_rails, 9, 4, 800, thr["cx8_rdma_min_gbps"]),
                ("tcp", tcp_rails, 81, 2, 200, thr["bf3_tcp_port_min_gbps"])):
            for port, idx in enumerate(rails[:per]):
                row_n = offset + t_idx * per + port
                cfg = net_cfg[idx]
                if not cfg.get("device") or not cfg.get("port"):
                    continue
                pid = f"{cfg['device']}:{cfg['port']}"
                for col, metric, entity, floor in (
                        ("E", "negotiated_rate_gbps", pid, rate_exp),
                        ("F", "throughput_gbps", f"{kind}_{idx}_tx", bw_exp),
                        ("G", "throughput_gbps", f"{kind}_{idx}_rx", bw_exp),
                        ("H", "fec_err_delta", pid, None), ("I", "link_downed_delta", pid, None)):
                    val = find_metric(metric, h, entity)
                    if val is not None:
                        bad = val < floor if floor is not None else val != 0
                        put("外部网络", f"{col}{row_n}", val, "alert" if bad else "", f"{h} {pid} {metric}={val}")
                put("外部网络", f"L{row_n}", f"{h} {pid}")

    # 11. Sheet CPU与内存. Visible NUMA size does not prove nominal capacity.
    for h, t_idx in host_idx.items():
        edac = [m["value"] for m in all_metrics if m["host"] == h and m["name"] == "edac_ue_delta"]
        for s in range(2):
            row_n = 9 + t_idx * 2 + s
            ent = f"CPU{s}"
            cores_per_sock = find_metric("node_cores", h, ent)
            mem = find_metric("node_memory_gib", h, ent)
            fma = find_metric("single_core_fp64_fma_gops", h, ent)
            triad = find_metric("local_triad_gbs", h, ent)
            rem_triad = find_metric("remote_triad_gbs", h, ent)
            if fma is not None or triad is not None or cores_per_sock is not None:
                put("CPU与内存", f"C{row_n}", cores_per_sock,
                    "alert" if cores_per_sock != arch["cores_per_cpu"] else "", f"{h}/{ent} 核数异常")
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
                if all(proven(h, "stress.log", mod) for mod in ("05_cpu", "06_memory")):
                    put("CPU与内存", f"H{row_n}", 0)
                if len(edac) == 2:
                    put("CPU与内存", f"I{row_n}", sum(edac), "alert" if any(edac) else "", f"{h} EDAC UE 增长")
                put("CPU与内存", f"L{row_n}", f"{h} NUMA {mem} GiB" if mem else h)

    # 12. Always use the explicitly verified slot and namespace.
    for h, t_idx in host_idx.items():
        for actual_slot in range(3):
            devices = {m["entity"] for m in all_metrics if m["host"] == h and m["name"] == "slot"
                       and m["value"] == f"D{actual_slot}"}
            if len(devices) != 1:
                continue
            dev_path = devices.pop()
            cm = find_metric_obj("capacity_tb", h, dev_path)
            if not cm:
                continue
            row_n = 9 + t_idx * 3 + actual_slot
            fio_r = find_metric("fio_read_gbs", h, dev_path)
            fio_w = find_metric("fio_write_gbs", h, dev_path)
            fio_rr = find_metric("fio_randread_iops", h, dev_path)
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
            if fio_r is not None:
                rv = float(fio_r)
                ref_r = thr["nvme_m2_seq_read_ref_gbs"] if actual_slot == 2 else thr["nvme_e1s_seq_read_ref_gbs"]
                put("存储", f"H{row_n}", rv,
                    "alert" if rv < ref_r * thr["nvme_seq_read_ratio_min"] else "",
                    f"{h}/{ctrl_name} 顺序读 {rv} GB/s < 复核线 {round(ref_r*0.8, 2)} GB/s")
            if actual_slot < 2 and fio_w is not None:
                wv = float(fio_w)
                put("存储", f"I{row_n}", wv)
            if fio_rr is not None:
                rrv = float(fio_rr)
                put("存储", f"J{row_n}", round(rrv, 1))
            if smart_a is not None:
                put("存储", f"K{row_n}", int(smart_a), "alert" if int(smart_a) > 0 else "", f"{h}/{ctrl_name} SMART 告警")
            if med_err is not None:
                put("存储", f"L{row_n}", int(med_err), "alert" if int(med_err) > 0 else "", f"{h}/{ctrl_name} 介质错误={med_err}")
            put("存储", f"N{row_n}", f"{h} {dev_path} {cm.get('note', '')}".strip())

    return plan, highlights


def generate_session_excel(session_dir: Path, template_path: Path = None, out_path: Path = None, *, runs_by_mod=None):
    """Fill and highlight the Feishu `.xlsx` checklist for `session_dir`. Returns written Path."""
    tpl = Path(template_path or TEMPLATE_DEFAULT)
    if not tpl.is_file():
        return None
    if runs_by_mod is None:
        runs_by_mod = collect_session_runs(session_dir)
    if not runs_by_mod or any(d.get("scope") != "rack" for d in runs_by_mod.values()):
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

    # A manually edited or older workbook must stay byte-for-byte intact.
    base = dest
    i = 0
    while dest.exists():
        sig = dest.with_suffix(".auto.sha256")
        if sig.is_file() and sig.read_text().strip() == hashlib.sha256(dest.read_bytes()).hexdigest():
            break
        i += 1
        dest = base.with_name(f"{base.stem}_自动更新{i}.xlsx")
    tmp = dest.with_suffix(".xlsx.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, payload in entries.items():
            zout.writestr(name, payload)
    tmp.replace(dest)
    dest.with_suffix(".auto.sha256").write_text(hashlib.sha256(dest.read_bytes()).hexdigest(), encoding="ascii")
    (session_dir / "auto_workbook.txt").write_text(dest.name, encoding="utf-8")

    # Also save highlights JSON alongside so report_gen can list every highlighted Excel cell
    (session_dir / "excel_highlights.json").write_text(
        json.dumps(highlights, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dest
