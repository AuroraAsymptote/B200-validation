"""Deterministic, rule-based GB300 NVL72 acceptance summary report generator (zero AI).

Compares measured metrics from a test session against authoritative GB300 NVL72
theoretical peaks & review thresholds (`configs/gb300_theoretical_specs.json`),
summarizes completed vs failed vs skipped vs untested modules, and highlights key
risks and action items in `.md` and `.txt` formats.
"""
import argparse
import datetime as dt
import json
import os
import re
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gb300 import checks as ck
from gb300 import excel_report
from gb300 import specs

ALL_MODULES = tuple(specs.MODULE_META.keys())


def _metric_stats(all_metrics, name, entity_filter=None):
    rows = []
    for m in all_metrics:
        if m["name"] != name:
            continue
        if entity_filter and not entity_filter(m["entity"]):
            continue
        try:
            v = float(m["value"])
            rows.append((v, f"{m['host']}/{m['entity']}", m))
        except (ValueError, TypeError):
            continue
    if not rows:
        return None
    vals = [r[0] for r in rows]
    min_row = min(rows, key=lambda x: x[0])
    max_row = max(rows, key=lambda x: x[0])
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    spread_pct = ((max_row[0] - min_row[0]) * 100.0 / mean) if mean > 0 else 0.0
    min_med_ratio = (min_row[0] / med) if med > 0 else 0.0
    return {
        "count": len(vals),
        "min": round(min_row[0], 3),
        "min_loc": min_row[1],
        "median": round(med, 3),
        "mean": round(mean, 3),
        "max": round(max_row[0], 3),
        "max_loc": max_row[1],
        "spread_pct": round(spread_pct, 2),
        "min_med_ratio": round(min_med_ratio, 4),
    }


def hardware_coverage(runs):
    """Count measured entities, independently of their performance verdicts."""
    hosts = next((list(doc["trays"]) for doc in runs.values() if doc.get("trays")), [])
    rows = []
    for module, label, expected, keys in (
            ("01_gpu", "GPU", 4, ("bf16_median_tflops", "fp8_median_tflops", "fp4_median_tflops",
                                   "hbm_stream_triad_tbs", "hbm_copy_sm_gbs", "c2c_h2d_gbs", "c2c_d2h_gbs")),
            ("05_cpu", "Grace", 2, ("single_core_fp64_fma_gops",)),
            ("05_cpu", "核", 144, ("core_fp64_fma_gops",)),
            ("06_memory", "内存", 2, ("local_triad_gbs", "remote_triad_gbs")),
            ("07_storage", "NVMe", 3, ("fio_read_gbs", "fio_randread_iops")),
            ("08_network", "网口", 6, ("negotiated_rate_gbps", "fec_err_delta", "link_downed_delta")),
            ("04_burnin_12h", "长稳 GPU", 4, ("burnin_power_avg_w",))):
        if module not in runs or runs[module].get("_not_run"):
            continue
        by_host = {h: {} for h in hosts}
        for m in runs[module].get("metrics", []):
            if m["host"] in by_host and m["value"] is not None:
                by_host[m["host"]].setdefault(m["entity"], set()).add(m["name"])
        for h, entities in by_host.items():
            seen = {e for e, names in entities.items() if set(keys) <= names}
            missing = []
            if label in ("GPU", "长稳 GPU", "Grace", "内存", "核"):
                have = {int(re.search(r"(\d+)$", e)[1]) for e in seen}
                missing = sorted(set(range(expected)) - have)
            rows.append((label, h, len(seen), expected, missing))
    return rows


def generate_session_report(session_dir: Path, *, runs_by_mod=None):
    """Generate deterministic Markdown & plain-text acceptance summary reports."""
    session_dir = Path(session_dir).resolve()
    if runs_by_mod is None:
        runs_by_mod = excel_report.collect_session_runs(session_dir)
    if not runs_by_mod:
        return None, None

    spec_doc = specs.load_specs()
    arch = spec_doc["rack_architecture"]
    peaks = spec_doc["theoretical_peaks"]
    thr = spec_doc["review_thresholds"]

    rack = all(d.get("scope") == "rack" for d in runs_by_mod.values())
    scope = "整柜验收" if rack else "部件功能验证（不作为整柜验收结论）"
    highlights = excel_report.build_autofill_plan(runs_by_mod, spec_doc)[1] if rack else []

    all_metrics = []
    failures = []
    incompletes = []
    mandatory_skips = []
    optional_skips = []

    for mod in ALL_MODULES:
        if mod not in runs_by_mod:
            continue
        doc = runs_by_mod[mod]
        for m in doc.get("metrics", []):
            mc = dict(m)
            mc["_mod"] = mod
            all_metrics.append(mc)
        for r in doc.get("results", []):
            rc = dict(r)
            rc["_mod"] = mod
            rc["_dir"] = doc.get("_source_dir", mod)
            st = rc["status"]
            if st in ("FAIL", "ERROR"):
                failures.append(rc)
            elif st == "INCOMPLETE":
                incompletes.append(rc)
            elif st == "SKIP":
                if rc.get("optional"):
                    optional_skips.append(rc)
                else:
                    mandatory_skips.append(rc)

    executed_mods = [m for m in ALL_MODULES if m in runs_by_mod and not runs_by_mod[m].get("_not_run")]
    unrun_mods = [m for m in ALL_MODULES if m not in runs_by_mod]
    coverage = hardware_coverage(runs_by_mod) if rack else []
    statuses = [doc["status"] for doc in runs_by_mod.values()]
    gaps = [row for row in coverage if row[2] != row[3] or row[4]]
    if gaps:
        statuses.append("INCOMPLETE")
    if unrun_mods or mandatory_skips or any(not r.get("optional") for r in incompletes) or not rack:
        statuses.append("INCOMPLETE")
    statuses.extend(r["status"] for r in failures)
    overall_status = ck.worst(statuses)

    # Build Theoretical vs Measured Comparison Rows
    comp_rows = []

    def add_comp(cat, label, unit, theo_val, ref_line, stat_dict, single_val=None, higher_better=True):
        if stat_dict is None and single_val is None:
            comp_rows.append({
                "category": cat, "item": label, "unit": unit,
                "theoretical": f"{theo_val}" if theo_val is not None else "-",
                "threshold": f"{ref_line}" if ref_line is not None else "-",
                "measured": "未测", "peak_pct": "-", "spread": "-", "verdict": "未测",
            })
            return
        if stat_dict is not None:
            val = stat_dict["median"] if stat_dict["count"] > 1 else stat_dict["mean"]
            meas_str = (f"中位 {stat_dict['median']} (最低 {stat_dict['min']} @ {stat_dict['min_loc']}, n={stat_dict['count']})"
                        if stat_dict["count"] > 1 else f"{val}")
            spread_str = f"极差 {stat_dict['spread_pct']}% / 最低中位比 {stat_dict['min_med_ratio']*100:.1f}%" if stat_dict["count"] > 1 else "-"
            check_v = stat_dict["min"] if higher_better else stat_dict["max"]
        else:
            val = single_val
            check_v = single_val
            meas_str = f"{single_val}"
            spread_str = "-"

        pct_str = "-"
        if theo_val and isinstance(theo_val, (int, float)) and theo_val > 0 and isinstance(val, (int, float)):
            pct_str = f"{(val / theo_val) * 100.0:.1f}%"

        verdict = "正常"
        if isinstance(ref_line, (int, float)) and isinstance(check_v, (int, float)):
            if higher_better and check_v < ref_line:
                verdict = "低于复核线 [重点关注]"
            elif (not higher_better) and check_v > ref_line:
                verdict = "超出限值 [重点关注]"
        if higher_better and stat_dict and stat_dict["count"] > 1 and stat_dict["min_med_ratio"] < 0.90:
            verdict = "个体离散过大(慢卡/慢盘) [重点关注]"

        comp_rows.append({
            "category": cat, "item": label, "unit": unit,
            "theoretical": f"{theo_val}" if theo_val is not None else "-",
            "threshold": (f">= {ref_line}" if higher_better else f"<= {ref_line}") if isinstance(ref_line, (int, float)) else (str(ref_line) if ref_line else "-"),
            "measured": meas_str,
            "peak_pct": pct_str,
            "spread": spread_str,
            "verdict": verdict,
        })

    def last_val(name, entity=None):
        for m in reversed(all_metrics):
            if m["name"] == name and (entity is None or m["entity"] == entity):
                try:
                    return float(m["value"])
                except (ValueError, TypeError):
                    return m["value"]
        return None

    # Populate key GB300 theoretical comparison items
    add_comp("整柜组网", "同 Fabric 域 GPU 数量", "张", arch["gpus_total"], arch["gpus_total"],
             None, last_val("same_domain_gpus"), True)
    add_comp("整柜组网", "NVLink 5 有效端点总数", "个", peaks["nvlink_rack_endpoints"], peaks["nvlink_rack_endpoints"],
             None, last_val("total_active_nvlink_endpoints"), True)
    add_comp("整柜互联", "托盘内 4 卡 P2P 最低均值", "GB/s", peaks["nvlink_gpu_unidir_gbs"], thr["sut_intra_tray_p2p_min_gbs"],
             None, last_val("sut_min_tray_mean_gbs"), True)
    add_comp("整柜互联", "72 卡 5112 对全互联均值", "GB/s", peaks["nvlink_gpu_unidir_gbs"], thr["mut_rack_all_pairs_p2p_min_gbs"],
             None, last_val("mut_all_pairs_mean_gbs"), True)
    add_comp("整柜计算", "整柜 HPL-MxP (FP16 LU)", "PFLOP/s", peaks["rack_bf16_dense_pflops"], "PASSED",
             None, last_val("hpl_mxp_lu_pflops") or last_val("hpl_mxp_pflops"), True)
    add_comp("整柜计算", "整柜 HPL-MxP (FP8 LU)", "PFLOP/s", peaks["rack_fp8_dense_pflops"], "PASSED",
             None, last_val("hpl_mxp_fp8_lu_pflops"), True)

    add_comp("GPU算力", "单卡 BF16 稠密 GEMM", "TFLOP/s", peaks["gpu_bf16_dense_tflops"], thr["gpu_bf16_alert_min_tflops"],
             _metric_stats(all_metrics, "bf16_median_tflops"), None, True)
    add_comp("GPU算力", "单卡 FP8 稠密 GEMM", "TFLOP/s", peaks["gpu_fp8_dense_tflops"], thr["gpu_fp8_alert_min_tflops"],
             _metric_stats(all_metrics, "fp8_median_tflops"), None, True)
    add_comp("GPU算力", "单卡 FP4 稠密 GEMM", "TFLOP/s", peaks["gpu_fp4_dense_tflops"], thr["gpu_fp4_alert_min_tflops"],
             _metric_stats(all_metrics, "fp4_median_tflops"), None, True)
    add_comp("GPU算力", "单卡 TF32 稠密 GEMM", "TFLOP/s", peaks["gpu_tf32_dense_tflops"], None,
             _metric_stats(all_metrics, "tf32_median_tflops"), None, True)
    add_comp("GPU算力", "单卡 fp64emu2 (Ozaki-II)", "GFLOP/s", None, None,
             _metric_stats(all_metrics, "fp64emu2_mean"), None, True)

    hbm_s_stat = _metric_stats(all_metrics, "hbm_stream_triad_tbs")
    hbm_c_stat = _metric_stats(all_metrics, "hbm_copy_sm_tbs")
    if hbm_s_stat:
        add_comp("GPU显存", "单卡 HBM3e STREAM Triad", "TB/s", peaks["gpu_hbm3e_bw_tbs"], thr["gpu_hbm_stream_alert_min_tbs"],
                 hbm_s_stat, None, True)
    else:
        add_comp("GPU显存", "单卡 HBM3e 本地拷贝(copy_sm)", "TB/s", peaks["gpu_hbm3e_bw_tbs"], thr["gpu_hbm_copy_alert_min_tbs"],
                 hbm_c_stat, None, True)

    add_comp("C2C互联", "NVLink-C2C H2D 单向带宽", "GB/s", peaks["c2c_gpu_unidir_gbs"], thr["c2c_unidir_alert_min_gbs"],
             _metric_stats(all_metrics, "c2c_h2d_sm_gbs") or _metric_stats(all_metrics, "c2c_h2d_gbs"), None, True)
    add_comp("C2C互联", "NVLink-C2C D2H 单向带宽", "GB/s", peaks["c2c_gpu_unidir_gbs"], thr["c2c_unidir_alert_min_gbs"],
             _metric_stats(all_metrics, "c2c_d2h_sm_gbs") or _metric_stats(all_metrics, "c2c_d2h_gbs"), None, True)

    for n in (4, 8, 64, 72):
        for op in ("allreduce", "alltoall", "allgather", "reduce_scatter"):
            ref = thr["nccl_72gpu_8g_allreduce_min_gbs"] if n == 72 and op == "allreduce" else None
            add_comp("集合通信", f"NCCL {n} GPU {op} (8 GiB)", "GB/s", peaks["nvlink_gpu_unidir_gbs"], ref,
                     _metric_stats(all_metrics, "8G_oop_busbw", lambda e: e == f"{n}GPU_{op}"), None, True)

    add_comp("外部网络", "CX-8 GPUDirect RDMA 单轨吞吐", "Gb/s", arch["cx8_rate_gbps"], thr["cx8_rdma_min_gbps"],
             _metric_stats(all_metrics, "throughput_gbps", lambda e: e.startswith("rdma_")), None, True)
    add_comp("外部网络", "CX-8 多轨同向并发总吞吐", "Gb/s", arch["cx8_rate_gbps"] * arch["cx8_nics_per_tray"], None,
             _metric_stats(all_metrics, "concurrent_rdma_total_gbps"), None, True)
    add_comp("外部网络", "CX-8 RDMA 8B 读延迟", "us", None, 10.0,
             _metric_stats(all_metrics, "rdma_8b_avg_lat_us"), None, False)
    add_comp("外部网络", "BF3 B3240 TCP 单口吞吐", "Gb/s", arch["bf3_port_rate_gbps"], thr["bf3_tcp_port_min_gbps"],
             _metric_stats(all_metrics, "throughput_gbps", lambda e: e.startswith("tcp_")), None, True)

    add_comp("外部网络", "BF3 双口并发总吞吐", "Gb/s", arch["bf3_port_rate_gbps"] * 2, 360,
             _metric_stats(all_metrics, "concurrent_tcp_total_gbps"), None, True)
    add_comp("CPU与内存", "Grace 全核并发时逐核 FMA", "Gop/s", peaks["grace_single_core_fp64_fma_gops"], None,
             _metric_stats(all_metrics, "core_fp64_fma_gops"), None, True)
    add_comp("CPU与内存", "Grace 单核 FP64 SIMD FMA", "Gop/s", peaks["grace_single_core_fp64_fma_gops"], thr["grace_fma_alert_min_gops"],
             _metric_stats(all_metrics, "single_core_fp64_fma_gops"), None, True)
    add_comp("CPU与内存", "单颗 Grace 本地 STREAM Triad", "GB/s", peaks["grace_socket_lpddr5x_bw_gbs"], thr["grace_local_triad_alert_min_gbs"],
             _metric_stats(all_metrics, "local_triad_gbs"), None, True)
    add_comp("CPU与内存", "整托盘双路 STREAM Triad", "GB/s", peaks["grace_tray_lpddr5x_bw_gbs"], None,
             _metric_stats(all_metrics, "tray_triad_gbs"), None, True)

    add_comp("本地存储", "NVMe PCIe 协商速率", "GT/s", arch["nvme_pcie_gts"], arch["nvme_pcie_gts"],
             _metric_stats(all_metrics, "pcie_gts"), None, True)
    add_comp("本地存储", "NVMe 1M QD32 顺序读", "GB/s", arch["nvme_pcie_link_ceiling_gbs"],
             round(thr["nvme_m2_seq_read_ref_gbs"] * thr["nvme_seq_read_ratio_min"], 2),
             _metric_stats(all_metrics, "fio_read_gbs"), None, True)
    add_comp("本地存储", "NVMe 4K QD64 随机读", "IOPS", None, None,
             _metric_stats(all_metrics, "fio_randread_iops"), None, True)

    add_comp("功耗与长稳", "整柜 GPU 峰值总功率", "kW", peaks["rack_gpu_tdp_sum_kw"], None,
             None, last_val("burnin_gpu_total_peak_kw") or last_val("power_gpu_total_peak_kw"), True)
    add_comp("功耗与长稳", "GPU 核心最高温度", "C", None, thr["gpu_temp_max_c"],
             None, last_val("burnin_gpu_temp_max_c") or last_val("power_gpu_temp_max_c"), False)
    add_comp("功耗与长稳", "HBM3e 显存最高温度", "C", None, thr["hbm_temp_max_c"],
             None, last_val("burnin_hbm_temp_max_c") or last_val("power_hbm_temp_max_c"), False)
    add_comp("功耗与长稳", "Grace CPU 核心最高温度", "C", None, thr["cpu_temp_max_c"],
             None, last_val("burnin_cpu_temp_max_c") or last_val("power_cpu_temp_max_c"), False)
    add_comp("功耗与长稳", "热降频 / 硬件制动次数", "次", 0, 0,
             None, last_val("burnin_thermal_throttle_events") if last_val("burnin_thermal_throttle_events") is not None else last_val("power_thermal_throttle_events"), False)

    # Assemble Priority Attention bullets (deterministic rule engine)
    attention_p0 = []
    for f in failures:
        opt_tag = "[选测] " if f.get("optional") else "[必测] "
        attention_p0.append(
            f"{opt_tag}模块 `{f['_mod']}` 托盘 `{f['host']}` 检查项 `{f['item']}` 状态 **{f['status']}**：{f['detail']}（日志目录: `{f['_dir']}`）"
        )
    for inc in incompletes:
        if not inc.get("optional"):
            attention_p0.append(
                f"[证据未齐 INCOMPLETE] 模块 `{inc['_mod']}` 托盘 `{inc['host']}` 检查项 `{inc['item']}`：{inc['detail']}"
            )

    attention_p1 = []
    for hl in highlights:
        lvl = "严重偏差(红标)" if hl["level"] == "alert" else "关注偏差(黄标)"
        attention_p1.append(
            f"[{lvl}] 验收表 `{hl['sheet']}!{hl['cell']}` = `{hl['value']}` — {hl['reason']}"
        )
    for cr in comp_rows:
        if "[重点关注]" in cr["verdict"]:
            attention_p1.append(
                f"[性能基线偏离] {cr['category']} `{cr['item']}` 实测 `{cr['measured']}` {cr['unit']} "
                f"（理论峰值 {cr['theoretical']}，复核要求 {cr['threshold']}，占峰值 {cr['peak_pct']}）"
            )

    attention_p2 = []
    if unrun_mods:
        names = [f"{m}({specs.module_title(m)})" for m in unrun_mods]
        attention_p2.append(f"当前会话尚有 **{len(unrun_mods)}/{len(ALL_MODULES)}** 个模块未执行：{', '.join(names)}")
    skipped = {}
    for inc in incompletes:
        if inc.get("optional"):
            attention_p2.append(f"[选测 INCOMPLETE] `{inc['_mod']}` `{inc['item']}` {inc['host']}　{inc['detail']}")
    for s in mandatory_skips + optional_skips:
        label = "选测" if s.get("optional") else "必测"
        key = (label, s["_mod"], s["item"], s["detail"])
        skipped.setdefault(key, set()).add(s["host"])
    for (label, mod, item, reason), hosts in skipped.items():
        attention_p2.append(f"[{label} SKIP] `{mod}` `{item}` {'、'.join(sorted(hosts))}　{reason}")

    ts_tag = session_dir.name.removeprefix("session_")
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    book = session_dir / "auto_workbook.txt"
    xlsx_name = book.read_text(encoding="utf-8").strip() if rack and book.is_file() else "未生成"
    inv_files = sorted(session_dir.glob("GB300_NVL72_软硬件配置与版本清册_*.md"))
    inv_name = inv_files[-1].name if inv_files else "待运行 00_env 生成"

    # Build Markdown report
    md = []
    md.append(f"# NVIDIA GB300 NVL72 {scope}自动总结报告")
    md.append("")
    md.append(f"- **生成时间**：`{now_str}`（由规则引擎程序确定性生成，零 AI 推断）")
    md.append(f"- **会话目录**：`{session_dir.name}`")
    md.append(f"- **整柜自动检查总评**：**`{overall_status}`**（已测 {len(executed_mods)}/{len(ALL_MODULES)} 个模块，失败/错误记录 {len(failures)} 条，必测跳过 {len(mandatory_skips)} 条，Excel 偏差高亮 {len(highlights)} 处）")
    md.append(f"- **软硬件版本与型号清册**：`{inv_name}`")
    md.append(f"- **自动回填验收表格**：`{xlsx_name}`（红底粗体=不达标/严重偏离理论基线；黄底粗体=轻度偏离需复核）")
    md.append(f"- **理论规格依据文件**：`configs/gb300_theoretical_specs.json`")
    md.append("")

    md.append("## 一、重点关注与优先处置事项（Executive Attention）")
    md.append("")
    if overall_status == "PASS" and not attention_p0 and not attention_p1 and not attention_p2:
        md.append("- **自动检查已通过。人工凭证与未回填项须独立核签。**")
    else:
        if attention_p0:
            md.append(f"### 1. 失败 / 错误 / 证据不完整项（共 {len(attention_p0)} 项 — 必须解决后方可签收）")
            for item in attention_p0:
                md.append(f"- {item}")
            md.append("")
        if attention_p1:
            md.append(f"### 2. 与理论值差异过大 / 慢卡木桶效应高亮项（共 {len(attention_p1)} 项 — 建议重点复核）")
            for item in attention_p1[:40]:
                md.append(f"- {item}")
            if len(attention_p1) > 40:
                md.append(f"- ... 其余 {len(attention_p1) - 40} 处已在 `{xlsx_name}` 对应单元格标色高亮")
            md.append("")
        if attention_p2:
            md.append(f"### 3. 未执行模块与跳过原因（共 {len(attention_p2)} 项）")
            for item in attention_p2:
                md.append(f"- {item}")
            md.append("")

    md.append("## 二、10 大验收测试模块完成度总览")
    md.append("")
    md.append("| 模块编号 | 测试名称 | 状态 | 必测 PASS / FAIL / ERR / INC / SKIP | 选测 PASS / SKIP | 结果子目录 |")
    md.append("|---|---|---|---|---|---|")
    for mod in ALL_MODULES:
        title = specs.module_title(mod)
        if mod not in runs_by_mod:
            md.append(f"| `{mod}` | {title} | **未执行 (NOT_RUN)** | - | - | - |")
            continue
        doc = runs_by_mod[mod]
        c = doc.get("counts", {})
        oc = doc.get("optional_counts", {})
        c_str = f"{c.get('PASS',0)} / {c.get('FAIL',0)} / {c.get('ERROR',0)} / {c.get('INCOMPLETE',0)} / {c.get('SKIP',0)}"
        o_str = f"{oc.get('PASS',0)} / {oc.get('SKIP',0)}"
        md.append(f"| `{mod}` | {title} | **`{doc['status']}`** | {c_str} | {o_str} | `{doc.get('_source_dir','')}` |")
    md.append("")

    if coverage:
        md.extend(["### 硬件实测覆盖", "", "数量只表示已取得测量值，合格性见模块判定。", "",
                   "| 对象 | 实测 / 应测 | 缺测托盘及本机编号 |", "|---|---|---|"])
        for label in dict.fromkeys(row[0] for row in coverage):
            measured = sum(row[2] for row in coverage if row[0] == label)
            total = sum(row[3] for row in coverage if row[0] == label)
            missing = [f"{h} ({n}/{expected}) " + (",".join(map(str, ids)) if n else "全缺")
                       for k, h, n, expected, ids in gaps if k == label]
            md.append(f"| {label} | {measured}/{total} | {'、'.join(missing) or '无'} |")
        md.append("")
    md.append("## 三、实测结果 vs GB300 NVL72 理论峰值与验收复核线对照表")
    md.append("")
    md.append("| 类别 | 关键参数指标 | 单位 | GB300 理论峰值 | 验收复核线 | 本次实测值 | 占理论峰值比 | 个体离散度 / 慢卡比 | 判定评估 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in comp_rows:
        md.append(
            f"| {r['category']} | {r['item']} | {r['unit']} | {r['theoretical']} | {r['threshold']} | "
            f"{r['measured']} | {r['peak_pct']} | {r['spread']} | {r['verdict']} |"
        )
    md.append("")

    md.append("## 四、GB300 NVL72 整柜硬件理论规格速查（存档基准）")
    md.append("")
    md.append(f"- **计算与内存**：{arch['compute_trays']} 台计算托盘 × {arch['grace_cpus_per_tray']} 颗 72 核 Grace CPU = **{arch['grace_cpus_total']} 颗 CPU / {arch['cores_total']} 物理核**（64 KiB 页，单核 FP64 FMA 理论 **{peaks['grace_single_core_fp64_fma_gops']} Gop/s** @3.3GHz）；每颗 480 GB LPDDR5X（理论带宽 **{peaks['grace_socket_lpddr5x_bw_gbs']} GB/s/颗**），全柜 **{arch['host_mem_gb_total']} GB / {peaks['rack_lpddr5x_bw_tbs']} TB/s**。")
    md.append(f"- **GPU 算力与显存**：{arch['gpus_total']} 张 Blackwell Ultra GPU（每托盘 4 张），每卡标称 **{arch['hbm_nominal_gb_per_gpu']} GB**（数据表 {arch['hbm_datasheet_gb_per_gpu']} GB）HBM3e、峰值带宽 **{peaks['gpu_hbm3e_bw_tbs']} TB/s/卡**（整柜 **{peaks['rack_hbm3e_bw_tbs']} TB/s**）；稠密算力理论峰值 **BF16 {peaks['gpu_bf16_dense_tflops']} / FP8 {peaks['gpu_fp8_dense_tflops']} / FP4 {peaks['gpu_fp4_dense_tflops']} TFLOP/s/卡**（整柜 **180 / 360 / 1,080 PFLOP/s**）。")
    md.append(f"- **NVLink 5 与 C2C 全互联**：9 台 NVLink Switch 托盘（**{arch['nvswitch_asics_total']} 颗 NVSwitch ASIC**），每卡 18×50 GB/s = **单向 {peaks['nvlink_gpu_unidir_gbs']} GB/s / 双向 {peaks['nvlink_gpu_bidir_gbs']} GB/s**，全柜 **{peaks['nvlink_rack_endpoints']} 端点 / {peaks['nvlink_rack_directed_pairs']} 有向对 / 双向 {peaks['nvlink_rack_bidir_tbs']} TB/s**；NVLink-C2C 双向 **{peaks['c2c_gpu_bidir_gbs']} GB/s/卡**（单向折算 {peaks['c2c_gpu_unidir_gbs']} GB/s）。")
    md.append(f"- **外部网络与本地存储**：**{arch['cx8_nics_total']} 张 ConnectX-8 ({arch['cx8_rate_gbps']} Gb/s)** 合计 **{arch['cx8_rack_total_tbps']} Tb/s** + **{arch['bf3_dpus_total']} 张 BlueField-3 B3240 (2×{arch['bf3_port_rate_gbps']} Gb/s)**；**{arch['e1s_data_drives_total']} 块 3.84 TB E1.S 数据盘** + **{arch['m2_sys_drives_total']} 块 1.92 TB M.2 系统盘**（PCIe Gen5×4 32 GT/s，单盘链路理论上限 {arch['nvme_pcie_link_ceiling_gbs']} GB/s）。")
    md.append(f"- **供电与散热**：单卡最高 TDP **{peaks['gpu_max_tdp_w']} W**（仅 GPU 合计 **{peaks['rack_gpu_tdp_sum_kw']} kW**，整柜满载典型输入功率 **{peaks['rack_typical_full_load_kw_range'][0]}–{peaks['rack_typical_full_load_kw_range'][1]} kW**），支持 N+N 电源架冗余与冷板直接液冷。")
    md.append("")

    md_text = "\n".join(md) + "\n"
    md_dest = session_dir / f"GB300_NVL72_验收总结报告_{ts_tag}.md"
    md_dest.write_text(md_text, encoding="utf-8")

    # Plain-text version for direct terminal reading (`cat` / `less`)
    txt = []
    txt.append("=" * 88)
    txt.append(f"  NVIDIA GB300 NVL72 {scope}自动总结报告  ({now_str})")
    txt.append("=" * 88)
    txt.append(f"会话目录     : {session_dir}")
    txt.append(f"范围         : {scope}")
    txt.append(f"整柜自动总评     : {overall_status}  (已执行 {len(executed_mods)}/{len(ALL_MODULES)} 模块, 失败/错误 {len(failures)} 项, 偏差高亮 {len(highlights)} 处)")
    txt.append(f"回填验收表格 : {session_dir / xlsx_name}")
    txt.append("-" * 88)
    txt.append("[一、重点关注事项]")
    if overall_status == "PASS" and not (attention_p0 or attention_p1 or attention_p2):
        txt.append("  * 自动检查已通过。人工凭证与未回填项须独立核签。")
    for p_title, items in (("P0 失败/错误/未完成", attention_p0),
                           ("P1 理论值偏差与慢卡预警", attention_p1),
                           ("P2 未执行模块与跳过原因", attention_p2)):
        if items:
            txt.append(f"  >> {p_title} ({len(items)} 项):")
            limit = 25 if items is attention_p1 else len(items)
            for it in items[:limit]:
                txt.append("     - " + it.replace("**", "").replace("`", ""))
            if len(items) > limit:
                txt.append(f"     ... 其余 {len(items) - limit} 项见 Markdown 报告与 Excel 高亮单元格")
    txt.append("-" * 88)
    for key, h, n, expected, ids in gaps:
        txt.append(f"  缺测 {key} {h} {n}/{expected} 编号 {ids if n else '全缺'}")
    txt.append("[二、模块完成情况]")
    for mod in ALL_MODULES:
        t = specs.module_title(mod)
        if mod not in runs_by_mod:
            txt.append(f"  {mod:<16} NOT_RUN    {t}")
        else:
            d = runs_by_mod[mod]
            c = d.get("counts", {})
            txt.append(f"  {mod:<16} {d['status']:<10} PASS={c.get('PASS',0)} FAIL={c.get('FAIL',0)} ERR={c.get('ERROR',0)} INC={c.get('INCOMPLETE',0)} SKIP={c.get('SKIP',0)} | {d.get('_source_dir','')}")
    txt.append("-" * 88)
    txt.append("[三、关键指标 vs GB300 理论峰值对照]")
    for r in comp_rows:
        txt.append(
            f"  [{r['category']}] {r['item']}: 实测={r['measured']} {r['unit']} | "
            f"理论峰值={r['theoretical']} (占峰值 {r['peak_pct']}) | 复核线={r['threshold']} | {r['verdict']}"
        )
    txt.append("=" * 88)

    txt_dest = session_dir / f"GB300_NVL72_验收总结报告_{ts_tag}.txt"
    txt_dest.write_text("\n".join(txt) + "\n", encoding="utf-8")
    return md_dest, txt_dest


def generate_outputs(session_dir):
    # Read each selected archive once and use the same verdicts in all three formats.
    runs = excel_report.collect_session_runs(session_dir)
    xlsx = excel_report.generate_session_excel(session_dir, runs_by_mod=runs)
    md, txt = generate_session_report(session_dir, runs_by_mod=runs)
    return xlsx, md, txt


def main(argv=None):
    parser = argparse.ArgumentParser(description="生成 GB300 NVL72 会话验收总结报告与自动回填 Excel 表")
    parser.add_argument("session_dir", nargs="?", default="",
                        help="测试会话目录（例如 reports/session_20261229_083000；省略时自动取最新会话）")
    args = parser.parse_args(argv)

    if args.session_dir:
        target = Path(args.session_dir).resolve()
    else:
        rep_base = Path(os.environ.get("REPORT_DIR", specs.REPO_ROOT / "reports"))
        sessions = sorted([d for d in rep_base.glob("session_*") if d.is_dir()],
                          key=lambda p: p.stat().st_mtime_ns)
        if not sessions:
            print("未找到任何测试会话目录", file=sys.stderr)
            return 1
        target = sessions[-1]

    xlsx, md, txt = generate_outputs(target)
    if not md:
        print(f"目录 {target} 中尚无有效测试数据", file=sys.stderr)
        return 1
    if txt and txt.is_file():
        print(txt.read_text(encoding="utf-8"))
    if xlsx:
        print(f"已生成并高亮验收记录表: {xlsx}")
    print(f"已生成 Markdown 总结报告: {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
