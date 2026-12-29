"""Conservative, offline scoring of evidence produced by GB300 acceptance runs."""
import csv
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter

GPUS = set(range(4))
LINKS = {(i, j) for i in GPUS for j in range(18)}
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def nvswitch_health(text):
    """Score NVOS `nv show system health` output conservatively."""
    if not text.strip():
        return "INCOMPLETE", "NVSwitch 健康输出为空"
    bad = [s.strip() for s in text.splitlines()
           if re.search(r"\b(not[_ ]ok|critical|fault|failed|degraded|unhealthy)\b", s, re.I)]
    if bad:
        return "FAIL", f"交换托盘异常: {bad[0][:160]}"
    if not re.search(r"\b(ok|healthy|normal|operational|good|up)\b", text, re.I):
        return "INCOMPLETE", "未识别交换托盘正常状态"
    return "PASS", "NVSwitch 系统健康检查正常"


def ib_counters_delta(before, after, expected=None, *, links_only=False):
    """Compare pre/post InfiniBand/RoCE port counters (rate, link_downed, fec_err)."""
    def parse(text):
        ports = {}
        for line in text.splitlines():
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 5:
                continue
            port_id = parts[0]
            kv = {}
            for item in parts[1:]:
                if "=" in item:
                    k, v = item.split("=", 1)
                    kv[k.strip()] = v.strip()
            rate_m = re.search(r"([\d.]+)", kv.get("rate", ""))
            down = int(kv["link_downed"]) if kv.get("link_downed", "").isdigit() else None
            fec = int(kv["fec_err"]) if kv.get("fec_err", "").isdigit() else None
            ports[port_id] = {
                "rate_gbps": float(rate_m[1]) if rate_m else None,
                "state": kv.get("state", ""),
                "link_downed": down,
                "fec_err": fec,
            }
        return ports
    pre_p, post_p = parse(before), parse(after)
    if not pre_p or not post_p:
        return ("SKIP", "无 InfiniBand/RoCE sysfs 端口计数"), []
    metrics = []
    issues, missing = [], []
    for pid in sorted(set(expected) if expected else pre_p.keys() | post_p.keys()):
        if pid not in pre_p or pid not in post_p:
            missing.append(pid)
            continue
        old, cur = pre_p[pid], post_p[pid]
        result = {"port": pid, "rate_gbps": cur["rate_gbps"], "state": cur["state"]}
        for sample in (old, cur):
            if sample["rate_gbps"] is None or not sample["state"]:
                missing.append(pid)
            elif (not re.search(r"\bACTIVE\b", sample["state"], re.I)
                  or (expected and sample["rate_gbps"] != expected[pid])):
                issues.append(f"{pid} {sample['state']} {sample['rate_gbps']}Gb/s")
        if links_only:
            continue
        for key in ("link_downed", "fec_err"):
            a, b = old[key], cur[key]
            if a is None or b is None or b < a:
                missing.append(f"{pid}/{key}")
            else:
                result[key + "_delta"] = b - a
                if b > a:
                    issues.append(f"{pid}/{key}+{b-a}")
        metrics.append(result)
    if issues:
        return ("FAIL", "链路异常 " + ", ".join(issues)), metrics
    if missing:
        return ("INCOMPLETE", "端口/计数器缺失或回退 " + ", ".join(missing)), metrics
    if links_only:
        return ("PASS", f"{len(expected or pre_p)} 端口状态与协商速率正常"), metrics
    return ("PASS", f"{len(metrics)} 端口无掉链增量"), metrics


def bandwidth_matrix_summary(text, name, size):
    """Return aggregate directed-pair counts and mean/min/P5 bandwidth for Sheet 01."""
    matrices, err = _parse_bandwidth_matrices(text, [name], size)
    if err or not matrices:
        return None
    matrix = matrices[name]
    total_pairs = size * (size - 1) if "device_to_device" in name else size
    valid = []
    failed = 0
    if "device_to_device" in name:
        for i, row in enumerate(matrix):
            for j, v in enumerate(row):
                if i == j:
                    continue
                try:
                    valid.append(number(v, positive=True))
                except (ValueError, TypeError):
                    failed += 1
    else:
        for row in matrix:
            for v in row:
                if v == "N/A":
                    continue
                try:
                    valid.append(number(v, positive=True))
                except (ValueError, TypeError):
                    failed += 1
    if not valid:
        return {"valid_pairs": 0, "failed_pairs": total_pairs, "mean_gbs": 0.0, "min_gbs": 0.0, "p5_gbs": 0.0}
    return {
        "valid_pairs": len(valid),
        "failed_pairs": max(failed, total_pairs - len(valid)),
        "mean_gbs": round(statistics.mean(valid), 2),
        "min_gbs": round(min(valid), 2),
        "p5_gbs": round(percentile(valid, 5), 2),
    }


def strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text)


def hpc_output(text):
    """Keep real errors, excluding the known CUDA context teardown message."""
    return "\n".join(line for line in strip_ansi(text).splitlines()
                     if not re.search(r"UCX\s+ERROR\s+cuDevicePrimaryCtxGetState\b.*"
                                      r"failed: unrecognized error code 4\b", line))


def parse_ib_lat(text):
    """Parse perftest ib_read_lat 8-byte latency row (t_avg and 99% percentile in usec)."""
    rows = [s.split() for s in text.splitlines() if re.match(r"^\s*8\s+\d+\s+", s)]
    if len(rows) != 1 or len(rows[0]) not in (8, 9) or rows[0][1] != "2000":
        raise ValueError("未取得唯一的 ib_read_lat 8B × 2000 延迟结果")
    if "t_avg[" in text and "t_avg[usec]" not in text:
        raise ValueError("ib_read_lat 延迟单位不是微秒")
    _, _, minimum, maximum, typical, avg, stdev, p99, *_ = rows[0]
    return {
        "min_us": number(minimum, True),
        "max_us": number(maximum, True),
        "typical_us": number(typical, True),
        "avg_us": number(avg, True),
        "stdev_us": number(stdev),
        "p99_us": number(p99, True),
    }


def network_gbps(text, rail, default_size):
    if rail["kind"] == "tcp":
        doc = json.loads(text)
        if doc.get("error"):
            raise ValueError(f"iperf3 {doc['error']}")
        return number(doc["end"]["sum_received"]["bits_per_second"], True) / 1e9
    size = str(rail.get("msg_size", default_size))
    if "BW average[" in text and "BW average[Gb/sec]" not in text:
        raise ValueError("ib_write_bw 带宽单位不是 Gb/s")
    rows = [row for row in map(str.split, text.splitlines()) if row and row[0] == size]
    if len(rows) != 1 or len(rows[0]) < 5 or int(rows[0][1]) <= 0:
        raise ValueError(f"未取得唯一的 {size} 字节 RDMA 带宽结果")
    return number(rows[0][3], True)


def number(value, positive=False):
    val = float(value)
    if not math.isfinite(val) or (positive and val <= 0):
        raise ValueError(f"无效测量值 {value}")
    return val


def worst(statuses):
    values = set(statuses)
    for status in ("ERROR", "FAIL", "INCOMPLETE", "SKIP", "PASS"):
        if status in values:
            return status
    return "INCOMPLETE"


def evaluate(fn, data):
    try:
        return fn(data)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, ET.ParseError,
            StopIteration, ZeroDivisionError) as exc:
        return "INCOMPLETE", f"证据缺失或格式不识别 {exc}"


def collected(text):
    return ("PASS", "已采集") if text.strip() else ("INCOMPLETE", "输出为空")


def verdict(ok, info):
    return ("PASS" if ok else "FAIL", info)


def threshold(value, minimum, unit):
    value = number(value, positive=True)
    return verdict(minimum is None or value >= minimum,
                   f"{value:.3f} {unit}" + (f" 下限 {minimum}" if minimum else "（仅记录）"))


def percentile(values, pct):
    if not values:
        raise ValueError("空序列无法计算分位数")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def inventory(text, gpus_per_tray=4, min_mem_mib=260000, name_regex=r"\bG?B300\b", min_driver=580):
    expected = set(range(gpus_per_tray))
    rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
    if len(rows) != gpus_per_tray or {int(r[0]) for r in rows} != expected:
        return "INCOMPLETE", f"发现 {len(rows)}/{gpus_per_tray} 卡或编号异常"
    if len({r[1] for r in rows}) != gpus_per_tray or any(not r[1].startswith("GPU-") for r in rows):
        return "INCOMPLETE", "GPU UUID 缺失或重复"
    versions = {r[4] for r in rows}
    ok = all(re.search(name_regex, r[2], re.I) and number(r[3]) >= min_mem_mib
             and int(r[4].split(".")[0]) >= min_driver for r in rows)
    return verdict(ok and len(versions) == 1,
                   f"{gpus_per_tray} GPU，{rows[0][2]}，显存 {rows[0][3]} MiB，驱动 {sorted(versions)}")


def idle(text):
    return verdict(not text.strip(), "计算进程占用或无法确认空闲" if text.strip() else "无计算进程")


def diag_status(row):
    state = str(row.get("status", "")).strip().lower()
    if state in ("pass", "passed") and not row.get("warnings"):
        return "PASS"
    return {"fail": "FAIL", "failed": "FAIL", "error": "ERROR",
            "skip": "SKIP", "skipped": "SKIP", "not run": "SKIP"}.get(state, "INCOMPLETE")


def dcgm_root(doc):
    # mndiag uses "DCGM Diagnostic" as a string label, diag may use an object.
    for key in ("DCGM Diagnostic", "DCGM GPU Diagnostic"):
        if isinstance(doc.get(key), dict):
            return doc[key]
    return doc


def dcgm_gpu(row):
    return row.get("entity_group_id") == 1 or str(row.get("entity_group", "")).lower() == "gpu"


def dcgm(text, test, hosts=None, gpus_per_tray=4):
    expected_gpus = set(range(gpus_per_tray))
    doc = json.loads(text)
    root = dcgm_root(doc)
    if doc.get("runtime_error") or root.get("runtime_error"):
        return "ERROR", str(doc.get("runtime_error") or root.get("runtime_error"))
    if doc.get("global_errors") or root.get("global_errors"):
        return "FAIL", str(doc.get("global_errors") or root.get("global_errors"))[:400]
    tests = [t for cat in root["test_categories"] for t in cat["tests"]]
    if not tests:
        return "INCOMPLETE", "缺少诊断结果"
    issues = []
    names = set()
    for t in tests:
        name = str(t["name"]).lower().replace(" ", "_")
        names.add(name)
        for row in [t.get("test_summary", t), *t.get("results", []),
                    *([t] if "test_summary" in t and "status" in t else [])]:
            code = diag_status(row)
            if code == "PASS":
                continue
            issues.append((code, f"{name} host={row.get('host_id','-')} "
                           f"gpu={row.get('entity_id','-')} {row.get('status','')} {row.get('warnings','')}"))
    if issues:
        return worst(i[0] for i in issues), " | ".join(i[1] for i in issues)[:750]

    if hosts:
        nodes = root.get("hosts") or doc["hosts"]
        meta = root.get("metadata") or doc["metadata"]
        ids = {node["host_id"] for node in nodes}
        if (meta["num_hosts"] != len(hosts) or len(ids) != len(hosts)
                or len(nodes) != len(hosts) or {n["hostname"] for n in nodes} != set(hosts)):
            return "INCOMPLETE", "mndiag 主机列表与本次清单不一致"
        if any(sorted(int(e["entity_id"]) for e in n["entities"] if dcgm_gpu(e)) != sorted(expected_gpus) for n in nodes):
            return "INCOMPLETE", "mndiag 每托盘 GPU 清单不完整"
        if names != {test}:
            return "INCOMPLETE", f"非预期插件 {names}"
        for t in tests:
            actual = [(r["host_id"], int(r["entity_id"])) for r in t.get("results", []) if dcgm_gpu(r)]
            if (len(actual) != len(ids) * gpus_per_tray
                    or set(actual) != {(i, g) for i in ids for g in expected_gpus}):
                return "INCOMPLETE", (f"{test} 逐卡结果缺失或重复，"
                                      f"唯一项 {len(set(actual))}/{len(ids)*gpus_per_tray}")
        return "PASS", f"{test} 已核对 {len(ids)} 托盘 {len(ids)*gpus_per_tray} 卡"
    required = {"1": {"software"},
                "4": {"software", "memory", "pcie", "diagnostic", "memory_bandwidth", "targeted_stress",
                      "targeted_power", "memtest", "pulse_test", "nvbandwidth"}}.get(test, {test})
    if required - names:
        return "INCOMPLETE", f"缺少插件 {sorted(required - names)}"
    entities = {int(e["entity_id"])
                for group in (root.get("entity_groups") or doc.get("entity_groups", []))
                if dcgm_gpu(group) for e in group["entities"]}
    for t in tests:
        results = sorted(int(r["entity_id"]) for r in t.get("results", []) if dcgm_gpu(r))
        if t["name"].lower() == "software" and not results:
            results = sorted(entities)
        if results != sorted(expected_gpus):
            return "INCOMPLETE", f"{t['name']} 逐卡结果缺失或重复 {results}"
    return "PASS", f"{gpus_per_tray} 卡 {', '.join(sorted(names))}"


def _int_or_none(value):
    if value is None:
        return None
    text = value.strip()
    if not text or text.upper() == "N/A":
        return None
    return int(text)


def _sum_ecc_section(card, section):
    """Parse both R580+ Blackwell split ECC tags and legacy <uncorrectable><total>."""
    legacy = _int_or_none(card.findtext(f"ecc_errors/{section}/uncorrectable/total"))
    if legacy is not None:
        return legacy
    parts = [
        _int_or_none(card.findtext(f"ecc_errors/{section}/sram_uncorrectable_parity")),
        _int_or_none(card.findtext(f"ecc_errors/{section}/sram_uncorrectable_secded")),
        _int_or_none(card.findtext(f"ecc_errors/{section}/dram_uncorrectable")),
    ]
    valid = [p for p in parts if p is not None]
    return sum(valid) if valid else None


def gpu_xml_metrics(text):
    cards = ET.fromstring(text).findall("./gpu")
    rows = []
    for idx, card in enumerate(cards):
        fb_state = card.findtext("gpu_fabric/state") or card.findtext("fabric/state")
        fb_status = card.findtext("gpu_fabric/status") or card.findtext("fabric/status")
        fb_health = card.findtext("fabric/health/summary") or card.findtext("gpu_fabric/health/summary")
        cluster_uuid = card.findtext("fabric/clusterUuid") or card.findtext("gpu_fabric/clusterUuid")
        vol_ue = _sum_ecc_section(card, "volatile")
        agg_ue = _sum_ecc_section(card, "aggregate")
        remap_fail = (card.findtext("remapped_rows/remapped_row_failure")
                      or card.findtext("remapped_rows/remapping_failure"))
        remap_pend = (card.findtext("remapped_rows/remapped_row_pending")
                      or card.findtext("remapped_rows/remapping_pending"))
        remap_unc = _int_or_none(card.findtext("remapped_rows/remapped_row_unc"))
        unrep = card.findtext("ecc_errors/unrepairable_memory")
        ch_pend = card.findtext("ecc_errors/channel_repair_pending")
        tpc_pend = card.findtext("ecc_errors/tpc_repair_pending")
        rows.append({
            "index": idx,
            "id": card.get("id") or str(idx),
            "uuid": (card.findtext("uuid") or "").strip(),
            "fabric_state": fb_state,
            "fabric_status": fb_status,
            "fabric_health": fb_health,
            "cluster_uuid": cluster_uuid,
            "clique_id": card.findtext("fabric/cliqueId") or card.findtext("gpu_fabric/cliqueId"),
            "vol_ue": vol_ue,
            "agg_ue": agg_ue,
            "remap_failure": remap_fail,
            "remap_pending": remap_pend,
            "remap_unc": remap_unc,
            "unrepairable_memory": unrep,
            "channel_repair_pending": ch_pend,
            "tpc_repair_pending": tpc_pend,
        })
    return rows


def gpu_xml(text, fabric=False, gpus_per_tray=4, prev_text=None):
    rows = gpu_xml_metrics(text)
    if len(rows) != gpus_per_tray:
        return "INCOMPLETE", f"XML 只有 {len(rows)}/{gpus_per_tray} 卡"
    prev_rows = gpu_xml_metrics(prev_text) if prev_text is not None else None
    if prev_rows is not None:
        # nvidia-smi may enumerate the same physical GPUs in a different order.
        before = {r["uuid"]: r for r in prev_rows}
        if (len(prev_rows) != gpus_per_tray or len(before) != gpus_per_tray
                or "" in before or set(before) != {r["uuid"] for r in rows}):
            return "INCOMPLETE", "前后 XML 的 GPU UUID 缺失、重复或不匹配"
        prev_rows = [before[r["uuid"]] for r in rows]
    bad = []
    agg_ue_max = 0
    for idx, row in enumerate(rows):
        if fabric:
            if row["fabric_state"] is None or row["fabric_status"] is None:
                return "INCOMPLETE", "没有 Fabric 状态"
            health_ok = row["fabric_health"] in (None, "", "N/A", "Healthy")
            ok = (row["fabric_state"] == "Completed"
                  and row["fabric_status"] == "Success" and health_ok)
        else:
            if row["remap_failure"] not in ("Yes", "No") or row["vol_ue"] is None:
                return "INCOMPLETE", "缺少 ECC 或行重映射状态"
            ok = (row["vol_ue"] == 0
                  and row["remap_failure"] == "No"
                  and row["remap_pending"] in (None, "No", "N/A")
                  and row["unrepairable_memory"] in (None, "No", "N/A")
                  and row["channel_repair_pending"] in (None, "No", "N/A")
                  and row["tpc_repair_pending"] in (None, "No", "N/A"))
            if row["agg_ue"] is not None:
                agg_ue_max = max(agg_ue_max, row["agg_ue"])
            if prev_rows:
                for field in ("agg_ue", "remap_unc"):
                    old, new = prev_rows[idx][field], row[field]
                    if old is not None:
                        if new is None or new < old:
                            return "INCOMPLETE", f"{row['uuid']} {field} 缺失或回退"
                        if new > old:
                            ok = False
        if not ok:
            bad.append(row["id"])
    if bad:
        return "FAIL", f"异常 GPU {bad}"
    if fabric:
        return "PASS", f"{gpus_per_tray} 卡 Fabric 就绪"
    return "PASS", f"{gpus_per_tray} 卡 ECC/行重映射正常（历史聚合 UE 最大 {agg_ue_max}）"


def _dmesg_delta(before, after, pattern, label):
    if not before.strip() or not after.strip():
        return "INCOMPLETE", "内核日志不完整"
    def events(text):
        return Counter(s for s in text.splitlines() if re.search(pattern, s, re.I))
    new = list((events(after) - events(before)).elements())
    if new:
        return "FAIL", f"新增 {label} {len(new)} 条 {new[0][:170]}"
    if before.splitlines()[-1] not in after.splitlines():
        return "INCOMPLETE", f"内核日志已滚动，无法排除遗漏 {label}"
    return "PASS", f"无新增 {label}"


def xid(before, after):
    return _dmesg_delta(before, after, r"NVRM:\s*Xid", "Xid")


def pcie_aer(before, after):
    return _dmesg_delta(
        before, after,
        r"(?:PCIe Bus Error:.*severity=Uncorrected|AER:.*(?:Uncorrected|Fatal))",
        "严重 PCIe AER")


def ras_errors(before, after):
    return _dmesg_delta(
        before, after,
        r"Hardware Error|EDAC.*(?:\bUE\b|uncorrect|error)|Out of memory|\bmce:\s*\[Hardware Error\]",
        "内核硬件/内存错误")


def imex(text, hosts):
    # The connectivity legend lists failure states even on a healthy domain.
    domains = re.findall(r"(?im)^\s*Domain State\s*:\s*(\S+)", text)
    if not domains:
        return "INCOMPLETE", "缺少 IMEX 域状态"
    if any(state.upper() != "UP" for state in domains):
        return "FAIL", f"IMEX 域状态异常 {domains}"
    nodes = [s for s in text.splitlines() if re.match(r"^\s*Node\s+#\d+\b", s, re.I)]
    for host in hosts:
        pattern = r"(?<![\w.-])" + re.escape(host) + r"(?![\w.-])"
        rows = [line for line in nodes if re.search(pattern, line, re.I)]
        if len(rows) != 1:
            return "INCOMPLETE", f"IMEX {host} 节点记录缺失或重复"
        if not re.search(r"-\s*\*?READY\*?(?:\s|$)", rows[0], re.I):
            return "FAIL", f"IMEX 节点未就绪 {rows[0].strip()}"
    return "PASS", f"{len(hosts)} READY"


def link_lines(text):
    gpu = link = None
    for line in text.splitlines():
        match = re.match(r"\s*GPU\s+(\d+)\b", line, re.I)
        if match:
            gpu, link = int(match[1]), None
        match = re.match(r"\s*Link\s+(\d+)\s*:\s*(.*)", line, re.I)
        if match:
            link, line = int(match[1]), match[2]
        if link is not None and gpu is not None:
            yield (gpu, link), line.strip()


def links(text, gpus_per_tray=4, links_per_gpu=18):
    expected = {(i, j) for i in range(gpus_per_tray) for j in range(links_per_gpu)}
    seen = set()
    for pair, line in link_lines(text):
        if not line:
            continue
        if re.search("inactive|disabled|down|sleep", line, re.I):
            return "FAIL", f"链路异常 {pair} {line}"
        rate = re.search(r"([\d.]+)\s*GB/s", line, re.I)
        if rate:
            if number(rate[1]) < 49.9:
                return "FAIL", f"链路降速 {pair} {line}"
            seen.add(pair)
    if seen != expected:
        return "INCOMPLETE", f"识别 {len(seen)}/{len(expected)} 链路"
    return "PASS", f"{len(expected)} 条链路正常"


def counters(before, after, gpus_per_tray=4, links_per_gpu=18):
    expected_links = {(i, j) for i in range(gpus_per_tray) for j in range(links_per_gpu)}
    fields = {"effective errors", "effective ber", "symbol ber", "link integrity errors",
              "link recovery failed", "rx errors", "tx discards"}
    extra_err_fields = {"malformed packet errors", "buffer overrun errors",
                        "rx remote errors", "rx general errors", "total link recovery"}
    def parse(text):
        vals = {}
        extra = {}
        for pair, line in link_lines(text):
            key, _, value = line.lower().rpartition(":")
            key = " ".join(key.split()).removeprefix("local ").removesuffix(" events")
            if key in fields and re.fullmatch(NUM, value.strip()):
                val = number(value) if key.endswith("ber") else int(value)
                if val >= 0:
                    vals[pair, key] = val
            elif key in extra_err_fields and re.fullmatch(r"\d+", value.strip()):
                extra[pair, key] = int(value)
        return vals, extra
    first, first_ex = parse(before)
    last, last_ex = parse(after)
    inc = [k for k in first.keys() & last.keys() if not k[1].endswith("ber") and last[k] > first[k]]
    inc += [k for k in first_ex.keys() & last_ex.keys() if last_ex[k] > first_ex[k]]
    if inc:
        return "FAIL", f"误码或恢复失败计数增长 {inc[:6]}"
    total_expected = len(expected_links) * len(fields)
    if set(first) != {(pair, key) for pair in expected_links for key in fields} or set(first) != set(last):
        return "INCOMPLETE", (f"NVLink 5 字段缺失或不支持，测前/后 {len(first)}/{len(last)}，"
                              f"各需 {total_expected}")
    if any(last[k] < v for k, v in first.items() if not k[1].endswith("ber")):
        return "INCOMPLETE", "计数器回退"
    return "PASS", "误码计数无增量，测后 " + "，".join(
        f"{key} 最大 {max(last[p, key] for p in expected_links):g}"
        for key in ("effective ber", "symbol ber"))


def nccl_table(text):
    """Extract standard nccl-tests rows: size, oop_time_us, oop_busbw, ip_time_us, ip_busbw, wrong."""
    rows = []
    for line in strip_ansi(text).splitlines():
        if re.match(r"^\s*\d+\s+\d+\s+\w+", line):
            parts = line.split()
            if len(parts) != 13:
                raise ValueError("NCCL 双组结果列数异常")
            rows.append({
                "size_bytes": int(parts[0]),
                "oop_time_us": number(parts[5]),
                "oop_algbw": number(parts[6]),
                "oop_busbw": number(parts[7]),
                "oop_wrong": None if parts[8] == "N/A" else int(parts[8]),
                "ip_time_us": number(parts[9]),
                "ip_algbw": number(parts[10]),
                "ip_busbw": number(parts[11]),
                "ip_wrong": None if parts[12] == "N/A" else int(parts[12]),
            })
    return rows


def nccl(text, ranks, max_bytes=16 * 2**30, op=None, min_bytes=8):
    cleaned = hpc_output(text)
    if op:
        programs = re.findall(r"(?im)^[ \t]*#\s*Collective test (?:starting|concluded):\s*(\S+)", cleaned)
        # HPC-Benchmarks uses e.g. all_reduce_perf_mpi, standalone uses all_reduce_perf.
        normalized = {re.sub(r"_perf(?:_mpi)?$", "", name.rsplit("/", 1)[-1].lower()).replace("_", "")
                      for name in programs}
        op = op.lower().replace("_", "")
        if normalized != {op}:
            return "INCOMPLETE", f"NCCL 操作不符 {programs}，预期 {op}"
    if re.search(r"#wrong\s*=\s*[1-9]|out of bounds values\s*:\s*[1-9]|"
                 r"NCCL\s+(?:WARN|ERROR)\b|UCX\s+ERROR|\bFAILED\b", cleaned, re.I):
        return "FAIL", "出现校验错误或 NCCL 报错"
    if re.search(r"\bvalidation:\s*0\b", cleaned, re.I):
        return "INCOMPLETE", "NCCL 未启用数值校验"
    try:
        rows = nccl_table(cleaned)
    except ValueError as exc:
        return "INCOMPLETE", f"NCCL 表格异常 {exc}"
    if not rows or len(re.findall(r"#wrong.*#wrong", cleaned)) != 1:
        return "INCOMPLETE", "缺少标准 nccl-tests 双组结果"
    align = ranks * 16 if op in (None, "allgather", "reducescatter", "alltoall") else 1
    sizes, bw = set(), []
    key_bw = {}
    for row in rows:
        # alltoall prints N/A for in-place #wrong; out-of-place #wrong must always be 0.
        size = row["size_bytes"]
        if any(row[k] not in (0, None) for k in ("oop_wrong", "ip_wrong")):
            return "FAIL", f"{size} 字节 #wrong 非零"
        if row["oop_wrong"] is None or (row["ip_wrong"] is None and op not in (None, "alltoall")):
            return "INCOMPLETE", f"{size} 字节缺少校验"
        sizes.add(size)
        oop, ip = row["oop_busbw"], row["ip_busbw"]
        if size >= 511 * 2**20:
            if min(oop, ip) <= 0:
                return "INCOMPLETE", f"{size} 字节带宽无效"
            bw.extend((oop, ip))
        for label, target in (("1G", 2**30), ("2G", 2**31), ("4G", 2**32),
                              ("8G", 2**33), ("16G", 2**34)):
            if 0 <= target - size < align:
                key_bw[label] = f"oop={oop:.1f}/ip={ip:.1f}"
    # Gather / scatter / alltoall round down to a multiple of nranks * 16 bytes.
    max_exp = int(round(math.log2(max_bytes)))
    expected = [2**n for n in range(3, max_exp + 1)]
    if not all(n in sizes or n - n % align in sizes for n in expected if n >= max(align, min_bytes)):
        return "INCOMPLETE", f"消息长度未覆盖至 {max_bytes // 2**30} GiB"
    summaries = re.findall(r"(?im)^[ \t]*#?[ \t]*out of bounds values\s*:\s*(\S+)", cleaned)
    if summaries != ["0"]:
        return "INCOMPLETE", "校验结尾缺失或重复"
    extra = " ".join(f"{k}:{key_bw[k]}" for k in ("1G", "2G", "4G", "8G", "16G") if k in key_bw)
    stats = f"，≥512 MiB busbw {min(bw):.1f}–{max(bw):.1f} GB/s" if bw else ""
    return "PASS", "#wrong=0" + stats + (f" ({extra})" if extra else "")


def hpl_summary(text):
    """Read the residual verdict and performance from the same HPL-MxP run."""
    text = hpc_output(text)
    if re.search(r"\bFAILED\b|residual.*fail|UCX\s+ERROR|NCCL\s+(?:WARN|ERROR)\b", text, re.I):
        return ("FAIL", "HPL-MxP 残差校验失败或通信报错"), None, None
    residual = re.search(r"(?:residual|Ax\s*-\s*b).*?[:=]\s*(" + NUM + r")[. \t]+PASSED\b", text, re.I)
    if not residual or number(residual[1]) < 0:
        return ("INCOMPLETE", "缺少 HPL-MxP 残差通过记录"), None, None
    pattern = r"GFLOPS\s*=\s*(" + NUM + r"),\s*per GPU\s*=\s*(" + NUM + r")(?=\s|$)"
    mxp = re.findall(r"(?m)^\s*" + pattern, text)
    if len(mxp) != 1:
        return ("INCOMPLETE", "HPL-MxP 性能摘要缺失或重复"), None, None
    lu = re.search(r"(?m)^\s*LU " + pattern, text)
    return None, tuple(number(v, True) for v in mxp[0]), (
        tuple(number(v, True) for v in lu.groups()) if lu else None)


def cutlass(text, kernel, rounds):
    verify, *timed = strip_ansi(text).split("===== ROUND ")
    for part in [verify, *timed]:
        if (re.findall(r"Operation:\s*(\S+)", part) != [kernel] or
                re.findall(r"Status:\s*(\S+)", part) != ["Success"] or
                re.search(r"Disposition:\s*(Failed|Incorrect)", part)):
            raise ValueError("CUTLASS 内核或状态不匹配")
    if (not re.search(r"Disposition:\s*Passed\b", verify) or
            [part.split()[0] for part in timed] != [str(i) for i in range(1, rounds + 1)]):
        raise ValueError("FP4 未通过正确性校验或未完成全部计时轮次")
    rates = []
    for part in timed:
        rate, = re.findall(r"Math:\s*(" + NUM + r")\s*GFLOP/s", part)
        rates.append(number(rate, positive=True)/1000)
    return rates


def _parse_bandwidth_matrices(text, names, size):
    try:
        matrices = {}
        if text.lstrip().startswith("{"):
            doc = json.loads(text)["nvbandwidth"]
            if doc.get("error"):
                return None, ("FAIL", str(doc["error"]))
            cases = [c for c in doc["testcases"] if c["name"] in names]
            for c in cases:
                if c.get("error") or str(c.get("status")).lower() in ("fail", "failed", "error"):
                    return None, ("FAIL", f"NVBandwidth {c['name']} {c.get('error') or c.get('status')}")
            if Counter(c["name"] for c in cases) != Counter(names):
                return None, ("INCOMPLETE", "NVBandwidth 测项缺失或重复")
            for c in cases:
                if c["status"] != "Passed":
                    state = "SKIP" if c["status"] == "Waived" else "INCOMPLETE"
                    return None, (state, f"NVBandwidth {c['name']} {c['status']}")
                matrices[c["name"]] = c["bandwidth_matrix"]
        else:
            # DCGM can save the plain-text output. Never borrow rows from the next test.
            for name in names:
                sections = re.split(r"\bRunning\s+" + re.escape(name) + r"\b", strip_ansi(text))
                if len(sections) != 2:
                    return None, ("INCOMPLETE", f"{name} 文本段缺失或重复")
                section = re.split(r"\bRunning\s+|\bSUM\s+", sections[1], maxsplit=1)[0]
                rows = [s.split() for s in section.splitlines()]
                rows = [r for r in rows if len(r) == size + 1 and r[0].isdigit()]
                if sorted(int(r[0]) for r in rows) != list(range(size)):
                    return None, ("INCOMPLETE", f"{name} 矩阵行缺失或重复")
                matrices[name] = [r[1:] for r in sorted(rows, key=lambda r: int(r[0]))]
        for name, matrix in matrices.items():
            # nvbandwidth appends forward, reverse and total to the same JSON array.
            if "device_to_device_bidirectional" in name and len(matrix) == 3 * size:
                if any(len(row) != size for row in matrix):
                    return None, ("INCOMPLETE", f"{name} 双向矩阵列数错误")
                for i in range(size):
                    for j in range(size):
                        if i == j:
                            continue
                        a, b, total = (number(matrix[i+k*size][j], True) for k in range(3))
                        if not math.isclose(a + b, total, rel_tol=1e-4, abs_tol=0.02):
                            return None, ("INCOMPLETE", f"{name} 双向合计不符 [{i},{j}]")
                matrices[name] = matrix[2*size:]
        return matrices, None
    except (KeyError, ValueError, TypeError) as exc:
        return None, ("INCOMPLETE", f"NVBandwidth 矩阵缺失或无效 {exc}")


def bandwidth_per_gpu(text, name, size):
    """Return per-source-GPU stats (valid_peers, min, p5, mean, max) for Sheet 04 / Sheet 06."""
    matrices, err = _parse_bandwidth_matrices(text, [name], size)
    if err or not matrices:
        return {}
    matrix = matrices[name]
    out = {}
    if "device_to_device" in name:
        if len(matrix) != size or any(len(row) != size for row in matrix):
            return {}
        for i, row in enumerate(matrix):
            vals = [number(v, positive=True) for j, v in enumerate(row) if j != i and v != "N/A"]
            if vals:
                out[i] = {
                    "valid_peers": len(vals),
                    "min": round(min(vals), 2),
                    "p5": round(percentile(vals, 5), 2),
                    "mean": round(statistics.mean(vals), 2),
                    "max": round(max(vals), 2),
                }
    else:
        vals = [number(v, positive=True) for row in matrix for v in row if v != "N/A"]
        if len(vals) != size:
            return {}
        for i, v in enumerate(vals):
            out[i] = {"value": round(v, 2)}
    return out


def bandwidth(text, names, size, minimum=None, median_ratio=None):
    matrices, err = _parse_bandwidth_matrices(text, names, size)
    if err:
        return err
    results = []
    for name in names:
        matrix = matrices[name]
        if "device_to_device" in name:
            if len(matrix) != size or any(len(row) != size for row in matrix):
                return "INCOMPLETE", f"{name} 矩阵尺寸错误"
            values = [number(v, positive=True) for i, row in enumerate(matrix)
                      for j, v in enumerate(row) if i != j]
        else:
            values = [number(v, positive=True) for row in matrix for v in row if v != "N/A"]
            if len(values) != size:
                return "INCOMPLETE", f"{name} 未测齐 {size} 卡"
        avg = statistics.mean(values)
        p5 = percentile(values, 5)
        med = statistics.median(values)
        results.append(f"{name} n={len(values)} min={min(values):.1f} p5={p5:.1f} mean={avg:.1f} GB/s")
        if minimum and "device_to_device" in name and avg <= minimum:
            return "FAIL", f"{results[-1]} 均值须大于 {minimum}"
        if minimum and "device_to_device" not in name and min(values) < minimum:
            return "FAIL", f"{results[-1]} < {minimum}"
        if "device_to_device" in name and median_ratio:
            slow = [(i, j, float(v)) for i, row in enumerate(matrix) for j, v in enumerate(row)
                    if i != j and float(v) < med * median_ratio]
            if slow:
                return "FAIL", f"{name} {len(slow)} 对低于中位数×{median_ratio}，行/列/GB/s {slow[:8]}"
        if median_ratio and min(values) < med * median_ratio:
            return "FAIL", f"{results[-1]} 最低值低于中位数 {med:.1f} 的 {median_ratio*100:.0f}%"
    return "PASS", " | ".join(results)


def _dmon_scan(path, gpus_per_tray=4):
    # Streaming aggregation keeps a 24-hour run bounded in memory.
    expected_gpus = set(range(gpus_per_tray))
    # [samples, max_hbm_c, max_gpu_c, busy_samples, sum_busy_w, sum_busy_mhz, peak_w, throttle_events, first_thr_mask]
    samples = {g: [0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0, 0] for g in expected_gpus}
    gaps = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] != "GPU" or len(parts) < 2 or not parts[1].isdigit():
                continue
            gpu = int(parts[1])
            if gpu not in samples:
                continue
            if len(parts) != 8 or "N/A" in parts:
                gaps += 1
                continue
            hbm, temp, watts, util, clock = map(number, parts[2:7])
            mask = int(parts[7], 16 if parts[7].startswith("0x") else 10)
            row = samples[gpu]
            if mask & 0xE8:
                row[7] += 1
                if not row[8]:
                    row[8] = mask
            row[0] += 1
            row[1] = max(row[1], hbm)
            row[2] = max(row[2], temp)
            if util >= 80:
                row[3] += 1
                row[4] += watts
                row[5] += clock
            row[6] = max(row[6], watts)
    return samples, gaps


def dmon_stats(path, gpus_per_tray=4):
    """Return per-GPU summary telemetry dict from a dcgmi dmon log."""
    samples, gaps = _dmon_scan(path, gpus_per_tray=gpus_per_tray)
    out = {}
    for gpu, (n, hbm, temp, busy, total, clocks, peak, thr, _) in samples.items():
        out[gpu] = {
            "samples": n,
            "busy_samples": busy,
            "power_avg_w": round(total / max(busy, 1), 2),
            "power_peak_w": round(peak, 2),
            "temp_gpu_max_c": round(temp, 1),
            "temp_hbm_max_c": round(hbm, 1),
            "sm_clock_avg_mhz": round(clocks / max(busy, 1), 1),
            "throttle_events": thr,
            "gaps": gaps,
        }
    return out


def dmon(path, seconds, site, power, gpus_per_tray=4):
    samples, gaps = _dmon_scan(path, gpus_per_tray=gpus_per_tray)
    for gpu, row in samples.items():
        if row[7] > 0:
            return "FAIL", f"GPU {gpu} 热降频、硬件降频或功率制动 mask={row[8]:#x}（{row[7]} 次）"
    info = []
    states = []
    for gpu, (n, hbm, temp, busy, total, clocks, peak, _, _) in samples.items():
        mean = total/max(busy, 1)
        info.append(f"GPU{gpu} 样本{n} 高负载{busy} 平均/峰值{mean:.1f}/{peak:.1f}W "
                    f"核心/HBM最高{temp:g}/{hbm:g}℃ SM均值{clocks/max(busy,1):.0f}MHz")
        if n < max(1, seconds*0.95) or busy < max(1, seconds*0.8) or min(hbm, temp, clocks, total) <= 0:
            states.append("INCOMPLETE")
        elif temp > site["sensor_max_c"]["gpu"] or hbm > site["sensor_max_c"]["hbm"]:
            states.append("FAIL")
        elif power and not site["gpu_min_w"] <= mean <= site["gpu_limit_w"]:
            states.append("FAIL")
        else:
            states.append("PASS")
    if gaps > 4:
        states.append("INCOMPLETE")
    return worst(states), " | ".join(info) + f" 无效行{gaps}"
