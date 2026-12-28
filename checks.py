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


def inventory(text):
    rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
    if len(rows) != 4 or {int(r[0]) for r in rows} != GPUS:
        return "INCOMPLETE", f"发现 {len(rows)}/4 卡或编号异常"
    if len({r[1] for r in rows}) != 4 or any(not r[1].startswith("GPU-") for r in rows):
        return "INCOMPLETE", "GPU UUID 缺失或重复"
    versions = {r[4] for r in rows}
    ok = all(re.search(r"\bG?B300\b", r[2], re.I) and number(r[3]) >= 260000
             and int(r[4].split(".")[0]) >= 580 for r in rows)
    return verdict(ok and len(versions) == 1, f"4 GPU，{rows[0][2]}，驱动 {sorted(versions)}")


def idle(text):
    return verdict(not text.strip(), "计算进程占用或无法确认空闲" if text.strip() else "无计算进程")


def dcgm(text, test, hosts=None):
    doc = json.loads(text)
    if doc.get("runtime_error"):
        return "ERROR", str(doc["runtime_error"])
    if doc.get("global_errors"):
        return "FAIL", str(doc["global_errors"])[:400]
    tests = [t for cat in doc["test_categories"] for t in cat["tests"]]
    if not tests:
        return "INCOMPLETE", "缺少诊断结果"
    issues = []
    names = set()
    for t in tests:
        name = str(t["name"]).lower().replace(" ", "_")
        names.add(name)
        for row in [t.get("test_summary", t), *t.get("results", []), *([t] if "status" in t else [])]:
            state = str(row.get("status", "")).strip().lower()
            if state in ("pass", "passed") and not row.get("warnings"):
                continue
            code = {"fail": "FAIL", "failed": "FAIL", "error": "ERROR",
                    "skip": "SKIP", "skipped": "SKIP", "not run": "SKIP"}.get(state, "INCOMPLETE")
            issues.append((code, f"{name} host={row.get('host_id','-')} "
                           f"gpu={row.get('entity_id','-')} {state} {row.get('warnings','')}"))
    if issues:
        return worst(i[0] for i in issues), " | ".join(i[1] for i in issues)[:750]

    def gpu(row):
        return str(row.get("entity_group", "")).lower() == "gpu" or row.get("entity_group_id") == 1

    if hosts:
        nodes = doc["hosts"]
        ids = {node["host_id"] for node in nodes}
        if (doc["metadata"]["num_hosts"] != len(hosts) or len(ids) != len(hosts)
                or len(nodes) != len(hosts) or {n["hostname"] for n in nodes} != set(hosts)):
            return "INCOMPLETE", "mndiag 主机列表与本次清单不一致"
        if any({int(e["entity_id"]) for e in n["entities"] if gpu(e)} != GPUS for n in nodes):
            return "INCOMPLETE", "mndiag 每托盘 GPU 清单不完整"
        if names != {test}:
            return "INCOMPLETE", f"非预期插件 {names}"
        for t in tests:
            actual = [(r["host_id"], int(r["entity_id"])) for r in t.get("results", []) if gpu(r)]
            if len(actual) != len(ids) * 4 or set(actual) != {(i, g) for i in ids for g in GPUS}:
                return "INCOMPLETE", f"{test} 逐卡结果缺失或重复，唯一项 {len(set(actual))}/{len(ids)*4}"
        return "PASS", f"{test} 已核对 {len(ids)} 托盘 {len(ids)*4} 卡"
    required = {"1": {"software"},
                "4": {"memory", "pcie", "diagnostic", "memory_bandwidth", "targeted_stress",
                      "targeted_power", "memtest", "pulse_test", "nvbandwidth"}}.get(test, {test})
    if required - names:
        return "INCOMPLETE", f"缺少插件 {sorted(required - names)}"
    entities = {int(e["entity_id"]) for group in doc.get("entity_groups", []) if gpu(group)
                for e in group["entities"]}
    for t in tests:
        results = {int(r["entity_id"]) for r in t.get("results", []) if gpu(r)}
        if t["name"].lower() == "software":
            results = results or entities
        if results != GPUS:
            return "INCOMPLETE", f"{t['name']} 逐卡覆盖不全 {sorted(results)}"
    return "PASS", f"4 卡 {', '.join(sorted(names))}"


def gpu_xml(text, fabric=False):
    cards = ET.fromstring(text).findall("./gpu")
    if len(cards) != 4:
        return "INCOMPLETE", f"XML 只有 {len(cards)} 卡"
    bad = []
    for card in cards:
        if fabric:
            values = (card.findtext("gpu_fabric/state") or card.findtext("fabric/state"),
                      card.findtext("gpu_fabric/status") or card.findtext("fabric/status"))
            if None in values:
                return "INCOMPLETE", "没有 Fabric 状态"
            ok = values == ("Completed", "Success")
        else:
            unc = card.findtext("ecc_errors/volatile/uncorrectable/total")
            failure = card.findtext("remapped_rows/remapping_failure")
            if failure not in ("Yes", "No"):
                return "INCOMPLETE", "缺少行重映射状态"
            ok = int(unc) == 0 and failure == "No"
        if not ok:
            bad.append(card.get("id"))
    return verdict(not bad, f"异常 GPU {bad}" if bad else ("Fabric 就绪" if fabric else "ECC/行重映射正常"))


def xid(before, after):
    if not before.strip() or not after.strip():
        return "INCOMPLETE", "内核日志不完整"
    def events(text):
        return Counter(s for s in text.splitlines() if re.search(r"NVRM:\s*Xid", s, re.I))
    new = list((events(after) - events(before)).elements())
    if new:
        return "FAIL", f"新增 Xid {len(new)} 条 {new[0][:170]}"
    if before.splitlines()[-1] not in after.splitlines():
        return "INCOMPLETE", "内核日志已滚动，无法排除遗漏 Xid"
    return "PASS", "无新增 Xid"


def imex(text, hosts):
    ready = [s for s in text.splitlines() if re.search(r"\bREADY\b", s, re.I)
             and not re.search(r"\bnot\s+ready\b", s, re.I)]
    known = {h for h in hosts if any(re.search(r"(?<![\w.-])" + re.escape(h) + r"(?![\w.-])", s)
                                      for s in ready)}
    if re.search(r"NOT[_ ]READY|DISCONNECTED|FAILED|DOWN\b", text, re.I):
        return "FAIL", "IMEX 节点未就绪"
    if len(known) != len(hosts):
        return "INCOMPLETE", f"匹配 READY {len(known)}/{len(hosts)}，检查 IMEX 名称、地址及输出格式"
    return "PASS", f"{len(known)} READY"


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


def links(text):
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
    if seen != LINKS:
        return "INCOMPLETE", f"识别 {len(seen)}/72 链路"
    return "PASS", "72 条链路正常"


def counters(before, after):
    fields = {"effective errors", "effective ber", "symbol ber", "link integrity errors",
              "link recovery failed", "rx errors", "tx discards"}
    def parse(text):
        vals = {}
        for pair, line in link_lines(text):
            key, _, value = line.lower().rpartition(":")
            key = " ".join(key.split()).removeprefix("local ").removesuffix(" events")
            if key in fields and re.fullmatch(NUM, value.strip()):
                val = number(value) if key.endswith("ber") else int(value)
                if val >= 0:
                    vals[pair, key] = val
        return vals
    first, last = parse(before), parse(after)
    inc = [k for k in first.keys() & last.keys() if not k[1].endswith("ber") and last[k] > first[k]]
    if inc:
        return "FAIL", f"误码或恢复失败计数增长 {inc[:6]}"
    if set(first) != {(pair, key) for pair in LINKS for key in fields} or set(first) != set(last):
        return "INCOMPLETE", f"NVLink 5 字段缺失或不支持，测前/后 {len(first)}/{len(last)}，各需 {72*len(fields)}"
    if any(last[k] < v for k, v in first.items() if not k[1].endswith("ber")):
        return "INCOMPLETE", "计数器回退"
    return "PASS", "误码计数无增量，测后 " + "，".join(
        f"{key} 最大 {max(last[p, key] for p in LINKS):g}" for key in ("effective ber", "symbol ber"))


def nccl(text, ranks):
    rows = [s.split() for s in text.splitlines() if re.match(r"^\s*\d+\s+\d+\s+\w+", s)]
    if re.search(r"#wrong\s*=\s*[1-9]|out of bounds values\s*:\s*[1-9]|NCCL WARN|FAILED", text, re.I):
        return "FAIL", "出现校验错误或 NCCL 报错"
    if not rows or "#wrong" not in text or any(len(row) != 13 for row in rows):
        return "INCOMPLETE", "缺少标准 nccl-tests 双组结果"
    sizes, bw = set(), []
    for row in rows:
        if any(int(row[i]) != 0 for i in (8, 12)):
            return "FAIL", f"{row[0]} 字节 #wrong 非零"
        size = int(row[0])
        sizes.add(size)
        if size >= 511 * 2**20:
            bw.extend(number(row[i], positive=True) for i in (7, 11))
    # Gather / scatter / alltoall round down to a multiple of nranks * sizeof(float).
    expected = [2**n for n in range(3, 35)]
    if not all(any(0 <= n - s < ranks * 4 for s in sizes) for n in expected if n >= ranks * 4):
        return "INCOMPLETE", "消息长度未覆盖至 16 GiB"
    if not re.search(r"out of bounds values\s*:\s*0\b", text, re.I):
        return "INCOMPLETE", "缺少校验结尾"
    return "PASS", f"#wrong=0，≥512 MiB busbw {min(bw):.1f}–{max(bw):.1f} GB/s"


def cutlass(text):
    rates = []
    for part in text.split("Problem ID:"):
        if re.search(r"Disposition:\s*Passed\b", part):
            rates.extend(number(v, positive=True)/1000 for v in
                         re.findall(r"Math:\s*(" + NUM + r")\s*GFLOP/s", part))
    if not rates:
        raise ValueError("未得到通过正确性校验的 CUTLASS 核函数")
    return max(rates)


def bandwidth(text, names, size, minimum=None):
    try:
        doc = json.loads(text)["nvbandwidth"]
        if doc.get("error"):
            return "FAIL", str(doc["error"])
        cases = doc["testcases"]
        if any(c["status"] != "Passed" for c in cases):
            return "FAIL", "NVBandwidth 未全部通过"
        matrices = {c["name"]: c["bandwidth_matrix"] for c in cases}
    except json.JSONDecodeError:
        matrices = {}
        for name in names:
            section = re.split(r"Running\s+" + re.escape(name) + r"\b", text)[1].split("SUM ")[0]
            rows = [s.split() for s in section.splitlines()]
            by_id = {int(row[0]): row[1:] for row in rows if len(row) == size+1 and row[0].isdigit()}
            matrices[name] = [by_id[i] for i in range(size)]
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
        results.append(f"{name} n={len(values)} min={min(values):.1f} mean={avg:.1f} GB/s")
        if minimum and avg < minimum:
            return "FAIL", f"{results[-1]} < {minimum}"
    return "PASS", " | ".join(results)


def dmon(path, seconds, site, power):
    # Streaming aggregation keeps a 24-hour run bounded in memory.
    samples = {g: [0, 0, 0, 0, 0, 0, 0] for g in GPUS}
    gaps = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] != "GPU" or len(parts) < 2 or not parts[1].isdigit():
                continue
            gpu = int(parts[1])
            if len(parts) != 8 or "N/A" in parts:
                gaps += 1
                continue
            hbm, temp, watts, util, clock = map(number, parts[2:7])
            mask = int(parts[7], 16 if parts[7].startswith("0x") else 10)
            if mask & 0xE8:
                return "FAIL", f"GPU {gpu} 热降频、硬件降频或功率制动 mask={mask:#x}"
            row = samples[gpu]
            row[0] += 1
            row[1] = max(row[1], hbm)
            row[2] = max(row[2], temp)
            if util >= 80:
                row[3] += 1
                row[4] += watts
                row[5] += clock
            row[6] = max(row[6], watts)
    info = []
    states = []
    for gpu, (n, hbm, temp, busy, total, clocks, peak) in samples.items():
        mean = total/max(busy, 1)
        info.append(f"GPU{gpu} 样本{n} 高负载{busy} 平均/峰值{mean:.1f}/{peak:.1f}W "
                    f"核心/HBM最高{temp:g}/{hbm:g}℃ SM均值{clocks/max(busy,1):.0f}MHz")
        if n < max(1, seconds*0.95) or busy < max(1, seconds*0.8) or min(hbm, temp, clocks, total) <= 0:
            states.append("INCOMPLETE")
        elif power and not site["gpu_min_w"] <= mean <= site["gpu_limit_w"]:
            states.append("FAIL")
        else:
            states.append("PASS")
    if gaps > 4:
        states.append("INCOMPLETE")
    return worst(states), " | ".join(info) + f" 无效行{gaps}"
