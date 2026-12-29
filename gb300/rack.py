"""Evidence from GB300 firmware, Linux topology and site management APIs."""
import json
import re
import uuid

from gb300 import checks as ck

HEAD = "mut_headnode"
MANUAL_KEYS = ("backplane", "cold_plates", "manifold", "boards", "fru", "redundancy",
               "leak_selftest", "oob_failover", "console")


def domain(rows, expected):
    if len(rows) != expected:
        return "INCOMPLETE", f"Fabric 记录 {len(rows)}/{expected}"
    domains = set()
    for row in rows:
        cluster = row.get("cluster_uuid")
        clique = str(row.get("clique_id", "")).strip()
        try:
            uid = uuid.UUID(str(cluster))
        except ValueError:
            return "INCOMPLETE", "ClusterUUID 缺失或格式错误"
        if not uid.int:
            return "FAIL", "ClusterUUID 全零"
        if not clique.isdecimal() or int(clique) >= 65535:
            return "INCOMPLETE", "Clique ID 缺失或无效"
        if (row.get("fabric_state"), row.get("fabric_status")) != ("Completed", "Success"):
            return "FAIL", "Fabric 注册异常"
        domains.add((str(uid), int(clique)))
    return ck.verdict(len(domains) == 1, f"{len(rows)} GPU，ClusterUUID/Clique {sorted(domains)}")


def validate_devices(doc, hosts, site):
    """Adapter returns normalized measurements, never totals inferred from a SKU."""
    if not site["rack_id"] or doc["rack_id"] != site["rack_id"]:
        raise ValueError("缺少或不匹配 rack_id")
    fw = site["firmware"]
    serials, asics = set(), set()
    counts = {}
    for role, count, health in (
        ("nvlink", 9, ("health", "ports", "fans", "services")),
        ("oob", 2, ("health", "uplink", "ports", "management", "redundancy", "alarms")),
        ("bf3", 18, ("health", "management", "ports")),
        ("psu", len(site["power_modules"]), ("health", "input", "sharing")),
    ):
        devices = doc[role]
        if not count or not isinstance(devices, list) or len(devices) != count:
            raise ValueError(f"{role} 设备数量或配置缺失，应为 {count}")
        if role == "bf3" and {d["host"] for d in devices} != set(hosts):
            raise ValueError("DPU 与托盘不能一一对应")
        if role == "psu" and {d["serial"] for d in devices} != set(site["power_modules"]):
            raise ValueError("整流模块序列号与配置不符")
        for dev in devices:
            sn = dev["serial"]
            if not isinstance(sn, str) or not sn.strip() or sn in serials or not dev["model"]:
                raise ValueError(f"{role} 序列号重复或资产信息不全")
            serials.add(sn)
            if not fw.get(role) or dev["firmware"] != fw[role]:
                raise ValueError(f"{role} {sn} 固件与批准基线不符")
            for field in health:
                if dev[field] != "OK":
                    raise ValueError(f"{role} {sn} {field}={dev[field]}")
            if role == "bf3" and (dev["mode"] != "DPU" or "B3240" not in dev["model"]
                                  or dev["port_count"] != 2):
                raise ValueError(f"{sn} DPU 模式/端口/型号异常")
            if role == "nvlink":
                if len(dev["asics"]) != 2:
                    raise ValueError(f"{sn} ASIC 数量异常")
                for chip in dev["asics"]:
                    ident = chip["id"]
                    if (not str(ident).strip() or ident is None or (sn, ident) in asics
                            or chip["health"] != "OK" or chip["ports"] != "OK"):
                        raise ValueError(f"{sn} ASIC {ident} 缺失/重复/端口异常")
                    asics.add((sn, ident))
        counts[role] = len(devices)
    if doc["redundancy"] != "N+N" or doc["feeds"] != "OK":
        raise ValueError("双路供电或 N+N 冗余状态异常")
    return counts, len(asics)


def inspect_devices(run):
    from gb300.power import sample
    name = "rack_devices.json"
    path = run.head / name
    try:
        if run.site["rack_probe"]:
            raw = run.cmd(HEAD, name, [run.site["rack_probe"]], limit=180)
            doc = json.loads(raw)
        elif run.site["nmx_url"]:
            doc = sample({"url": run.site["nmx_url"], "fields": {"devices": ""},
                          "use_auth": True}, run.site["ca_file"])["devices"]
            path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            run.add(HEAD, "rack_devices", ("INCOMPLETE", "缺少交换、DPU、供电逐设备实测 JSON"))
            return
        if doc.get("rack_id") == run.site["rack_id"] and run.site["rack_id"]:
            if (doc.get("feeds") not in (None, "OK") or doc.get("redundancy") not in (None, "N+N")
                    or any(psu.get(k) not in (None, "OK") for psu in doc.get("psu", [])
                           for k in ("health", "input", "sharing"))):
                run.trip("power_supply", "供电、冗余或电源模块状态异常，见 rack_devices.json")
                return
        counts, chips = validate_devices(doc, run.hosts, run.site)
        for key, value in (("nvswitch_trays_healthy", counts["nvlink"]), ("nvswitch_asics", chips),
                           ("oob_healthy", counts["oob"]), ("bf3_cards", counts["bf3"]),
                           ("psu_healthy", counts["psu"])):
            run.metric("02_inventory", HEAD, "rack", key, value)
        run.snapshot[run.hosts[0]]["rack_serials"] = sorted(
            (role, d["serial"], d["model"], d.get("host", ""), sorted(str(a["id"]) for a in d.get("asics", [])))
            for role in counts for d in doc[role])
        run.add(HEAD, "rack_devices", ("PASS", f"{counts}, {chips} ASIC"), evidence=name)
    except (TypeError, KeyError, IndexError, AttributeError, OSError, ValueError) as exc:
        run.add(HEAD, "rack_devices", ("FAIL" if isinstance(exc, ValueError) else "INCOMPLETE",
                                       f"管理证据不合格 {exc}"), evidence=name)


def verify_firmware(run, h, cards, bios, nic_rows):
    from gb300.modules import stored
    sw = dict(s.split("=", 1) for s in stored(run, h, "sw_versions.log").splitlines() if "=" in s)
    bmc = re.search(r"(?im)^Firmware Revision\s*:\s*(\S+)", stored(run, h, "bmc_info.log"))
    observed = {"bios": bios, "bmc": bmc[1] if bmc else "", "imex": sw.get("imex_ver"),
                "ofed": sw.get("ofed_ver"), "driver": cards[0][4], "vbios": cards[0][5]}
    fw = run.site["firmware"]
    bad = [k for k, v in observed.items() if not v or v != fw.get(k)]
    if cards[0][4] not in (observed["imex"] or ""):
        bad.append("IMEX/driver")
    devices = {}
    for row in nic_rows:
        name, *fields = row.split(" | ")
        kv = dict(v.split("=", 1) for v in fields if "=" in v)
        devices[name] = [kv.get(k) for k in ("pci", "board", "fw")]
    for rail in run.site["network"]:
        if rail["kind"] == "rdma":
            dev = rail["device"]
            if not fw.get("cx8") or devices.get(dev, [None])[-1] != fw["cx8"]:
                bad.append(dev)
    run.snapshot[h]["nics"] = devices
    run.snapshot[h]["firmware"] = observed
    run.add(h, "firmware", ck.verdict(not bad, f"固件矩阵差异/缺失 {bad}"))


def numa_nodes(text):
    nodes = {}
    for m in re.finditer(r"(?m)^node (\d+) cpus:[ \t]*(.*)$", text):
        cpus = [int(c) for c in m[2].split()]
        size = re.search(rf"(?m)^node {m[1]} size:\s*(\d+)\s+MB", text)
        if cpus and size:
            nodes[int(m[1])] = (cpus, int(size[1]) / 1024)
    return nodes


def gpu_affinity(text):
    """GPU index -> CPU NUMA node from nvidia-smi topo -m, by named row."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\s*GPU(\d+)\s+.*\s+([\d,-]+)\s+(\d+)\s+(?:N/A|\d+)\s*$", line)
        if m:
            out[int(m[1])] = int(m[3])
    return out
