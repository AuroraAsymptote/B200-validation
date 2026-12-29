"""Offline regression tests. Do not contact the rack or start hardware workloads."""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import hashlib
import tempfile
import unittest
import zipfile
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gb300 import acceptance as runner
from gb300 import checks as ck
from gb300 import modules
from gb300 import power
from gb300 import extras
from gb300 import preflight
from gb300 import excel_report
from gb300 import report_gen
from gb300 import specs, rack, disks

HOSTS = [f"192.0.2.{i}" for i in range(1, 19)]


def mn_report(test="mnubergemm"):
    nodes = []
    results = []
    for i, h in enumerate(HOSTS):
        gpu = [dict(entity_group_id=1, entity_group="GPU", entity_id=g) for g in range(4)]
        nodes.append(dict(host_id=i, hostname=h, num_entities=4, entities=gpu,
                          dcgm_version="4.8.0", driver_version="580.1"))
        results.extend(dict(r, host_id=i, status="Pass") for r in gpu)
    suite = dict(name=test, results=results, status="Pass", test_summary={"status": "Pass"})
    return {"DCGM Diagnostic": "DCGM Multi-Node Diagnostic",
            "metadata": {"num_hosts": len(nodes), "num_entities": len(results)}, "hosts": nodes,
            "test_categories": [{"name": "Multi-Node Tests", "tests": [suite]}]}


def matrix(names, n, value):
    table = [["N/A" if i == j else str(value) for j in range(n)] for i in range(n)]
    return json.dumps({"nvbandwidth": {"testcases": [
        dict(status="Passed", name=name, bandwidth_matrix=table) for name in names]}})


CPU_INFO = ("Architecture: aarch64\nSocket(s): 2\nCPU(s): 144\n"
            "Core(s) per socket: 72\nThread(s) per core: 1\n")


def rank_lines(hosts):
    return "".join(f"GB300_RANK {4*i+g} {4*len(hosts)} t{i} {g} GPU-{h}-{g}\n"
                   for i,h in enumerate(hosts) for g in range(4))


def nccl_log():
    return "# size #wrong #wrong\n" + "".join(
        f"{2**i} 1 float sum -1 2.3 3.4 770 0 2.4 3.5 780 0\n" for i in range(3, 35)
    ) + "# Out of bounds values : 0 OK\n"


def nvlink_data():
    fields = ("Rx Errors", "Tx Discards", "Link recovery failed events",
              "Local link integrity Errors", "Effective Errors", "Symbol BER", "Effective BER")
    return "".join(f"GPU {g}: GB300\n" + "".join(f" Link {j}: \n" +
                   "".join(f"  {k}: 0\n" for k in fields) for j in range(18)) for g in range(4))


def links():
    return "".join(f"GPU {g}: GB300\n" + "".join(
        f" Link {j}: 50.000 GB/s\n" for j in range(18)) for g in range(4))


class Checks(unittest.TestCase):
    def test_examples(self):
        base = Path(__file__).resolve().parent.parent / "configs"
        self.assertEqual(len(runner.hosts_from((base/"hosts.txt.example").read_text())),18)
        self.assertEqual(runner.load_site(base/"site.example.json")["burnin_min_seconds"],43200)

    def test_preflight_bundle_and_checks(self):
        self.assertEqual(ck.nvswitch_health("System Health: OK\n")[0], "PASS")
        self.assertEqual(ck.nvswitch_health("Fan1: Critical Fault\n")[0], "FAIL")
        pre_ib = "mlx5_0:1 | rate=800 Gb/sec | state=4: ACTIVE | link_downed=0 | fec_err=10\n"
        post_ib = "mlx5_0:1 | rate=800 Gb/sec | state=4: ACTIVE | link_downed=0 | fec_err=12\n"
        res_ok, rows = ck.ib_counters_delta(pre_ib, post_ib)
        self.assertEqual(res_ok[0], "FAIL")
        self.assertEqual(rows[0]["rate_gbps"], 800.0)
        self.assertEqual(rows[0]["fec_err_delta"], 2)
        post_down = "mlx5_0:1 | rate=800 Gb/sec | state=4: ACTIVE | link_downed=1 | fec_err=12\n"
        self.assertEqual(ck.ib_counters_delta(pre_ib, post_down)[0][0], "FAIL")
        msum = ck.bandwidth_matrix_summary(matrix(["device_to_device_memcpy_write_ce"], 4, 825),
                                           "device_to_device_memcpy_write_ce", 4)
        self.assertEqual(msum["valid_pairs"], 12)
        self.assertEqual(msum["failed_pairs"], 0)
        self.assertEqual(msum["mean_gbs"], 825.0)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "offline_bundle"
            self.assertFalse(preflight.check_bundle(bdir)["exists"])
            (bdir / "debs" / "dcgm").mkdir(parents=True)
            (bdir / "sources").mkdir(parents=True)
            (bdir / "apt_arm64").mkdir(parents=True)
            f1 = bdir / "debs" / "cuda-keyring_1.1-1_all.deb"
            f2 = bdir / "debs" / "dcgm" / "datacenter-gpu-manager-4-multinode-cuda13_4.8.0-2_arm64.deb"
            f3 = bdir / "sources" / "nvbandwidth-v1.0.0.tar.gz"
            f4 = bdir / "sources" / "STREAM-master.tar.gz"
            f5 = bdir / "apt_arm64" / "fio_3.36_arm64.deb"
            for p in (f1, f2, f3, f4, f5):
                p.write_bytes(b"offline-payload")
            digest = hashlib.sha256(b"offline-payload").hexdigest()
            (bdir / "SHA256SUMS").write_text(
                f"{digest}  debs/cuda-keyring_1.1-1_all.deb\n"
                f"{digest}  sources/STREAM-master.tar.gz\n",
                encoding="utf-8",
            )
            rep = preflight.check_bundle(bdir, verify_hash=True)
            self.assertFalse(rep["ready"])
            self.assertFalse(rep["hpc_deliverable_ok"])
            self.assertFalse(rep["sha256_ok"])
            self.assertIn("fio", rep["apt_matched"])
            f4.write_bytes(b"corrupted")
            rep_bad = preflight.check_bundle(bdir, verify_hash=True)
            self.assertFalse(rep_bad["sha256_ok"])
            self.assertFalse(rep_bad["ready"])

        fake_probe = [{
            "reachable": True,
            "cmds": {"nvidia-smi", "nvidia-imex-ctl", "dcgmi", "nvcc", "mpirun", "nvbandwidth",
                     "cutlass_profiler", "stream", "stress-ng", "numactl", "nvme", "fio",
                     "iperf3", "ib_write_bw", "ib_read_lat", "ipmitool", "gcc"},
            "files": {"hpl-mxp.sh", "gemm_tests.sh", "nccl_tests.sh", "nvshmem_device_tests.sh"},
            "MULTINODE_PLUGIN": "1",
            "PYTORCH": "0",
            "services": {},
        }]
        mods = preflight.evaluate_modules(fake_probe, runner.DEFAULTS.copy())
        self.assertTrue(all(v[0] == "BLOCKED" for v in mods.values()))

    def test_fio(self):
        results = []
        for name in ("read","write","randread","randwrite"):
            data = {"iops": 150000, "bw_bytes": 6000000000,
                    "clat_ns": {"mean": 18440, "percentile": {"99.000000": 58000}}}
            results.append({"jobname":name,"error":0,"read":data,"write":data})
        doc = json.dumps({"jobs":results})
        self.assertEqual(extras.fio_result(doc,{})[0],"PASS")
        self.assertEqual(extras.fio_result(doc,{"randread":160000})[0],"FAIL")
        for error, state in [(0, "INCOMPLETE"), (5, "FAIL")]:
            dup = json.dumps({"jobs": [dict(results[0], error=error), *results]})
            self.assertEqual(extras.fio_result(dup, {})[0], state)
        self.assertEqual(extras.fio_result(doc, {}, allow_write=False)[0], "INCOMPLETE")

    def test_hosts(self):
        self.assertEqual(runner.hosts_from("# tray\n\n" + "\r\n".join(HOSTS)), HOSTS)
        for bad in [HOSTS[:-1], HOSTS + ["other"], HOSTS[:-1]+[HOSTS[0]], HOSTS[:-1]+["-p 1"]]:
            with self.assertRaises(ValueError):
                runner.hosts_from("\n".join(bad))

    def test_diagnostic_status_and_coverage(self):
        doc = mn_report()
        def result():
            return ck.dcgm(json.dumps(doc), "mnubergemm", HOSTS)[0]
        self.assertEqual(result(), "PASS")
        for name in ("mnnvbandwidth", "nvloom", "mnubergemm"):
            report = mn_report(name)
            self.assertEqual(ck.dcgm(json.dumps(report), name, HOSTS)[0], "PASS")
            del report["DCGM Diagnostic"]
            self.assertEqual(ck.dcgm(json.dumps(report), name, HOSTS)[0], "PASS")
            wrapped = {"DCGM Diagnostic": report}
            self.assertEqual(ck.dcgm(json.dumps(wrapped), name, HOSTS)[0], "PASS")
        doc["global_errors"] = [{"warning": "MPI failed"}]
        self.assertEqual(result(), "FAIL")
        del doc["global_errors"]
        self.assertEqual(ck.dcgm(json.dumps({"DCGM Diagnostic": "DCGM Multi-Node Diagnostic",
                                            "runtime_error": "timeout"}), "mnubergemm", HOSTS)[0], "ERROR")
        test = doc["test_categories"][0]["tests"][0]
        test["status"] = "Fail"
        self.assertEqual(result(), "FAIL")
        test["status"] = "Pass"
        missing = test["results"].pop()
        self.assertEqual(result(), "INCOMPLETE")
        test["results"].insert(0, missing)
        for status, want in [("Fail","FAIL"), ("Skip","SKIP"), ("Not Run","SKIP"),
                             ("Warn","INCOMPLETE"), ("unrecognized","INCOMPLETE")]:
            test["results"][17]["status"] = status
            self.assertEqual(result(), want)
        test["results"][17] = test["results"][16]
        self.assertEqual(result(), "INCOMPLETE")
        test["test_summary"]["status"] = "Fail"
        self.assertEqual(result(), "FAIL")
        self.assertEqual(ck.evaluate(lambda t: ck.dcgm(t, "1"), "{")[0], "INCOMPLETE")

    def test_single_diag(self):
        doc = {"test_categories": [{"tests": [{"name": "software", "test_summary": {"status": "Pass"},
               "results": [{"entity_group": "GPU", "entity_id": i, "status": "Pass"} for i in range(4)]}]}]}
        self.assertEqual(ck.dcgm(json.dumps(doc), "1")[0], "PASS")
        self.assertEqual(ck.dcgm(json.dumps(doc), "4")[0], "INCOMPLETE")
        doc["test_categories"][0]["tests"][0]["results"].pop()
        self.assertEqual(ck.dcgm(json.dumps(doc), "1")[0], "INCOMPLETE")
        # The single-node diagnostic may use an object wrapper.
        wrapped = {"DCGM Diagnostic": {"test_categories": [{"tests": [
            {"name": "software", "test_summary": {"status": "Pass"},
             "results": [{"entity_group": "GPU", "entity_group_id": 1, "entity_id": i, "status": "Pass"}
                         for i in range(4)]}]}]}}
        self.assertEqual(ck.dcgm(json.dumps(wrapped), "1")[0], "PASS")
        rows = wrapped["DCGM Diagnostic"]["test_categories"][0]["tests"][0]["results"]
        rows.append(rows[0])
        self.assertEqual(ck.dcgm(json.dumps(wrapped), "1")[0], "INCOMPLETE")

    def test_blackwell_xml_aer_ras_and_metrics(self):
        card = (
            "<gpu id='0000:01:00.0'><uuid>GPU-1111</uuid>"
            "<fabric><state>Completed</state><status>Success</status>"
            "<health><summary>Healthy</summary></health></fabric>"
            "<ecc_errors><volatile><sram_uncorrectable_parity>0</sram_uncorrectable_parity>"
            "<sram_uncorrectable_secded>0</sram_uncorrectable_secded>"
            "<dram_uncorrectable>0</dram_uncorrectable></volatile>"
            "<aggregate><sram_uncorrectable_parity>0</sram_uncorrectable_parity>"
            "<sram_uncorrectable_secded>0</sram_uncorrectable_secded>"
            "<dram_uncorrectable>2</dram_uncorrectable></aggregate>"
            "<channel_repair_pending>No</channel_repair_pending>"
            "<tpc_repair_pending>No</tpc_repair_pending>"
            "<unrepairable_memory>No</unrepairable_memory></ecc_errors>"
            "<remapped_rows><remapped_row_unc>0</remapped_row_unc>"
            "<remapped_row_pending>No</remapped_row_pending>"
            "<remapped_row_failure>No</remapped_row_failure></remapped_rows></gpu>"
        )
        cards = [card.replace("GPU-1111", f"GPU-{i}").replace("0000:01:", f"0000:0{i}:")
                 .replace(">2</dram_uncorrectable>", f">{i+2}</dram_uncorrectable>") for i in range(4)]
        xml = "<nvidia_smi_log>" + "".join(cards) + "</nvidia_smi_log>"
        self.assertEqual(ck.gpu_xml(xml, fabric=True)[0], "PASS")
        self.assertEqual(ck.gpu_xml(xml, fabric=False, prev_text=xml)[0], "PASS")
        reordered = "<nvidia_smi_log>" + "".join(reversed(cards)) + "</nvidia_smi_log>"
        self.assertEqual(ck.gpu_xml(reordered, prev_text=xml)[0], "PASS")
        self.assertEqual(ck.gpu_xml(reordered.replace("GPU-1", "GPU-0"), prev_text=xml)[0], "INCOMPLETE")
        self.assertEqual(ck.gpu_xml(reordered.replace(">2</dram_uncorrectable>", ">1</dram_uncorrectable>"),
                                    prev_text=xml)[0], "INCOMPLETE")
        # Aggregate UE growth post-test must fail
        xml_post = xml.replace("<dram_uncorrectable>2</dram_uncorrectable>",
                               "<dram_uncorrectable>3</dram_uncorrectable>", 1)
        self.assertEqual(ck.gpu_xml(xml_post, fabric=False, prev_text=xml)[0], "FAIL")
        # Remapping pending must fail
        xml_pend = xml.replace("<remapped_row_pending>No</remapped_row_pending>",
                               "<remapped_row_pending>Yes</remapped_row_pending>", 1)
        self.assertEqual(ck.gpu_xml(xml_pend, fabric=False)[0], "FAIL")
        # PCIe AER & RAS dmesg delta
        pre = "[1.0] kernel ready\n"
        self.assertEqual(ck.pcie_aer(pre, pre)[0], "PASS")
        self.assertEqual(ck.pcie_aer(pre, pre + "[2.0] pcieport: PCIe Bus Error: severity=Uncorrected\n")[0], "FAIL")
        self.assertEqual(ck.ras_errors(pre, pre + "[2.0] EDAC MC0: 1 UE memory read error\n")[0], "FAIL")
        # Per-GPU bandwidth & p5 & slow-card median ratio
        mat = matrix(["device_to_device_memcpy_write_ce"], 4, 810)
        per_g = ck.bandwidth_per_gpu(mat, "device_to_device_memcpy_write_ce", 4)
        self.assertEqual(per_g[0]["valid_peers"], 3)
        self.assertEqual(per_g[0]["p5"], 810.0)
        # NCCL table extraction & real alltoall N/A + 16B alignment
        rows = ck.nccl_table(nccl_log())
        self.assertTrue(any(r["size_bytes"] == 2**33 and r["oop_busbw"] == 770.0 for r in rows))
        alltoall_log = ("# size #wrong #wrong\n"
                        + "".join(f"{(2**i) - ((2**i) % (72*16))} 1 float none -1 2.3 3.4 645.3 0 2.4 3.5 658.9 N/A\n"
                                  for i in range(11, 34))
                        + "# Out of bounds values : 0 OK\n")
        self.assertEqual(ck.nccl(alltoall_log, 72, max_bytes=8 * 2**30)[0], "PASS")
        self.assertEqual(ck.nccl(alltoall_log.replace("645.3 0", "645.3 1", 1), 72, max_bytes=8 * 2**30)[0], "FAIL")
        # Verify nccl_tests.sh is invoked WITHOUT --gpu-affinity (avoiding single-GPU rank isolation bug)
        with patch.dict(os.environ, SSH_USER="root", HPC_BENCH_DIR="/opt/hpc",
                        DCGM_LOG_DIR="/tmp", LOG_BASE="/tmp", REPORT_DIR="/tmp"):
            dummy_run = runner.Run("02_comm_nvlink", None, HOSTS, runner.DEFAULTS.copy())
            nccl_cmd = modules.mpi(dummy_run, "microbenchmarks/nccl_tests.sh", ["--op", "allreduce"],
                                   72, with_gpu_affinity=False)
            self.assertNotIn("--gpu-affinity", nccl_cmd)
            hpl_cmd = modules.mpi(dummy_run, "hpl-mxp.sh", [], 72, with_gpu_affinity=True)
            self.assertIn("--gpu-affinity", hpl_cmd)
        # Read-only fio (Sheet 10 M.2 system disk)
        ro_doc = json.dumps({"jobs": [
            {"jobname": n, "error": 0, "read": {"iops": 200000, "bw_bytes": 6500000000,
             "clat_ns": {"mean": 15000, "percentile": {"99.000000": 45000}}}}
            for n in ("read", "randread")]})
        self.assertEqual(extras.fio_result(ro_doc, {}, allow_write=False)[0], "PASS")
        # ANSI stripping + ib_read_lat parsing + dmon_stats extraction
        ansi_line = "\x1b[0;31m       GFLOPS = 4.0654e+05, per GPU =   58076.50\x1b[0m"
        self.assertIn("GFLOPS = 4.0654e+05", ck.strip_ansi(ansi_line))
        self.assertNotIn("\x1b", ck.strip_ansi(ansi_line))
        lat_text = (" #bytes #iterations    t_min[usec]    t_max[usec]  t_typical[usec]    t_avg[usec]    t_stdev[usec]   99% percentile[usec]\n"
                    " 8       2000          3.81           6.42         3.95               3.96           0.12             4.07\n")
        lat = ck.parse_ib_lat(lat_text)
        self.assertAlmostEqual(lat["avg_us"], 3.96)
        self.assertAlmostEqual(lat["p99_us"], 4.07)

    def test_counter_deltas(self):
        s = nvlink_data()
        self.assertEqual(ck.links(links())[0], "PASS")
        self.assertEqual(ck.links(links().replace("50.000", "25.000", 1))[0], "FAIL")
        self.assertEqual(ck.counters(s, s)[0], "PASS")
        self.assertEqual(ck.counters(s, s.replace("Errors: 0","Errors: 1",1))[0], "FAIL")
        self.assertEqual(ck.counters(s, s.replace("BER: 0", "BER: N/A", 1))[0], "INCOMPLETE")
        self.assertEqual(ck.counters("", "")[0], "INCOMPLETE")

    def test_ecc_xid(self):
        card = ("<gpu><ecc_errors><volatile><uncorrectable><total>0</total></uncorrectable>"
                "</volatile></ecc_errors><remapped_rows><remapping_failure>No</remapping_failure>"
                "</remapped_rows></gpu>")
        xml = "<nvidia_smi_log>" + card*4 + "</nvidia_smi_log>"
        self.assertEqual(ck.gpu_xml(xml)[0], "PASS")
        self.assertEqual(ck.gpu_xml(xml.replace(">0<", ">1<",1))[0], "FAIL")
        self.assertEqual(ck.gpu_xml(xml.replace(">No<", ">Yes<",1))[0], "FAIL")
        old = "[1] NVRM: Xid 79\n"
        self.assertEqual(ck.xid(old, old)[0], "PASS")
        self.assertEqual(ck.xid(old, old+old)[0], "FAIL")

    def test_nccl(self):
        s = nccl_log()
        self.assertEqual(ck.nccl(s,72)[0], "PASS")
        self.assertEqual(ck.nccl(s.replace("770 0", "770 1",1),72)[0], "FAIL")
        self.assertEqual(ck.nccl(s.replace("780 0", "780 1",1),72)[0], "FAIL")
        self.assertEqual(ck.nccl(s.replace("17179869184", "8"),72)[0], "INCOMPLETE")

    def test_hpc_nccl_program_names_and_checks(self):
        for op, program in (("allreduce", "all_reduce"), ("allgather", "all_gather"),
                            ("reduce_scatter", "reduce_scatter"), ("alltoall", "alltoall"),
                            ("broadcast", "broadcast"), ("reduce", "reduce")):
            for suffix in ("_perf", "_perf_mpi"):
                name = program + suffix
                raw = (f"# Collective test starting: /workspace/{name}\n# validation: 1\n"
                       + nccl_log() + f"# Collective test concluded: {name}\n")
                if op == "alltoall":
                    raw = raw.replace("780 0", "780 N/A")
                with self.subTest(name=name):
                    self.assertEqual(ck.nccl(raw, 72, op=op)[0], "PASS")
                    for bad in (raw.replace(name, name+"_other", 1), raw.replace("validation: 1", "validation: 0"),
                                raw.replace("770 0", "770 N/A", 1), raw.replace("770 0", "nan 0", 1),
                                raw.replace("17179869184", "17179869183"), raw + raw):
                        self.assertEqual(ck.nccl(bad, 72, op=op)[0], "INCOMPLETE")
                    for bad in (raw.replace("770 0", "770 1", 1), raw.replace("0 OK", "1 FAILED"),
                                raw + "NCCL WARN transport error\n"):
                        self.assertEqual(ck.nccl(bad, 72, op=op)[0], "FAIL")

    def test_nccl_alignment_and_post_burn_range(self):
        sizes = [(2**i // 1152) * 1152 for i in range(3, 31)]
        raw = ("# Collective test starting: alltoall_perf_mpi\n# size #wrong #wrong\n"
               + "".join(f"{size} 1 float none -1 1 11 12 0 1 12 13 N/A\n" for size in sizes)
               + "# Out of bounds values : 0 OK\n")
        self.assertEqual(ck.nccl(raw, 72, 2**30, "alltoall")[0], "PASS")
        self.assertEqual(ck.nccl(raw, 72, 2**34, "alltoall")[0], "INCOMPLETE")
        self.assertEqual(ck.nccl(raw.replace(str(sizes[-1]), "0"), 72, 2**30, "alltoall")[0], "INCOMPLETE")
        self.assertEqual(ck.nccl(raw.replace("alltoall", "all_reduce"), 72, 2**30, "allreduce")[0], "INCOMPLETE")

    def test_nvbandwidth_stacked_directions_and_total(self):
        for name in [*modules.SUT_BIDIR, *modules.SUT_SM[-2:]]:
            case = json.loads(matrix([name], 4, 800))["nvbandwidth"]["testcases"][0]
            def raw(rows):
                return json.dumps({"nvbandwidth": {"testcases": [dict(case, bandwidth_matrix=rows)]}})
            rows = case["bandwidth_matrix"] * 2 + [
                ["N/A" if i == j else 1600 for j in range(4)] for i in range(4)]
            self.assertEqual(ck.bandwidth(raw(rows), [name], 4)[0], "PASS")
            self.assertEqual(ck.bandwidth_per_gpu(raw(rows), name, 4)[0]["mean"], 1600)
            self.assertEqual(ck.bandwidth_matrix_summary(raw(rows), name, 4)["valid_pairs"], 12)
            for bad in (rows[:-1], rows[4:], [*rows[:4], ["N/A"] * 4, *rows[5:]],
                        rows[:8] + rows[:4]):
                self.assertEqual(ck.bandwidth(raw(bad), [name], 4)[0], "INCOMPLETE")

    def test_nvbandwidth_test_identity(self):
        name = modules.SUT[0]
        report = json.loads(matrix([name], 4, 810))
        cases = report["nvbandwidth"]["testcases"]
        for status, want in (("Waived", "SKIP"), ("Running", "INCOMPLETE"), ("Error", "FAIL")):
            cases[0]["status"] = status
            self.assertEqual(ck.bandwidth(json.dumps(report), [name], 4)[0], want)
        cases.append(dict(cases[0], status="Passed"))
        self.assertEqual(ck.bandwidth(json.dumps(report), [name], 4)[0], "FAIL")
        table = "0 N/A 810\n1 810 N/A\n"
        raw = f"Running {name}.\n{table}SUM {name} 1620\n"
        self.assertEqual(ck.bandwidth(raw, [name], 2)[0], "PASS")
        for bad in (raw.replace(table, "Running another_test.\n"+table), raw.replace(table, table*2)):
            self.assertEqual(ck.bandwidth(bad, [name], 2)[0], "INCOMPLETE")

    def test_hpl_residual_must_have_its_own_verdict(self):
        raw = ("||Ax-b||_oo / (EPS * N) = 1.15E-04 ...... PASSED\n"
               "\x1b[0;31m GFLOPS = 4.0654e+05, per GPU = 58076.50\x1b[0m\n"
               "LU GFLOPS = 5.15e+06, per GPU = 735750.86\n"
               "UCX  ERROR cuDevicePrimaryCtxGetState(...) failed: unrecognized error code 4\n")
        self.assertEqual(ck.hpl_summary(raw), (None, (406540, 58076.5), (5150000, 735750.86)))
        for bad in (raw.replace("PASSED", "\nOther test PASSED"), raw.replace("1.15E-04", "NaN"),
                    raw + raw, raw.replace(" GFLOPS", " missing")):
            self.assertEqual(ck.hpl_summary(bad)[0][0], "INCOMPLETE")
        for bad in (raw.replace("PASSED", "FAILED"), raw.replace("code 4", "code 400")):
            self.assertEqual(ck.hpl_summary(bad)[0][0], "FAIL")

    def test_perftest_units_and_iperf_errors(self):
        raw = "BW peak[Gb/sec] BW average[Gb/sec]\n1048576 5000 0.00 755.45 2.5\n"
        rdma = dict(kind="rdma")
        self.assertEqual(ck.network_gbps(raw, rdma, 1048576), 755.45)
        for bad in (raw.replace("Gb/sec", "MB/sec"), raw * 2, raw.replace("5000", "0")):
            with self.assertRaises(ValueError):
                ck.network_gbps(bad, rdma, 1048576)
        with self.assertRaises(ValueError):
            ck.parse_ib_lat("8 2 1.2 2.3 2.0 2.1 0.2 2.3 2.3")
        with self.assertRaises(ValueError):
            ck.network_gbps('{"error":"aborted","end":{"sum_received":{"bits_per_second":2e11}}}',
                            dict(kind="tcp"), 0)

    def test_all_directed_pairs(self):
        names = ["multinode_"+n for n in modules.SUT]
        report = matrix(names,72,700)
        state, info = ck.bandwidth(report, names, 72,650)
        self.assertEqual(state, "PASS")
        self.assertIn("5112", info)
        self.assertEqual(ck.bandwidth(report,names,72,800)[0], "FAIL")
        self.assertEqual(ck.evaluate(lambda t: ck.bandwidth(t,names,72,650),
                                     report.replace('"700"', '"N/A"',1))[0], "INCOMPLETE")

    def test_dmon(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"test.log"
            s = "".join(f"GPU {g} 55 60 1368 98 1500 0\n" for g in range(4))*20
            for old, new, want in [("1368","1368","PASS"),("1368","900","FAIL"),
                                   ("1500 0","1500 0x80","FAIL"),("55","N/A","INCOMPLETE")]:
                path.write_text(s.replace(old, new))
                self.assertEqual(ck.dmon(path,20,runner.DEFAULTS,True)[0], want)
            path.write_text(s)
            stats = ck.dmon_stats(path, gpus_per_tray=4)
            self.assertEqual(stats[0]["samples"], 20)
            self.assertEqual(stats[0]["power_avg_w"], 1368.0)
            self.assertEqual(stats[0]["temp_gpu_max_c"], 60.0)
            self.assertEqual(stats[0]["throttle_events"], 0)


class Rack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = patch.dict(os.environ, LOG_BASE=tmp.name, REPORT_DIR=str(self.root/"reports"),
                              SESSION_ID="20261229_120000",
                              SESSION_DIR=str(self.root/"reports"/"session_20261229_120000"),
                              SSH_USER="root", HPC_BENCH_DIR="/opt/hpc", DCGM_LOG_DIR=tmp.name,
                              NVDEBUG_BIN="nvdebug", POWER_SHELF_IP="", REDFISH_USER="", REDFISH_PASS="",
                              GB300_HPC_IMAGE="", GB300_PYTORCH_IMAGE="",
                              GB300_DCGM_IMAGE="", GB300_TOOLS_IMAGE="")
        self.env.start()
        self.addCleanup(self.env.stop)
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.addCleanup(self.stack.close)
        self.calls = []
        self.busy = self.offline = None

    def make(self, module="02_comm_nvlink", seconds=None):
        run = runner.Run(module, seconds, HOSTS, runner.DEFAULTS.copy())
        run.prepare()
        return run

    def reply(self, h, args):
        if h == self.offline:
            return 255, ""
        if args == modules.BOOT:
            return 0, f"00000000-0000-4000-8000-{HOSTS.index(h):012d}\n"
        if args[0] == "nvidia-smi":
            if "query-gpu" in args[1]:
                return 0, "".join(f"{g}, GPU-{h}-{g}, NVIDIA GB300, 280000, 580.1, 1.0\n" for g in range(4))
            if "compute-apps" in args[1]:
                return 0, "987, train, 2024\n" if self.busy == h else ""
            if args[-1] == "-s":
                return 0, links()
            if args[-1] == "-e":
                return 0, nvlink_data()
            return 0, "P2P OK\n"
        if args[0] == "dmesg":
            return 0, "[0] booted\n"
        if args[0] == "nvidia-imex-ctl":
            nodes = "".join(f"Node #{i} - {host} - READY - Version: 580.00\n"
                            for i, host in enumerate(HOSTS) if host != self.offline)
            return 0, "Connectivity Table Legend:\nD - Disconnected\n" + nodes + "Domain State: UP\n"
        if args[0] == "nvbandwidth":
            return 0, matrix(args[args.index("-t")+1:], 4, 810)
        if args[0] == "dcgmi":
            plugin = args[args.index("--run")+1]
            if plugin == "mnnvbandwidth":
                (self.root/"dcgm_mndiag_mnnvbandwidth_stdout.txt").write_text(
                    matrix(["multinode_"+n for n in modules.SUT], 72, 810))
            return 0, json.dumps(mn_report(plugin))
        if args[0] == "mpirun":
            n = int(args[args.index("-np")+1])
            proof = rank_lines(HOSTS[:n//4] if n > 4 else [h])
            if any("nvshmem" in arg for arg in args):
                return 0, proof + "alltoall\n1024 32 float block 9.81 1.2 2.3\n"
            if "/bin/true" in args:
                return 0, proof
            op = args[args.index("--op")+1]
            ranks = "".join(f"# Rank {i} on t{i//4} device {i%4}\n" for i in range(n))
            return 0, proof + ranks + f"# Collective test starting: {op}_perf_mpi\nMNNVL enabled\n16 nvls channels\n" + nccl_log().replace("770 0", "850 0")
        raise AssertionError(f"unexpected {args}")

    def fake_process(self, args, **opts):
        host = runner.HEAD
        if args[0] == "ssh":
            host = args[-2].split("@")[1]
            args = shlex.split(args[-1])[7:]
        self.calls.append((host, args))
        rc, raw = self.reply(host, args)
        opts["stdout"].write(raw.encode())
        opts["stderr"].write(b"diagnostic stderr\n")
        class Process(contextlib.nullcontext):
            returncode = rc
            def poll(self):
                return rc
        p = Process()
        p.enter_result = p
        return p

    def execute(self, run):
        with patch.object(subprocess, "Popen", self.fake_process):
            modules.execute(run)
        return run.archive()

    def test_successful_rack_and_archives(self):
        run = self.make()
        self.assertEqual(self.execute(run),0,[r for r in run.records if not r["optional"] and r["status"]!="PASS"][:2])
        self.assertTrue(run.name.startswith("02_nvlink_collective_"))
        with tarfile.open(run.module_report / "raw_logs_archive.tar.gz") as tf:
            self.assertEqual(len([p for p in tf.getnames() if p.endswith(".tar.gz")]),18)
            summary = json.load(tf.extractfile(f"{run.name}/summary.json"))
            self.assertEqual(set(summary["trays"].values()), {"PASS"})
            self.assertIn(f"{run.name}/mut_headnode/comm_mndiag_mnnvbandwidth.stdout.txt",tf.getnames())
            inner = tf.extractfile(f"{run.name}/trays/{HOSTS[0]}_02_comm_nvlink.tar.gz")
            with tarfile.open(fileobj=io.BytesIO(inner.read())) as tray:
                self.assertEqual(len(json.load(tray.extractfile(f"{HOSTS[0]}/nvloom_multicast.entities.json"))),4)
        self.assertEqual(len([c for h,c in self.calls if "reduce_scatter" in c]),21)
        self.assertTrue(any("mnnvbandwidth.targetNumPairs=-1" in c for h,c in self.calls))
        self.assertEqual(len([c for h,c in self.calls if "nvloom" in c]),5)
        # Verify auto-filled Excel checklist & programmatic report were generated in session_dir
        xlsx_files = list(run.session_dir.glob("GB300_NVL72_验收记录表_*.xlsx"))
        md_files = list(run.session_dir.glob("GB300_NVL72_验收总结报告_*.md"))
        txt_files = list(run.session_dir.glob("GB300_NVL72_验收总结报告_*.txt"))
        self.assertEqual(len(xlsx_files), 1)
        self.assertEqual(len(md_files), 1)
        self.assertEqual(len(txt_files), 1)
        md_content = md_files[0].read_text(encoding="utf-8")
        self.assertIn("重点关注与优先处置事项", md_content)
        self.assertIn("GB300 理论峰值", md_content)

    def test_report_uses_latest_measurement_and_requires_its_archive(self):
        # Make a complete, initially passing session with the real archive writer.
        coverage = {
            "01_gpu": [("GPU", 4, "bf16_median_tflops fp8_median_tflops fp4_median_tflops "
                        "hbm_stream_triad_tbs hbm_copy_sm_gbs c2c_h2d_gbs c2c_d2h_gbs")],
            "04_burnin_12h": [("GPU", 4, "burnin_power_avg_w")],
            "05_cpu": [("CPU", 2, "single_core_fp64_fma_gops"), ("core", 144, "core_fp64_fma_gops")],
            "06_memory": [("CPU", 2, "local_triad_gbs remote_triad_gbs")],
            "07_storage": [("disk", 3, "fio_read_gbs fio_randread_iops")],
            "08_network": [("port", 6, "negotiated_rate_gbps fec_err_delta link_downed_delta")],
        }

        def measure(mod, status="PASS"):
            run = self.make(mod)
            run.online = HOSTS
            run.add(runner.HEAD, "rack", (status, "fixture"))
            for h in HOSTS:
                run.add(h, "tray", ("PASS", "fixture"))
                for prefix, n, keys in coverage.get(mod, []):
                    for i in range(n):
                        for key in keys.split():
                            run.metric("test", h, f"{prefix}{i}", key, 1000)
            with patch.object(report_gen, "generate_outputs", return_value=(None, None, None)):
                self.assertEqual(run.archive(), int(status != "PASS"))
            return run

        with patch.object(runner, "stamp", return_value="2026-01-01T00:00:00+00:00"):
            runs = {mod: measure(mod) for mod in runner.MODULES}
        old = runs["02_comm_nvlink"]

        def check_reports(status, module_status=None):
            book, md, txt = report_gen.generate_outputs(old.session_dir)
            self.assertIn(f"**整柜自动检查总评**：**`{status}`**", md.read_text(encoding="utf-8"))
            self.assertIn(f"整柜自动总评     : {status} ", txt.read_text(encoding="utf-8"))
            with zipfile.ZipFile(book) as zf:
                self.assertTrue(any(f"02_comm_nvlink:{module_status or status}".encode() in zf.read(name)
                                    for name in zf.namelist() if name.startswith("xl/worksheets/sheet")))
            return txt.read_text(encoding="utf-8")

        check_reports("PASS")
        # A failed launch or a pending module after a trip must supersede the old PASS.
        marker = old.session_dir / "batch_02.status"
        marker.write_text("ERROR 调度失败 fixture", encoding="utf-8")
        self.assertIn("调度失败 fixture", check_reports("ERROR"))
        marker.write_text("SKIP 保护停载 fixture", encoding="utf-8")
        self.assertIn("保护停载 fixture", check_reports("INCOMPLETE", "SKIP"))
        marker.unlink()
        archive = old.module_report / "raw_logs_archive.tar.gz"
        original = archive.read_bytes()
        archive.unlink()
        self.assertIn("raw_logs_archive.tar.gz", check_reports("INCOMPLETE"))
        for bad in (b"", original[:200], (runs["01_gpu"].module_report / archive.name).read_bytes()):
            archive.write_bytes(bad)
            self.assertEqual(excel_report.collect_session_runs(old.session_dir)[old.module]["status"], "INCOMPLETE")
        archive.write_bytes(original)
        with patch.object(runner, "stamp", return_value="2026-01-01T01:00:00+00:00"):
            new = measure(old.module, "FAIL")
        # A copy/restore gave the old success a newer mtime than the failed rerun.
        os.utime(new.module_report / "run_data.json", (1, 1))
        self.assertIn(new.name, check_reports("FAIL"))
        (new.module_report / archive.name).unlink()
        self.assertIn(new.name, check_reports("FAIL"))
        with patch.object(runner, "stamp", return_value="2026-01-01T02:00:00+00:00"):
            fixed = measure(old.module)
        self.assertIn(fixed.name, check_reports("PASS"))
        (old.session_dir / "02_nvlink_collective_20990101_000000").mkdir()
        self.assertIn("run_data.json", check_reports("INCOMPLETE"))

    def test_baseline_requires_each_tray_and_matching_summary(self):
        run = self.make("00_env")
        run.online = HOSTS
        for h in HOSTS:
            run.add(h, "inventory", ("PASS", "fixture"))
        self.assertEqual(run.archive(), 0)
        archive = run.module_report / "raw_logs_archive.tar.gz"
        original = archive.read_bytes()
        with tarfile.open(fileobj=io.BytesIO(original)) as src, tarfile.open(archive, "w:gz") as dest:
            for member in src:
                if f"/trays/{HOSTS[-1]}_" not in member.name:
                    dest.addfile(member, src.extractfile(member) if member.isfile() else None)
        baseline = self.make("09_recovery").baseline
        self.assertEqual(baseline["status"], "INCOMPLETE")
        self.assertIn(HOSTS[-1], baseline["results"][-1]["detail"])
        archive.write_bytes(original)
        data = run.module_report / "run_data.json"
        doc = json.loads(data.read_text(encoding="utf-8"))
        doc["finished"] = "different run"
        data.write_text(json.dumps(doc), encoding="utf-8")
        baseline = self.make("03_power").baseline
        self.assertEqual(baseline["status"], "INCOMPLETE")
        self.assertIn("summary.json", baseline["results"][-1]["detail"])

    def test_excel_highlight_and_report_deviations(self):
        run = self.make("01_gpu")
        # Simulate one slow GPU (900 TFLOP/s BF16 vs 1650 TFLOP/s peers -> < 1250 & < 0.95x median)
        for idx, h in enumerate(HOSTS[:2]):
            for g in range(4):
                val = 900.0 if (idx == 0 and g == 0) else 1650.0
                run.metric("06_gpu_compute", h, f"GPU{g}", "bf16_median_tflops", val, "TFLOP/s")
                run.metric("06_gpu_compute", h, f"GPU{g}", "hbm_stream_triad_tbs", 7.35, "TB/s")
        run.add(HOSTS[0], "gpu_diag_r4.json", ("FAIL", "GPU0 memtest failed"))
        run.online = HOSTS
        run.archive()
        hl_file = run.session_dir / "excel_highlights.json"
        self.assertTrue(hl_file.is_file())
        hls = json.loads(hl_file.read_text(encoding="utf-8"))
        self.assertTrue(any(x["sheet"] == "GPU算力" and x["cell"] == "C9" and x["level"] == "alert" for x in hls))
        xlsx_p = next(run.session_dir.glob("GB300_NVL72_验收记录表_*.xlsx"))
        with zipfile.ZipFile(xlsx_p) as zf:
            wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
            self.assertIn('fullCalcOnLoad="1"', wb_xml)
            s8_xml = zf.read("xl/worksheets/sheet8.xml").decode("utf-8")
            self.assertIn("<v>900.0</v>", s8_xml)
            # Formula in H9 (=IF(ISNUMBER(C9)...) must remain intact!
            self.assertIn("IF(ISNUMBER(C9)", s8_xml)
        md_p = next(run.session_dir.glob("GB300_NVL72_验收总结报告_*.md"))
        md_txt = md_p.read_text(encoding="utf-8")
        self.assertIn("GPU0 memtest failed", md_txt)
        self.assertIn("GPU算力!C9", md_txt)
        # Verify default burn-in target in Sheet 05 (sheet7.xml F21) is 12 hours
        with zipfile.ZipFile(xlsx_p) as zf:
            s7_xml = zf.read("xl/worksheets/sheet7.xml").decode("utf-8")
            self.assertRegex(s7_xml, r'r="F21"[^>]*><v>12(?:\.0)?</v>')

    def test_inventory_dossier_generation(self):
        env = self.make("00_env")
        env.online = HOSTS[:2]
        for h in env.online:
            f = env.folder(h)
            (f / "os.log").write_text('PRETTY_NAME="Ubuntu 24.04.2 LTS"\n', encoding="utf-8")
            (f / "kernel.log").write_text("6.8.0-1020-nvidia-64k\n", encoding="utf-8")
            (f / "page_size.log").write_text("65536\n", encoding="utf-8")
            (f / "bios_sysfs.log").write_text("product_name=GB300 Tray\nbios_version=2.1.0\nbios_date=11/2026\nproduct_serial=SN-TRAY-01\n", encoding="utf-8")
            (f / "lscpu.log").write_text("Architecture: aarch64\nModel name: Neoverse-V2\nSocket(s): 2\nCPU(s): 144\n", encoding="utf-8")
            (f / "meminfo.log").write_text("MemTotal: 996147200 kB\n", encoding="utf-8")
            (f / "inventory.csv").write_text("0, GPU-0001, NVIDIA GB300, 279552, 580.196.11, 97.00.50.00.01\n", encoding="utf-8")
            (f / "nvme_sysfs.log").write_text("nvme0 | SAMSUNG MZTL63T8HFLT | S777N01 | GDC5302Q | 32.0 GT/s PCIe | x4 | 3.840\n", encoding="utf-8")
            (f / "nic_fw.log").write_text("mlx5_0 | fw=40.51.1000 | board=MT_0000001234 | pci=0000:03:00.0 | rate=800 Gb/sec (4X XDR) | state=4: ACTIVE\n", encoding="utf-8")
        env.archive()
        inv_md = next(env.session_dir.glob("GB300_NVL72_软硬件配置与版本清册_*.md"))
        inv_json = next(env.session_dir.glob("GB300_NVL72_软硬件配置与版本清册_*.json"))
        txt = inv_md.read_text(encoding="utf-8")
        self.assertIn("580.196.11", txt)
        self.assertIn("SAMSUNG MZTL63T8HFLT", txt)
        self.assertIn("40.51.1000", txt)
        doc = json.loads(inv_json.read_text(encoding="utf-8"))
        self.assertEqual(doc["online_trays"], 2)
        self.assertEqual(len(doc["nvmes"]), 2)

    def test_offline_and_busy_no_stress(self):
        for issue in ("offline", "busy"):
            self.offline = self.busy = None
            setattr(self,issue,HOSTS[-1])
            run = self.make("04_burnin_12h",43200)
            self.assertNotEqual(self.execute(run),0)
            self.assertFalse(any(c[0] in ("mpirun","dcgmi") for _,c in self.calls))
            self.assertEqual(len(list((run.root/"trays").glob("*.tar.gz"))),18)
            self.assertNotEqual(run.status(HOSTS[-1]),"PASS")
            self.assertEqual(run.status(HOSTS[0]),"SKIP")

    def test_partial_trays_only_run_independent_workloads(self):
        self.offline = HOSTS[-1]
        run = self.make("05_cpu")
        with patch.object(extras, "host_stress") as stress:
            self.assertEqual(self.execute(run), 1)
        self.assertCountEqual([c.args[1] for c in stress.call_args_list], HOSTS[:-1])
        comm = self.make()
        self.assertEqual(self.execute(comm), 1)
        ranks = [(h, int(c[c.index("-np")+1])) for h, c in self.calls if c[0] == "mpirun"]
        self.assertEqual({n for _, n in ranks}, {4, 8, 64})
        self.assertEqual({h for h, n in ranks if n == 4}, set(HOSTS[:-1]))
        self.assertTrue(any(r["item"]=="NCCL 72 卡" and r["status"]=="SKIP" and
                            self.offline in r["detail"] for r in comm.records))

    def test_storage_only_skips_the_unhealthy_device(self):
        run = self.make("07_storage")
        h = HOSTS[0]
        def reply(_, args):
            if args[0] == "ls":
                return 0, "nvme0 nvme1 nvme2"
            if args[:2] == ["nvme", "smart-log"]:
                return 0, json.dumps(dict(critical_warning=int(args[2]=="/dev/nvme1"), media_errors=0))
            if args[0] == "bash" and "current_link_speed" in " ".join(args):
                return 0, "".join(f"nvme{i} | 32.0 GT/s PCIe | x4 | NVMe\n" for i in range(3))
            return 0, "test"
        self.reply = reply
        targets = [dict(slot=f"D{i}", path=f"/mnt/{i}", device=f"/dev/nvme{i}n1") for i in range(3)]
        with patch.object(subprocess, "Popen", self.fake_process), \
                patch.object(disks, "inventory", return_value=targets), \
                patch.object(extras, "fio_result", return_value=("PASS", "mock")):
            extras.storage(run, h)
        results = {r["item"]:r["status"] for r in run.records if r["item"].startswith("fio_")}
        self.assertEqual(results, {"fio_D0.json":"PASS", "fio_D1.json":"SKIP", "fio_D2.json":"PASS"})
        self.assertIn("nvme1_smart.json", run.blocker(host=h, items={"fio_D1.json"}))
        self.assertEqual(run.status(h), "FAIL")

    def test_short_burn_and_stale_logs(self):
        run = self.make("04_burnin_12h",60)
        with patch.object(subprocess, "Popen", self.fake_process):
            modules.mndiag(run,"mnubergemm","burn","mnubergemm.time_to_run=60",60)
        self.assertEqual(run.status(),"FAIL")
        self.assertFalse((run.head/"burn.stdout.txt").exists())

    def test_gpu_and_host_modules(self):
        original = self.reply
        def fixture(h, args):
            cmd = args[0]
            if cmd == "nvidia-smi" and "topo" in args:
                return 0, "".join(f"GPU{i} X NV18 0-71 {i//2} N/A\n" for i in range(4))
            if cmd == "nvidia-smi" and args[-1] == "-x":
                card = ("<gpu><gpu_fabric><state>Completed</state><status>Success</status></gpu_fabric>"
                        "<ecc_errors><volatile><uncorrectable><total>0</total></uncorrectable></volatile>"
                        "</ecc_errors><remapped_rows><remapping_failure>No</remapping_failure></remapped_rows></gpu>")
                return 0, "<nvidia_smi_log>"+"".join(card.replace("<gpu>",f"<gpu><uuid>GPU-{h}-{g}</uuid>") for g in range(4))+"</nvidia_smi_log>"
            if cmd == "bash":
                joined = " ".join(args)
                if "dcgmi diag" in joined:
                    names = ["software"]
                    if " 4 " in f" {joined} ":
                        names += ["memory","pcie","diagnostic","memory_bandwidth","targeted_stress",
                                  "targeted_power","memtest","pulse_test","nvbandwidth"]
                    if "targeted_power" in joined:
                        names.append("targeted_power")
                    rows = [dict(entity_group_id=1,entity_id=g,status="Pass") for g in range(4)]
                    tests = [dict(name=n,test_summary={"status":"Pass"},results=rows) for n in names]
                    return 0,json.dumps({"DCGM Diagnostic":{"test_categories":[{"tests":tests}]}})
                if "stream-gpu-test" in joined:
                    return 0, "".join(f"===== GPU {i} GPU-{h}-{i} =====\nTriad: 6250000\n" for i in range(4))
                if "nvbandwidth --format" in joined:
                    cases = [dict(name=n,status="Passed",bandwidth_matrix=[[190]]) for n in modules.C2C[:2]]
                    return 0, "".join(f"=== {g} 1 10\n" + json.dumps(dict(nvbandwidth=dict(testcases=cases))) +
                                      "\n" for g in args[-2:])
                if "cutlass_profiler" in joined:
                    uid, _, kernel, _, _, label, _, _ = args[-8:]
                    if label == "fp4":
                        kernel_run = f"Operation: {kernel}\nStatus: Success\n"
                        return 0, kernel_run + "Disposition: Passed\n" + "".join(
                            f"===== ROUND {r} =====\n" + kernel_run + "Math: 7000000 GFLOP/s\n" for r in (1, 2, 3))
                    return 0, json.dumps(dict(uuid=uid, dtype=label, verified=True, sample_max_abs_errors=[0]*4,
                                              round_tflops=[7000]*3, shape=[8192 if label == "fp64" else 16384]*3))
                if "cpu_fma_fp64" in joined:
                    return 0, ("=== single ===\n" + "".join(
                        f"core={i} verified=1 vec_elems=2 elapsed_s=5.01 fp64_fma_gops=52.1\n" for i in (0,72)) +
                        "=== all ===\n" + "".join(
                        f"core={i} verified=1 vec_elems=2 elapsed_s=30.1 fp64_fma_gops=48.2\n" for i in range(144)))
                if "numactl --cpunodebind" in joined:
                    return 0,"Copy: 400000\nScale: 400000\nAdd: 400000\nTriad: 380000\nSolution Validates\n"
                if "edac" in joined:
                    return 0,"mc0 0\n"
                if "current_link_speed" in joined:
                    return 0,"nvme0 | 32.0 GT/s PCIe | x4 | NVMe\n"
                if "/sys/class/infiniband" in joined:
                    return 0,"mlx5_0:1 | rate=400 Gb/sec | state=4: ACTIVE | link_downed=0 | fec_err=0\n"
                if "GB300_GEMM_OUT" in args:
                    stats = "0 errors\n" if "check" in args else "Mean: 48000\n"
                    return 0, rank_lines([h]) + "\n===== GEMM SUMMARY =====\n" + "".join(
                        f"===== GPU {i} =====\n{stats}" for i in range(4))
                if "tar -czf" in joined:
                    return 77,""
                return 0,rank_lines([h]) + "rank 0 GEMM\n"
            if cmd == "nvbandwidth":
                names = args[args.index("-t")+1:]
                cases = [dict(name=n,status="Passed",bandwidth_matrix=[[3100]*4]) for n in names]
                return 0, json.dumps(dict(nvbandwidth=dict(testcases=cases)))
            if cmd == "env" and "cutlass_profiler" in args:
                return 0,"Problem ID: 1\nDisposition: Passed\nMath: 1440000 GFLOP/s\n"
            if cmd == "mpirun":
                launch = "GB300_HPL " + " ".join(args[args.index("./hpl-mxp.sh"):]) + "\n"
                return 0, rank_lines(HOSTS if h == runner.HEAD else [h]) + launch + ("  ||Ax-b||_oo = 1.15e-04 ...... PASSED\n"
                           "\x1b[0;31m       GFLOPS = 4.0654e+05, per GPU =   58076.50\x1b[0m\n"
                           "    LU GFLOPS = 5.1503e+06, per GPU =  735750.86\x1b[0;34m\n")
            if cmd in ("tar","cat") and args != modules.BOOT and "meminfo" not in args[-1]:
                return 77,""
            if cmd == "lscpu":
                return 0,CPU_INFO
            if cmd == "cat" and args[-1] == "/proc/meminfo":
                return 0,"MemTotal: 980000000 kB\n"
            if cmd == "stress-ng":
                method = "cpu" if "--cpu" in args else "vm"
                return 0, f"stress-ng: metrc: [1] {method} 500 900.0 60 0.0 1000\nsuccessful run completed\n"
            if cmd == "env":
                return 0, "Copy: 400\nScale: 500\nAdd: 500\nTriad: 400\nSolution Validates\n"
            if cmd == "numactl":
                return 0, "".join(f"node {n} cpus: " + " ".join(map(str, range(72*n,72*n+72))) +
                                  f"\nnode {n} size: 452000 MB\n" for n in range(2))
            if cmd in ("ip", "rdma", "lspci", "findmnt", "ibstat"):
                return 0,"data\n"
            if cmd == "nvme":
                return 0,'{"critical_warning":0,"media_errors":0}\n'
            if cmd == "ls":
                return 0,"nvme0\n"
            return original(h,args)
        self.reply = fixture
        for idx,want in [(1,"PASS"),(5,"PASS"),(6,"PASS"),(7,"FAIL"),(8,"SKIP")]:
            run = self.make(runner.MODULES[idx])
            with patch.object(subprocess,"Popen",self.fake_process):
                modules.execute(run)
            self.assertEqual(run.status(),want,[r for r in run.records if r["status"]!="PASS"
                                                 and not r["optional"]][:2])
            if idx in (1,5,6):
                self.assertEqual(run.archive(),0)
                report = next(run.session_dir.glob("*验收总结报告*.md")).read_text(encoding="utf-8")
                self.assertIn("硬件实测覆盖", report)
                self.assertIn("| GPU | 72/72 | 无 |", report)
                if idx == 5:
                    self.assertIn("| 核 | 2592/2592 | 无 |", report)
            if idx == 5:
                self.assertEqual(len([m for m in run.metrics if m["name"] == "core_fp64_fma_gops"]),2592)
                self.assertEqual(len([m for m in run.metrics if m["name"] == "single_core_fp64_fma_gops"]),36)
            if idx == 1:
                for key in ("bf16_median_tflops", "fp8_median_tflops", "fp4_median_tflops",
                            "hbm_stream_triad_tbs", "dcgm_l4_fail_skip"):
                    self.assertEqual(len({(m["host"], m["entity"]) for m in run.metrics if m["name"] == key}),72)
                m_names = {m["name"] for m in run.metrics}
                self.assertIn("hpl_mxp_pflops", m_names)
                self.assertIn("hpl_mxp_lu_pflops", m_names)
        self.assertFalse(any(extras.FIO in c for _,c in self.calls))

    def test_full_window_and_inline_collective_validation(self):
        from concurrent.futures import Future
        run = self.make("04_burnin_12h", 43200)
        run.online = HOSTS
        run.snapshot = {h: {"uuids": [f"GPU-{h}-{g}" for g in range(4)]} for h in HOSTS}
        run.add(runner.HEAD, "baseline", ("PASS", "mock"))
        def watch(w):
            for h in HOSTS:
                path = run.folder(h)/w.label
                path.write_text("".join(f"GPU {g} 60 62 1340 99 1500 0\n" for g in range(4)))
                path.with_suffix(".frames").write_text("")
            return True
        def launch(h, args):
            self.assertIn(runner.OWNED_JOB, args)
            prefix = "".join(f"RACK_GPU {HOSTS.index(h)*4+g} GPU-{h}-{g}\n" for g in range(4))
            return 0,prefix+f"RACK_BURN node={HOSTS.index(h)} ranks=72 rounds=432000 seconds=43230 wrong=0\n"
        def enter(owner):
            owner.jobs = [Future() for _ in range(72)]
            return owner
        self.reply = launch
        with patch.object(power.Watch,"__enter__",watch), patch.object(power.Watch,"__exit__",return_value=None), \
                patch.object(power.HostBurnCompanion,"__enter__",enter), \
                patch.object(power,"synchronized_window",return_value=(43200.75,72,97800,96480)), \
                patch.object(ck,"dmon",return_value=("PASS","mock")), \
                patch.object(subprocess,"Popen",self.fake_process):
            power._stress(run,False)
        self.assertEqual(run.status(),"PASS",[r for r in run.records if r["status"]!="PASS"][:2])
        metrics = {m["name"]:m["value"] for m in run.metrics}
        self.assertEqual(metrics["sustained_load_hours"],12)
        self.assertEqual(metrics["sustained_collective_errors"],0)
        self.assertEqual(metrics["burnin_gpu_total_peak_kw"],97.8)
        self.assertEqual(len([m for m in run.metrics if m["name"]=="burnin_power_avg_w"]),72)

    def test_monitor_guard(self):
        run = self.make("03_power",600)
        run.online = HOSTS
        with patch.object(power.Watch,"start",lambda self,h: None), patch.object(
                subprocess,"Popen",self.fake_process):
            power.stress(run, True)
        self.assertEqual(run.status(),"INCOMPLETE")
        self.assertFalse(self.calls)

    def test_environment_and_recovery(self):
        original = self.reply
        rebooted = False
        zero_domain = False
        def reply(h, args):
            if args[0] == "mpirun" or "mndiag" in args:
                return original(h,args)
            if "--check-ranks" in args:
                return 0,"".join(f"RACK_GPU {HOSTS.index(h)*4+g} GPU-{h}-{g}\n" for g in range(4))+"PROBE_OK\n"
            if args == modules.BOOT:
                rc, value = original(h, args)
                if h == HOSTS[0] and os.name == "posix" and not rebooted:
                    return rc, Path(modules.BOOT[-1]).read_text()
                return rc, ("1"+value[1:] if rebooted else value)
            if args[0] in ("nvidia-imex-ctl", "nvidia-smi") and "-x" not in args:
                return original(h, args)
            if "-x" in args:
                cu = "00000000-0000-0000-0000-000000000000" if zero_domain else "11111111-2222-3333-4444-555555555555"
                card = (f"<gpu><fabric><state>Completed</state><status>Success</status>"
                        f"<clusterUuid>{cu}</clusterUuid><cliqueId>0</cliqueId></fabric></gpu>")
                return 0,"<log>"+"".join(card.replace("<gpu>", f"<gpu><uuid>GPU-{h}-{g}</uuid>")
                                          for g in range(4))+"</log>"
            if args[0] == "bash" and "nvcc --version" in " ".join(args):
                return 0, "CUDA release 13.0"
            if args[0] == "ipmitool":
                return 0, "CPU | 01 | ok | 2.3 | 50 degrees C"
            if args[0] == "bash" and "fw_ver" in " ".join(args):
                return 0, "mlx5_0 | fw=1.0\n"
            if args[0] == "bash" and "systemctl" in " ".join(args):
                return 0, "nvidia-dcgm=active\nnvidia-persistenced=active\nnvidia-imex=active\n"
            values = {"lscpu":CPU_INFO, "getconf":"65536", "dcgmi":"dcgmi 4.7.0",
                      "nvcc":"CUDA release 13.0", "cat":"MemTotal: 980000000 kB"}
            return 0,values.get(args[0],"ok")
        self.reply = reply
        for obj, fn in ((rack, "verify_firmware"), (rack, "inspect_devices"), (disks, "inventory"),
                        (extras, "network_identity"), (extras, "network"), (extras, "storage"),
                        (modules, "burnin_verify")):
            self.stack.enter_context(patch.object(obj, fn))
        env = self.make("00_env")
        env.site["manual_evidence"] = dict.fromkeys(("backplane", "cold_plates", "manifold", "boards",
            "fru", "redundancy", "leak_selftest", "oob_failover", "console"), "record-1")
        self.assertEqual(self.execute(env),0,[r for r in env.records if not r["optional"] and r["status"]!="PASS"][:2])
        self.assertTrue(any(m["name"]=="same_domain_gpus" and m["value"]==72 for m in env.metrics))
        rebooted = True
        recovery = self.make("09_recovery")
        self.assertEqual(self.execute(recovery),0,[r for r in recovery.records if not r["optional"] and r["status"]!="PASS"][:2])
        self.assertEqual(len([r for r in recovery.records if r["item"]=="reboot"]),18)
        self.assertFalse(any("reboot" in c for _,c in self.calls))
        extras.storage.reset_mock()
        extras.network.reset_mock()
        modules.burnin_verify.side_effect = lambda r: r.add(runner.HEAD, "GEMM", ("FAIL", "wrong result"))
        failed = self.make("09_recovery")
        self.assertEqual(self.execute(failed), 1)
        self.assertEqual(extras.storage.call_count, 18)
        extras.network.assert_called_once_with(failed)
        # Multi-tray rack with all-zero ClusterUUID must fail fabric_domain
        zero_domain = True
        bad_env = self.make("00_env")
        self.assertEqual(self.execute(bad_env), 1)
        self.assertTrue(any(r["item"]=="fabric_domain" and r["status"]=="FAIL" for r in bad_env.records))
        os.utime(bad_env.module_report / "run_data.json", (1, 1))
        self.assertEqual(self.make("09_recovery").baseline["run"], bad_env.name)

    def test_power_and_burnin_dry_run(self):
        original = self.reply
        def reply(h, args):
            if args[0]=="bash":
                joined = " ".join(args)
                if "targeted_power" in joined:
                    rows = [dict(entity_group_id=1,entity_id=g,status="Pass") for g in range(4)]
                    test = dict(name="targeted_power",test_summary={"status":"Pass"},results=rows)
                    return 0,json.dumps({"DCGM Diagnostic":{"test_categories":[{"tests":[test]}]}})
                if "thermal_zone" in joined:
                    return 0,"soc_thermal temp_c=45.0\n"
                return 77,""
            if args[0]=="nvidia-smi" and "limit" in args[1]:
                return 0,"".join(f"{g},1400,1400\n" for g in range(4))
            if args[0]=="nvidia-smi" and "-x" in args:
                card = ("<gpu><ecc_errors><volatile><uncorrectable><total>0</total></uncorrectable>"
                        "</volatile></ecc_errors><remapped_rows><remapping_failure>No</remapping_failure>"
                        "</remapped_rows></gpu>")
                return 0,"<log>"+"".join(card.replace("<gpu>",f"<gpu><uuid>GPU-{h}-{g}</uuid>") for g in range(4))+"</log>"
            if args[0]=="ipmitool":
                return 0,"CPU | 01 | ok | 2.3 | 50 degrees C"
            if args[0] in ("tar","cat") and args != modules.BOOT:
                return 77,""
            return original(h,args)
        self.reply = reply
        for mod in ("03_power", "04_burnin_12h"):
            run = self.make(mod, 1)
            self.assertEqual(self.execute(run), 1)
            self.assertEqual(run.status(), "INCOMPLETE")
            self.assertTrue(any(r["item"] == "load_gate" for r in run.records))
            self.assertFalse(any(r["item"] == "duration" for r in run.records))
            self.assertEqual(len([r for r in run.records if r["item"] == "bmc_sdr_post.log"]), 18)
        self.assertFalse(any("mndiag" in c for _, c in self.calls))

    def test_network_directions(self):
        fec = "0"
        def reply(h, args):
            if args[0]=="bash" and "===RAIL===" in " ".join(args):
                cmd, size = ("ib_write_bw",4) if "ib_write_bw" in " ".join(args) else ("iperf3",2)
                return 0, ("===RAIL===\n"+reply(h,[cmd])[1]+"\n")*size
            if args[0]=="iperf3":
                return 0,'{"end":{"sum_received":{"bits_per_second":180000000000}}}'
            if Path(args[0]).name=="ib_write_bw":
                return 0,"  1048576   123456   0.00    755.75    5.3\n"
            if Path(args[0]).name=="ib_read_lat":
                if not args[-1].startswith("10."):
                    return 0, "Connection closed\n"
                return 0," 8       2000          3.81           6.42         3.95               3.96           0.12             4.07\n"
            if args[0]=="ping":
                return 0,"3 packets transmitted, 3 received, 0% packet loss\n"
            if args[0]=="bash" and "/sys/class/infiniband" in " ".join(args):
                return 0,"".join(f"mlx5_{i}:1 | rate={800 if i<4 else 200} Gb/sec | state=4: ACTIVE | link_downed=0 | fec_err={fec}\n"
                                 for i in range(6))
            return 0,"data"
        self.reply = reply
        run = self.make("08_network")
        run.site["network"] = [dict(kind="rdma" if i<4 else "tcp", device=f"mlx5_{i}", port=1,
                                interface=f"net{i}", addresses=[f"10.0.{i}.{j}" for j in range(1,19)],
                                **({"use_cuda": i} if i<4 else {})) for i in range(6)]
        run.online = HOSTS
        def identity(run, h):
            run.snapshot[h] = {"port_map": extras.network_plan(run.site)}
            run.add(h,"port_identity",("PASS","mock"))
            return True
        with patch.object(subprocess,"Popen",self.fake_process), patch("gb300.extras.time.sleep"), \
                patch.object(extras, "network_identity", identity):
            extras.network(run)
        self.assertEqual(run.status(),"PASS",[r for r in run.records if r["status"]!="PASS"][:2])
        for name, count in (("iperf3",72), ("ib_write_bw",144), ("ib_read_lat",144)):
            self.assertEqual(len([c for _,c in self.calls if Path(c[0]).name==name]),count)
        self.assertEqual(len([m for m in run.metrics if m["name"].startswith("concurrent_")]),72)
        self.assertEqual(sum(m["name"]=="rdma_8b_avg_lat_us" for m in run.metrics), 72)
        self.assertTrue(any(m["name"]=="negotiated_rate_gbps" and m["value"]==800.0 for m in run.metrics))
        fec = "N/A"
        run.online = HOSTS[:-1]
        self.calls.clear()
        with patch.object(subprocess,"Popen",self.fake_process), patch("gb300.extras.time.sleep"), \
                patch.object(extras, "network_identity", identity):
            extras.network(run)
        self.assertEqual({h for h,c in self.calls if Path(c[0]).name=="ib_write_bw"}, set(HOSTS[:-2]))
        self.assertTrue(any(r["status"] == "INCOMPLETE" and r["item"] == "net_counters_delta" for r in run.records))
        self.assertTrue(any(r["status"]=="SKIP" and HOSTS[-1] in r["detail"] for r in run.records))

    def test_meter_and_no_hidden_password(self):
        import threading
        stop = threading.Event()
        run = self.make("03_power",1)
        def sample(*args):
            stop.set()
            return {"rack_w":135500, "leak":True}
        with patch.object(power,"sample",sample):
            power.monitor_meter(run,{"fields":{"rack_w":"power","leak":"leak"}},stop,1)
        self.assertTrue(run.cancel.is_set())
        self.assertEqual(run.status(),"FAIL")
        site = self.root/"bad.json"
        site.write_text('{"meters":[{"url":"https://u:p@server","fields":{"rack_w":"a"}}]}')
        with self.assertRaises(ValueError):
            runner.load_site(site)

    def test_hpc_stderr_cannot_hide_a_warning(self):
        run = self.make()
        raw = "# Collective test starting: all_reduce_perf_mpi\n" + nccl_log()
        run.cmd(runner.HEAD, "collective.log", [sys.executable, "-c",
                f"import sys;print({raw!r});print('NCCL WARN transport error',file=sys.stderr)"],
                lambda t: ck.nccl(t, 72, op="allreduce"), check_stderr=True)
        self.assertEqual(run.records[-1]["status"], "FAIL")
        self.assertNotIn("NCCL WARN", (run.head/"collective.log").read_text())
        self.assertIn("NCCL WARN", (run.head/"collective.log.stderr").read_text())

    def test_nonzero_exit_and_cancel(self):
        run = self.make()
        run.cmd(runner.HEAD, "dcgm.log", [sys.executable, "-c", "print('DCGM 4.8.0');exit(235)"])
        self.assertEqual(run.records[-1]["status"], "ERROR")
        self.assertIn("nv-hostengine", run.records[-1]["detail"])
        run.cmd(runner.HEAD, "test.json", [sys.executable, "-c",
                "import sys;print('{}');print('bad',file=sys.stderr);sys.exit(9)"])
        self.assertEqual(run.records[-1]["status"],"ERROR")
        self.assertEqual(json.loads((run.head/"test.json").read_text()),{})
        self.assertIn("bad",(run.head/"test.json.stderr").read_text())
        self.assertIn("bad", run.records[-1]["detail"])
        run.cmd(runner.HEAD, "absent.log", [str(run.head/"absent-tool")])
        self.assertEqual(run.records[-1]["status"], "SKIP")
        # allow_skip turns exit 77 and permission denied into SKIP
        run.cmd(runner.HEAD, "skip77.log", [sys.executable, "-c",
                "import sys;print('unsupported',file=sys.stderr);sys.exit(77)"], allow_skip=True)
        self.assertEqual(run.records[-1]["status"],"SKIP")
        run.cmd(runner.HEAD, "skipperm.log", [sys.executable, "-c",
                "import sys;print('dmesg: Operation not permitted',file=sys.stderr);sys.exit(1)"],
                allow_skip=True)
        self.assertEqual(run.records[-1]["status"],"SKIP")
        run.cancel.set()
        self.assertEqual(run.archive(),130)
        self.assertTrue((run.root/"checklist_metrics.csv").exists())
        self.assertIn("[SKIP 汇总", (run.root/"summary.txt").read_text(encoding="utf-8"))

    def test_joint_failure_is_local_but_alarm_cancels(self):
        run = self.make()
        run.online = HOSTS
        run.abort_load("rack_burn", "worker exited")
        run.cmd(runner.HEAD, "peer", ["unused"], supervised=True)
        self.assertEqual(run.records[-1]["status"], "SKIP")
        self.assertEqual(run.cmd(runner.HEAD, "next", [sys.executable, "-c", "print(1)"]), "1\n")
        self.assertEqual(run.archive(), 1)
        alarm = self.make("03_power", 600)
        alarm.online = HOSTS
        self.reply = lambda *_: (0, "Coolant | 1 | cr | 1 | high\n")
        with patch.object(subprocess, "Popen", self.fake_process):
            power.check_sdr(alarm, HOSTS[0], "pre")
        self.assertTrue(alarm.cancel.is_set())
        self.assertEqual(alarm.archive(), 130)


if __name__ == "__main__":
    unittest.main()
