"""Regression checks for evidence, error handling and rack-only reporting."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from gb300 import acceptance as runner, checks, disks, excel_report, extras
from gb300 import modules, power, preflight, rack, report_gen, specs
from tests.test_acceptance import HOSTS, matrix, nccl_log


def drives():
    return [dict(slot=f"D{i}", device=f"/dev/nvme{i}n1", path=f"/test/d{i}") for i in range(3)]


def rack_observations():
    doc = dict(rack_id="rack-1", redundancy="N+N", feeds="OK")
    for role, size in (("nvlink", 9), ("oob", 2), ("bf3", 18), ("psu", 4)):
        doc[role] = []
        for i in range(size):
            row = dict(serial=f"{role}-{i}", model="B3240" if role == "bf3" else "unit",
                       firmware="1.0", health="OK", ports="OK", fans="OK", services="OK",
                       uplink="OK", management="OK", redundancy="OK", alarms="OK",
                       sharing="OK", input="OK")
            if role == "bf3":
                row.update(mode="DPU", port_count=2, host=HOSTS[i])
            if role == "nvlink":
                row["asics"] = [dict(id=g, health="OK", ports="OK") for g in range(2)]
            doc[role].append(row)
    site = dict(rack_id="rack-1", firmware=dict.fromkeys(("nvlink", "bf3", "oob", "psu"), "1.0"),
                power_modules=[s["serial"] for s in doc["psu"]])
    return site, doc


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.run = Mock(site=copy.deepcopy(runner.DEFAULTS), rack=True, head=self.tmp, seconds=1,
                        cancel=threading.Event(), gpus_per_tray=4, snapshot={})
        self.run.trip.side_effect = lambda *_: self.run.cancel.set()

    def test_one_missing_or_duplicate_core(self):
        topology = {n: (list(range(n*72, n*72+72)), 460) for n in range(2)}
        def rows(ids, seconds):
            return "".join(f"core={i} verified=1 vec_elems=2 elapsed_s={seconds} fp64_fma_gops=50\n" for i in ids)
        prefix = rows([0,72],5) + "=== all ===\n"
        for subset in (list(range(143)), list(range(143))+[0]):
            state = extras.core_results(self.run,"t",topology,prefix+rows(subset,30),{})
            self.assertEqual(state[0],"INCOMPLETE")
        self.assertEqual(extras.core_results(self.run,"t",topology,prefix+rows(range(144),30),{})[0],"PASS")

    def test_coverage_lists_specific_gpu_and_core(self):
        def record(entity, name):
            return dict(host=HOSTS[0],entity=entity,name=name,value=1)
        cards = [record(f"GPU{i}",name) for i in range(4) for name in
                 ("bf16_median_tflops","fp8_median_tflops","fp4_median_tflops","hbm_stream_triad_tbs",
                  "hbm_copy_sm_gbs","c2c_h2d_gbs","c2c_d2h_gbs") if i != 2 or name != "c2c_d2h_gbs"]
        cores = [record(f"CPU{i//72}/core{i}","core_fp64_fma_gops") for i in range(144) if i != 80]
        rows = report_gen.hardware_coverage({"01_gpu":{"trays":HOSTS,"metrics":cards},
                                             "05_cpu":{"trays":HOSTS,"metrics":cores}})
        self.assertIn(("GPU",HOSTS[0],3,4,[2]), rows)
        self.assertIn(("核",HOSTS[0],143,144,[80]), rows)

    def test_sustained_load_uses_all_ranks_and_rejects_early_exit(self):
        run = self.run
        run.hosts = HOSTS
        run.script_dir = self.tmp
        run.status.return_value = "PASS"
        for i,h in enumerate(HOSTS):
            power.sustained_gpu(run,h)
            args = run.cmd.call_args.args[2]
            self.assertIn("--nnodes=18",args)
            self.assertIn("--nproc-per-node=4",args)
            self.assertIn(f"--node-rank={i}",args)
            score = run.cmd.call_args.args[3]
            msg = f"RACK_BURN node={i} ranks=72 rounds=9 seconds=31.02 wrong=0"
            self.assertEqual(score(msg)[0],"PASS")
            for bad in ("",msg.replace("wrong=0","wrong=2"),msg.replace("31.02","0.3"),
                        msg.replace("ranks=72","ranks=68")):
                self.assertNotEqual(score(bad)[0],"PASS")
        run.status.return_value = "ERROR"
        power.sustained_gpu(run,HOSTS[0])
        self.assertTrue(run.cancel.is_set())

    def test_full_load_supervises_all_disks_and_host(self):
        self.run.site.update(fio_dirs=drives())
        companion = power.HostBurnCompanion(self.run)
        companion.duration = 43200
        with patch.object(companion,"job") as job:
            companion.start("t")
        self.assertEqual([c.args[1] for c in job.call_args_list],
                         ["burn_D0.json","burn_D1.json","burn_D2.json","burn_cpu_vm.log"])
        disk = job.call_args_list[0].args[3]
        self.assertEqual(disk('{"jobs":[{"error":1}]}')[0],"FAIL")
        cpu = job.call_args_list[3].args[3]
        good = "[1] cpu 5 43200.00\n[1] vm 9 43200.00\nsuccessful run completed"
        self.assertEqual(cpu(good)[0],"PASS")
        self.assertEqual(cpu(good.replace("vm 9 43200","vm 9 1"))[0],"FAIL")

    def test_domain(self):
        rows = [dict(cluster_uuid="12345678-1234-1234-1234-123456789000", clique_id="0",
                     fabric_state="Completed", fabric_status="Success") for _ in range(72)]
        self.assertEqual(rack.domain(rows, 72)[0], "PASS")
        rows[-1]["clique_id"] = "1"
        self.assertEqual(rack.domain(rows, 72)[0], "FAIL")
        rows[-1]["clique_id"] = None
        self.assertEqual(rack.domain(rows, 72)[0], "INCOMPLETE")
        rows[-1]["cluster_uuid"] = ""
        self.assertEqual(rack.domain(rows, 72)[0], "INCOMPLETE")

    def test_inventory_requires_individual_assets_and_dual_feed(self):
        site, doc = rack_observations()
        self.assertEqual(rack.validate_devices(doc, HOSTS, site)[1], 18)
        for role, key, value in (("nvlink", "asics", []), ("bf3", "host", HOSTS[1]),
                                 ("bf3", "mode", "NIC"), ("oob", "uplink", "DOWN"),
                                 ("psu", "sharing", "FAIL"), ("psu", "serial", "psu-2"),
                                 ("nvlink", "firmware", "wrong")):
            bad = copy.deepcopy(doc)
            bad[role][0][key] = value
            with self.assertRaises(ValueError):
                rack.validate_devices(bad, HOSTS, site)
        doc["feeds"] = "FAULT"
        with self.assertRaises(ValueError):
            rack.validate_devices(doc, HOSTS, site)

    def test_port_evidence(self):
        data = "mlx5_0:1 | rate=800 Gb/sec | state=4: ACTIVE | link_downed=1 | fec_err=2"
        for val, want in ((data,"PASS"), (data.replace("800","400"),"FAIL"),
                          (data.replace("ACTIVE","DOWN"),"FAIL"), (data[:-1],"INCOMPLETE"),
                          (data[:-1]+"0","INCOMPLETE"), (data[:-1]+"3","FAIL")):
            self.assertEqual(checks.ib_counters_delta(data, val, {"mlx5_0:1":800})[0][0], want)
        self.assertEqual(checks.ib_counters_delta(data,data,{"mlx5_1:1":800})[0][0],"INCOMPLETE")

    def test_edac_disappearing_and_reset(self):
        for after in ("NO_EDAC", "", "mc0 0", "mc0 0\nmc1 3", "mc0 2\nmc1 N/A"):
            extras.record_edac(self.run, "t", "mc0 1\nmc1 2", after)
            self.assertEqual(self.run.add.call_args.args[2][0], "INCOMPLETE")
        self.run.metric.assert_not_called()
        extras.record_edac(self.run, "t", "mc0 1\nmc1 2", "mc0 2\nmc1 3")
        self.assertEqual(self.run.metric.call_args.args[-1], 2)
        self.assertEqual(self.run.add.call_args.args[2][0], "FAIL")

    def test_no_alias_or_implicit_write(self):
        self.assertIn("--readonly", disks.READ)
        self.assertIn("--allow_file_create=0", disks.BURN)
        self.assertNotIn("--rw=write", disks.READ)
        self.assertIn("root_disk", disks.WRITE)
        for idx, key, value in ((2, "allow_write", True), (1, "allow_write", "false"),
                                (1, "device", "/dev/nvme0n2"), (0, "path", "/test/d1"),
                                (0, "slot", "D2"), (0, "path", "/mnt/../tmp")):
            rows = drives()
            rows[idx][key] = value
            with self.assertRaises(ValueError):
                disks.targets({"fio_dirs":rows})

    def test_drive_identity(self):
        self.run.site.update(fio_dirs=drives(), firmware={"M": "1"})
        data = [dict(DevicePath=r["device"], Firmware="1", ModelNumber="M",
                     PhysicalSize=1920000000000 if i == 2 else 3840000000000, SerialNumber=f"s{i}")
                for i, r in enumerate(drives())]
        self.assertEqual(disks.inventory(self.run, "t", json.dumps({"Devices":data[::-1]})), drives())
        data[-1]["SerialNumber"] = "s0"
        self.assertFalse(disks.inventory(self.run, "t", json.dumps({"Devices":data})))

    def test_one_slow_pair(self):
        names = ["multinode_device_to_device_memcpy_write_ce"]
        raw = matrix(names, 72, 810).replace('"810"', '"65"', 1)
        self.assertEqual(checks.bandwidth(raw, names, 72, 650, .90)[0], "FAIL")

    def test_nccl_proof_and_scale(self):
        ranks = "".join(f"# Rank {i} on host{i//4} device {i%4}\n" for i in range(72))
        raw = ranks + "MNNVL enabled\n16 nvls channels\n" + nccl_log().replace("770 0","860 0")
        for log, expected in ((raw,"PASS"), (raw.replace("MNNVL",""),"INCOMPLETE"),
                              (raw.replace("16 nvls","0 nvls"),"INCOMPLETE"),
                              (raw.replace("860 0","660 0"),"FAIL"), (raw.replace(ranks,""),"INCOMPLETE")):
            self.assertEqual(modules.score_collective(log,72,"allreduce",2**34)[0],expected)

    def test_sustained_window_interruption_and_peak(self):
        files = {i: self.tmp/str(i) for i in range(18)}
        for h, path in files.items():
            path.write_text("".join(f"{i + h/100:.2f} 4 {5600 if h == i else 5200}\n" for i in range(10)))
        duration, _, peak, avg = power.synchronized_window(files, 72, 0, 10)
        self.assertAlmostEqual(duration, 9)
        self.assertLess(peak, 18*5600)
        self.assertGreaterEqual(avg, 18*5200)
        original = files[0].read_text()
        for new_line in ("4.00 3 5200\n", "", "4.00 0 0\n"):
            files[0].write_text(original.replace("4.00 4 5200\n", new_line))
            self.assertLess(power.synchronized_window(files, 72, 0, 10)[0], 5)

    def test_thermal_trip_and_invalid_frames(self):
        path = self.tmp/"dmon.log"
        raw = b"GPU 0 50 86 1300 90 1200 0\nGPU 1 N/A N/A 0 0 0 0\n"
        power.capture_frames(self.run, "t", io.BytesIO(raw), path)
        self.run.trip.assert_called_once()
        self.assertTrue(path.with_suffix(".frames").read_text().strip().endswith("0 0"))

    def test_meter_alarm_and_loss(self):
        meter = dict(fields={"in_c":"a"}, ranges={"in_c":[1,30]})
        for response in (40, None):
            self.run.cancel.clear()
            with patch.object(power, "sample", return_value={"in_c":response}):
                power.monitor_meter(self.run, meter, threading.Event(), 0)
            self.assertTrue(self.run.cancel.is_set())
            self.assertNotEqual(self.run.add.call_args.args[2][0], "PASS")

    @unittest.skipUnless(os.name == "posix", "requires bash and setsid")
    def test_job_exit_and_eof(self):
        cmd = ["bash","-c",runner.OWNED_JOB,"test","bash","-c"]
        with subprocess.Popen(cmd+["exit 17"],stdin=subprocess.PIPE) as p:
            self.assertEqual(p.wait(timeout=6),17)
        with subprocess.Popen(cmd+["echo ready; exec sleep 15"],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as p:
            self.assertEqual(p.stdout.readline().strip(),b"ready")
            p.stdin.close()
            self.assertEqual(p.wait(timeout=8),130)

    def test_bundle_exact_coverage(self):
        root = self.tmp
        self.assertFalse(preflight.check_bundle(root, True)["sha256_ok"])
        installer = (preflight.REPO_ROOT/"scripts/download_offline_deps.sh").read_text(encoding="utf-8")
        files = ["install_on_gb300.sh"] + ["debs/dcgm/" + name for name in
                 re.findall(r'^\s+"(datacenter-gpu-manager-4-[\w.-]+_arm64\.deb)"$', installer, re.M)]
        for _, key, pattern, required, _ in preflight.BUNDLE_ITEMS:
            if required and key != "dcgm-debs":
                files.append(pattern.replace("*", ""))
        files.extend(f"apt_arm64/{p}_1_arm64.deb" for p in preflight.APT_EXPECTED_PKGS)
        for name in files:
            path = root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"fixture")
        digest = hashlib.sha256(b"fixture").hexdigest()
        sums = root/"SHA256SUMS"
        valid = "".join(f"{digest}  {name}\n" for name in files)
        sums.write_text(valid)
        self.assertTrue(preflight.check_bundle(root, True)["ready"])
        sums.write_text(valid + f"{digest}  ../outside\n")
        self.assertFalse(preflight.check_bundle(root, True)["ready"])

    def test_unknowns_and_disk_binding(self):
        host = HOSTS[0]
        cfg = self.run.site
        cfg["network"] = [dict(kind="tcp",device="mlx5_4",port=1)]
        def m(key, value, entity):
            return dict(host=host, name=key, value=value, entity=entity)
        doc = dict(status="INCOMPLETE", trays=dict.fromkeys(HOSTS), site=cfg,
                   metrics=[m("volatile_ue",0,"GPU0"),m("node_cores",72,"CPU0"),
                            m("nvswitch_trays_healthy",9,"rack"),m("slot","D1","/dev/nvme0n1"),
                            m("slot","D0","/dev/nvme1n1"),m("capacity_tb",3.84,"/dev/nvme0n1"),
                            m("capacity_tb",3.84,"/dev/nvme1n1"),m("fio_read_gbs",6.3,"/dev/nvme0n1")],
                   results=[dict(host=host,item="Xid",status="SKIP")])
        plan, _ = excel_report.build_autofill_plan({"04_burnin_12h":doc}, specs.load_specs())
        cells = {(s,ref):v for s,rows in plan.items() for ref,v,*_ in rows}
        self.assertEqual(cells["存储","H10"],6.3)
        for sheet, refs in (("GPU健康","G9 H9 I9 J9 K9"),("存储","H9 H11"),("整柜清点","F16"),
                            ("CPU与内存","D9 H9 I9"),("外部网络","E81 H81 I81"),
                            ("供电与长稳","G12 G22 G23 G24 G25 G26 G27 G32")):
            for ref in refs.split():
                self.assertNotIn((sheet,ref),cells)

    def test_manual_edits_and_scope(self):
        def add(module, scope):
            p = self.tmp/module
            p.mkdir(exist_ok=True)
            doc = dict(scope=scope, module=module, status="PASS", site=self.run.site,
                       trays=dict.fromkeys(HOSTS), metrics=[], results=[])
            (p/"run_data.json").write_text(json.dumps(doc))
        add("00_env","component")
        self.assertIsNone(excel_report.generate_session_excel(self.tmp))
        md, _ = report_gen.generate_session_report(self.tmp)
        self.assertIn("INCOMPLETE",md.read_text(encoding="utf-8"))
        add("00_env","rack")
        book = excel_report.generate_session_excel(self.tmp)
        book.write_bytes(b"signed workbook")
        updated = excel_report.generate_session_excel(self.tmp)
        self.assertNotEqual(updated,book)
        self.assertEqual(book.read_bytes(),b"signed workbook")
        self.assertEqual(excel_report.generate_session_excel(self.tmp), updated)
        add("02_comm_nvlink","component")
        with self.assertRaises(ValueError):
            excel_report.collect_session_runs(self.tmp)
