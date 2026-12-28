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
import tempfile
import unittest
from unittest.mock import patch

import acceptance as runner
import checks as ck
import modules
import power
import extras

HOSTS = [f"192.0.2.{i}" for i in range(1, 19)]


def mn_report(test="mnubergemm"):
    nodes = []
    results = []
    for i, h in enumerate(HOSTS):
        gpu = [dict(entity_group="GPU", entity_id=g) for g in range(4)]
        nodes.append(dict(host_id=i, hostname=h, entities=gpu))
        results.extend(dict(r, host_id=i, status="Pass") for r in gpu)
    suite = dict(name=test, results=results, status="Pass", test_summary={"status": "Pass"})
    return dict(metadata={"num_hosts": 18}, hosts=nodes, test_categories=[{"tests": [suite]}])


def matrix(names, n, value):
    table = [["N/A" if i == j else str(value) for j in range(n)] for i in range(n)]
    return json.dumps({"nvbandwidth": {"testcases": [
        dict(status="Passed", name=name, bandwidth_matrix=table) for name in names]}})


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
        base = Path(__file__).resolve().parent
        self.assertEqual(len(runner.hosts_from((base/"hosts.txt.example").read_text())),18)
        self.assertEqual(runner.load_site(base/"site.example.json")["burnin_min_seconds"],43200)

    def test_fio(self):
        results = []
        for name in ("read","write","randread","randwrite"):
            data = {"iops": 150000, "bw_bytes": 6000000000,
                    "clat_ns": {"mean": 18440, "percentile": {"99.000000": 58000}}}
            results.append({"jobname":name,"error":0,"read":data,"write":data})
        doc = json.dumps({"jobs":results})
        self.assertEqual(extras.fio_result(doc,{})[0],"PASS")
        self.assertEqual(extras.fio_result(doc,{"randread":160000})[0],"FAIL")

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
        test = doc["test_categories"][0]["tests"][0]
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


class Rack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = patch.dict(os.environ, LOG_BASE=tmp.name, REPORT_DIR=str(self.root/"reports"),
                              SSH_USER="root", HPC_BENCH_DIR="/opt/hpc", DCGM_LOG_DIR=tmp.name,
                              NVDEBUG_BIN="nvdebug", POWER_SHELF_IP="", REDFISH_USER="", REDFISH_PASS="")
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
            return 0, "".join(host+" READY\n" for host in HOSTS)
        if args[0] == "nvbandwidth":
            return 0, matrix(modules.SUT, 4, 810)
        if args[0] == "dcgmi":
            plugin = args[args.index("--run")+1]
            if plugin == "mnnvbandwidth":
                (self.root/"dcgm_mndiag_mnnvbandwidth_stdout.txt").write_text(
                    matrix(["multinode_"+n for n in modules.SUT], 72, 810))
            return 0, json.dumps(mn_report(plugin))
        if args[0] == "mpirun":
            return 0, "1024 9.81\n" if any("nvshmem" in arg for arg in args) else nccl_log()
        raise AssertionError(f"unexpected {args}")

    def fake_process(self, args, **opts):
        host = runner.HEAD
        if args[0] == "ssh":
            host = args[-2].split("@")[1]
            args = shlex.split(args[-1])[6:]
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
        with tarfile.open(next(run.report.glob("*.tar.gz"))) as tf:
            self.assertEqual(len([p for p in tf.getnames() if p.endswith(".tar.gz")]),18)
            summary = json.load(tf.extractfile(f"{run.name}/summary.json"))
            self.assertEqual(set(summary["trays"].values()), {"PASS"})
            self.assertIn(f"{run.name}/mut_headnode/comm_mndiag_mnnvbandwidth.stdout.txt",tf.getnames())
            inner = tf.extractfile(f"{run.name}/trays/{HOSTS[0]}_02_comm_nvlink.tar.gz")
            with tarfile.open(fileobj=io.BytesIO(inner.read())) as tray:
                self.assertEqual(len(json.load(tray.extractfile(f"{HOSTS[0]}/nvloom_multicast.entities.json"))),4)
        self.assertEqual(len([c for h,c in self.calls if "reduce_scatter" in c]),19)
        self.assertTrue(any("mnnvbandwidth.targetNumPairs=-1" in c for h,c in self.calls))
        self.assertEqual(len([c for h,c in self.calls if "nvloom" in c]),5)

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

    def test_short_burn_and_stale_logs(self):
        run = self.make("04_burnin_12h",60)
        with patch.object(subprocess, "Popen", self.fake_process):
            modules.mndiag(run,"mnubergemm","burn","mnubergemm.time_to_run=60",60)
        self.assertEqual(run.status(),"INCOMPLETE")
        self.assertFalse((run.head/"burn.stdout.txt").exists())

    def test_gpu_and_host_modules(self):
        original = self.reply
        def fixture(h, args):
            cmd = args[0]
            if cmd == "nvidia-smi" and args[-1] == "-x":
                card = ("<gpu><gpu_fabric><state>Completed</state><status>Success</status></gpu_fabric>"
                        "<ecc_errors><volatile><uncorrectable><total>0</total></uncorrectable></volatile>"
                        "</ecc_errors><remapped_rows><remapping_failure>No</remapping_failure></remapped_rows></gpu>")
                return 0, "<nvidia_smi_log>"+card*4+"</nvidia_smi_log>"
            if cmd == "bash":
                if "diag" in args:
                    names = ["software"]
                    if "4" in args:
                        names += ["memory","pcie","diagnostic","memory_bandwidth","targeted_stress",
                                  "targeted_power","memtest","pulse_test","nvbandwidth"]
                    if "targeted_power" in args:
                        names.append("targeted_power")
                    rows = [dict(entity_group_id=1,entity_id=g,status="Pass") for g in range(4)]
                    tests = [dict(name=n,test_summary={"status":"Pass"},results=rows) for n in names]
                    return 0,json.dumps({"test_categories":[{"tests":tests}]})
                if "--correctness" in args or "--drops" in args:
                    return 0,"".join(f"===== GPU {i} =====\n" + (
                        "0 errors\n" if "--correctness" in args else "Mean: 48000\n") for i in range(4))
                return 0,"rank 0 GEMM\n"
            if cmd == "nvbandwidth":
                names = args[args.index("-t")+1:]
                cases = [dict(name=n,status="Passed",bandwidth_matrix=[[700,700,700,700]]) for n in names]
                return 0, json.dumps(dict(nvbandwidth=dict(testcases=cases)))
            if cmd == "env" and "cutlass_profiler" in args:
                return 0,"Problem ID: 1\nDisposition: Passed\nMath: 1440000 GFLOP/s\n"
            if cmd == "mpirun":
                return 0,"Residual PASSED\n"
            if cmd in ("tar","cat") and args != modules.BOOT and "meminfo" not in args[-1]:
                return 77,""
            if cmd == "lscpu":
                return 0,"Socket(s): 2\nCPU(s): 144\n"
            if cmd == "cat" and args[-1] == "/proc/meminfo":
                return 0,"MemTotal: 980000000 kB\n"
            if cmd == "stress-ng":
                return 0, "stress-ng: metrc: [1] cpu 500 300.0 60 0.0 1000\nsuccessful run completed\n"
            if cmd == "env":
                return 0, "Copy: 400\nScale: 500\nAdd: 500\nTriad: 400\nSolution Validates\n"
            if cmd in ("numactl", "ip", "rdma", "lspci", "findmnt"):
                return 0,"data\n"
            if cmd == "nvme":
                return 0,'{"critical_warning":0,"media_errors":0}\n'
            if cmd == "ls":
                return 0,"nvme0\n"
            return original(h,args)
        self.reply = fixture
        for idx,want in [(1,"PASS"),(5,"PASS"),(6,"PASS"),(7,"SKIP"),(8,"SKIP")]:
            run = self.make(runner.MODULES[idx])
            with patch.object(subprocess,"Popen",self.fake_process):
                modules.execute(run)
            self.assertEqual(run.status(),want,[r for r in run.records if r["status"]!="PASS"
                                                 and not r["optional"]][:2])
        self.assertFalse(any(extras.FIO in c for _,c in self.calls))

    def test_monitor_guard(self):
        run = self.make("03_power",600)
        run.online = HOSTS
        with patch.object(power.Watch,"start",lambda self,h: None), patch.object(
                subprocess,"Popen",self.fake_process):
            power.stress(run, True)
        self.assertEqual(run.status(),"SKIP")
        self.assertFalse(self.calls)

    def test_environment_and_recovery(self):
        original = self.reply
        rebooted = False
        def reply(h, args):
            if args == modules.BOOT:
                rc, value = original(h, args)
                return rc, ("1"+value[1:] if rebooted else value)
            if args[0] in ("nvidia-imex-ctl", "nvidia-smi") and "-x" not in args:
                return original(h, args)
            if "-x" in args:
                card = "<gpu><gpu_fabric><state>Completed</state><status>Success</status></gpu_fabric></gpu>"
                return 0,"<log>"+card*4+"</log>"
            values = {"lscpu":"Socket(s): 2\nCPU(s): 144", "getconf":"65536", "dcgmi":"dcgmi 4.7.0",
                      "nvcc":"CUDA release 13.0", "cat":"MemTotal: 980000000 kB"}
            return 0,values.get(args[0],"ok")
        self.reply = reply
        env = self.make("00_env")
        self.assertEqual(self.execute(env),0)
        rebooted = True
        recovery = self.make("09_recovery")
        self.assertEqual(self.execute(recovery),0)
        self.assertEqual(len([r for r in recovery.records if r["item"]=="reboot"]),18)
        self.assertFalse(any("reboot" in c for _,c in self.calls))

    def test_power_and_burnin_dry_run(self):
        original = self.reply
        def reply(h, args):
            if args[0]=="bash":
                if "targeted_power" in args:
                    rows = [dict(entity_group_id=1,entity_id=g,status="Pass") for g in range(4)]
                    test = dict(name="targeted_power",test_summary={"status":"Pass"},results=rows)
                    return 0,json.dumps({"test_categories":[{"tests":[test]}]})
                return 77,""
            if args[0]=="nvidia-smi" and "limit" in args[1]:
                return 0,"".join(f"{g},1400,1400\n" for g in range(4))
            if args[0]=="nvidia-smi" and "-x" in args:
                card = ("<gpu><ecc_errors><volatile><uncorrectable><total>0</total></uncorrectable>"
                        "</volatile></ecc_errors><remapped_rows><remapping_failure>No</remapping_failure>"
                        "</remapped_rows></gpu>")
                return 0,"<log>"+card*4+"</log>"
            if args[0]=="ipmitool":
                return 0,"CPU | 01 | ok | 2.3 | 50 degrees C"
            if args[0] in ("tar","cat") and args != modules.BOOT:
                return 77,""
            return original(h,args)
        self.reply = reply
        def watch(obj):
            for h in HOSTS:
                (obj.run.folder(h)/obj.label).write_text("".join(
                    f"GPU {g} 50 60 1350 95 1450 0\n" for g in range(4)))
            return True
        with patch.object(power.Watch,"__enter__",watch):
            for mod in ("03_power","04_burnin_12h"):
                run = self.make(mod,1)
                self.assertEqual(self.execute(run),1)
                self.assertEqual(run.status(),"INCOMPLETE",
                                 [r for r in run.records if r["status"]!="PASS" and not r["optional"]][:3])
                self.assertEqual(len([r for r in run.records if r["item"]=="duration"]),1)
                self.assertEqual(len([r for r in run.records if r["item"]=="bmc_sdr_post.log"]),18)
                self.assertTrue(any(r["item"]=="液冷" and r["status"]=="SKIP" for r in run.records))

    def test_network_directions(self):
        def reply(h, args):
            if args[0]=="iperf3":
                return 0,'{"end":{"sum_received":{"bits_per_second":180000000000}}}'
            if args[0]=="ib_write_bw":
                return 0,"  65536   123456   0.00    395.75    5.3\n"
            return 0,"data"
        self.reply = reply
        run = self.make("08_network")
        run.site["network"] = [dict(kind="tcp",addresses=HOSTS),
                               dict(kind="rdma",device="mlx5_0",addresses=HOSTS)]
        run.online=HOSTS
        with patch.object(subprocess,"Popen",self.fake_process), patch("extras.time.sleep"):
            extras.network(run)
        self.assertEqual(run.status(),"PASS")
        for name in ("iperf3","ib_write_bw"):
            self.assertEqual(len([c for _,c in self.calls if c[0]==name]),36)

    def test_meter_and_no_hidden_password(self):
        import threading
        stop = threading.Event()
        run = self.make("03_power",1)
        def sample(*args):
            stop.set()
            return {"rack_w":135500, "leak":True}
        with patch.object(power,"sample",sample):
            power.monitor_meter(run,{},stop,1)
        self.assertEqual(run.status(),"FAIL")
        site = self.root/"bad.json"
        site.write_text('{"meters":[{"url":"https://u:p@server","fields":{"rack_w":"a"}}]}')
        with self.assertRaises(ValueError):
            runner.load_site(site)

    def test_nonzero_exit_and_cancel(self):
        run = self.make()
        run.cmd(runner.HEAD, "test.json", [sys.executable, "-c",
                "import sys;print('{}');print('bad',file=sys.stderr);sys.exit(9)"])
        self.assertEqual(run.records[-1]["status"],"ERROR")
        self.assertEqual(json.loads((run.head/"test.json").read_text()),{})
        self.assertIn("bad",(run.head/"test.json.stderr").read_text())
        run.cancel.set()
        self.assertEqual(run.archive(),130)


if __name__ == "__main__":
    unittest.main()
