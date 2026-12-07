#!/usr/bin/env python3
"""Tests of kit.sh and guard.sh: the hardware gate, the fan controller check,
the guard's trips, and the rehearsal, against stub programs.

Run: python3 -m unittest -v test_kit   (from scripts/k80; needs busybox)

The live image runs these scripts under BusyBox, so they run under BusyBox
here too. Stubs stand in for modprobe, nvidia-smi, lspci, mknod, the CUDA
samples and poweroff; each records its calls. A named pipe stands in for
the fan controller's serial port. No test needs root or a GPU.
"""
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
BUSYBOX = shutil.which("busybox")

GATE_OPEN = """fan_control_verified=yes
cubix_power_qualified=yes
temp_limit_c=80
power_limit_w=120
fan_serial={fan}
fan_heartbeat_s=2
"""

STUB_LOG = 'echo "$(basename "$0") $*" >>"$STUB/calls.log"\n'

STUBS = {
    "modprobe": STUB_LOG,
    "rmmod": STUB_LOG,
    "insmod": STUB_LOG + """case $(cat "$STUB/insmod.mode" 2>/dev/null || echo nodev) in
    nodev) echo "insmod: ERROR: could not insert module $1: No such device" >&2; exit 1 ;;
    badsym) echo "insmod: ERROR: could not insert module $1: Unknown symbol in module" >&2; exit 1 ;;
    ok) exit 0 ;;
esac
""",
    "nvidia-smi": STUB_LOG + """case "$*" in
    "") echo "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."; exit 9 ;;
    *--query-gpu=index,pci.device_id,uuid*)
        echo "0, 0x102D10DE, GPU-k80a"; echo "1, 0x102D10DE, GPU-k80b"; echo "2, 0x118010DE, GPU-disp" ;;
    *--query-gpu=index,temperature.gpu*)
        t=$(cat "$STUB/temp" 2>/dev/null || echo 45)
        echo "0, $t, 61.50, 0x0000000000000000"; echo "1, 44, 60.10, 0x0000000000000000" ;;
    *"-d TEMPERATURE"*) echo "    GPU Slowdown Temp                 : 88 C" ;;
    *-pl*) exit $(cat "$STUB/pl.rc" 2>/dev/null || echo 0) ;;
    *) echo "stub nvidia-smi $*" ;;
esac
""",
    "lspci": STUB_LOG + 'echo "00:00.0 Host bridge"\n',
    "mknod": STUB_LOG,
    "poweroff": STUB_LOG + ': >"$STUB/poweroff.done"\n',
}

SAMPLE = STUB_LOG + """echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" >>"$STUB/calls.log"
[ -f "$STUB/sample.sleep" ] && sleep "$(cat "$STUB/sample.sleep")"
echo "Result = PASS"
exit $(cat "$STUB/sample.rc" 2>/dev/null || echo 0)
"""


@unittest.skipUnless(BUSYBOX, "needs busybox")
class KitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="k80kit-")
        t = self.tmp
        self.stub = os.path.join(t, "stub")
        self.bin = os.path.join(t, "bin")
        self.kit = os.path.join(t, "kit")
        self.run_dir = os.path.join(t, "run")
        self.pci = os.path.join(t, "pci")
        self.nvproc = os.path.join(t, "nvproc")
        for d in (self.stub, self.bin, self.kit, self.run_dir, self.pci,
                  os.path.join(self.nvproc, "gpus")):
            os.makedirs(d)
        for name, body in STUBS.items():
            self._script(os.path.join(self.stub, name), body)
        for s in ("deviceQuery", "bandwidthTest", "p2pBandwidthLatencyTest"):
            self._script(os.path.join(self.bin, s), SAMPLE)
        shutil.copy(os.path.join(HERE, "KIT.CFG"), self.kit)
        with open(os.path.join(t, "devices"), "w") as f:
            f.write("Character devices:\n195 nvidia\n509 nvidia-uvm\n")
        self.fan = os.path.join(t, "ttyACM0")
        self.proc = None
        self.writer_stop = threading.Event()

    def tearDown(self):
        self.writer_stop.set()
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()
        # Background guards and test sessions started by the kit
        subprocess.run(["pkill", "-KILL", "-f", self.tmp], check=False)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _script(self, path, body):
        with open(path, "w") as f:
            f.write("#!/bin/sh\n" + body)
        os.chmod(path, 0o755)

    def _write(self, name, text, where=None):
        with open(os.path.join(where or self.stub, name), "w") as f:
            f.write(text)

    def pci_device(self, slot, device, vendor="0x10de", cls="0x030200"):
        d = os.path.join(self.pci, slot)
        os.makedirs(d)
        for k, v in (("vendor", vendor), ("device", device), ("class", cls)):
            self._write(k, v + "\n", d)
        if vendor == "0x10de":
            open(os.path.join(self.nvproc, "gpus", slot), "w").close()

    def two_k80_gpus(self):
        self.pci_device("0000:05:00.0", "0x102d")
        self.pci_device("0000:06:00.0", "0x102d")

    def gate(self, text, crlf=False):
        if crlf:
            text = text.replace("\n", "\r\n")
        self._write("GATE.TXT", text, self.kit)

    def after(self, value):
        self._write("KIT.CFG", "after=%s\n" % value, self.kit)

    def fan_port(self, lines=("OK",), every=0.5, stop_after=None):
        """A named pipe for the fan port, and a writer that sends LINES in turn,
        repeating the last one, until stop_after seconds have passed."""
        os.mkfifo(self.fan)

        def writer():
            try:
                with open(self.fan, "w") as f:
                    start = time.time()
                    i = 0
                    while not self.writer_stop.is_set():
                        if stop_after is not None and time.time() - start > stop_after:
                            self.writer_stop.wait()
                            break
                        f.write(lines[min(i, len(lines) - 1)] + "\r\n")
                        f.flush()
                        i += 1
                        time.sleep(every)
            except (BrokenPipeError, OSError):
                pass

        threading.Thread(target=writer, daemon=True).start()

    def kit_run(self, timeout=60, wait=True, env=None):
        extra, env = env, dict(os.environ)
        env.update({
            "PATH": self.stub + ":" + os.environ["PATH"],
            "STUB": self.stub,
            "K80_HOME": self.tmp,
            "K80_PCI": self.pci,
            "K80_RUN": self.run_dir,
            "K80_BIN": self.bin,
            "K80_GUARD": os.path.join(HERE, "guard.sh"),
            "K80_MODPROBE": os.path.join(self.stub, "modprobe"),
            "K80_INSMOD": os.path.join(self.stub, "insmod"),
            "K80_RMMOD": os.path.join(self.stub, "rmmod"),
            "K80_NVMOD": "/nvmod",
            "K80_NVSMI": os.path.join(self.stub, "nvidia-smi"),
            "K80_LSPCI": os.path.join(self.stub, "lspci"),
            "K80_MKNOD": os.path.join(self.stub, "mknod"),
            "K80_DEVDIR": self.tmp,
            "K80_PROC_DEVICES": os.path.join(self.tmp, "devices"),
            "K80_NVPROC": self.nvproc,
            "K80_POWEROFF": os.path.join(self.stub, "poweroff"),
            "K80_CONSOLES": "",
            "K80_KIT_DIR": self.kit,
        })
        env.update(extra or {})
        self.proc = subprocess.Popen([BUSYBOX, "sh", os.path.join(HERE, "kit.sh")],
                                     env=env, start_new_session=True,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if wait:
            self.proc.wait(timeout=timeout)

    def results(self):
        runs = sorted(os.listdir(os.path.join(self.kit, "RESULTS")))
        self.assertEqual(len(runs), 1)
        return os.path.join(self.kit, "RESULTS", runs[0])

    def summary(self):
        with open(os.path.join(self.results(), "SUMMARY.TXT")) as f:
            return dict(line.split(": ", 1) for line in f.read().splitlines())

    def calls(self):
        try:
            with open(os.path.join(self.stub, "calls.log")) as f:
                return f.read().splitlines()
        except FileNotFoundError:
            return []

    def called(self, prefix):
        return [c for c in self.calls() if c.startswith(prefix)]

    def wait_for(self, path, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if os.path.exists(path):
                return True
            time.sleep(0.2)
        return False

    # --- rehearsal: no K80 on PCIe

    def test_rehearsal_ok(self):
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "REHEARSAL-OK", s)
        self.assertEqual(self.called("modprobe"), ["modprobe drm"])
        self.assertEqual(self.called("insmod"), ["insmod /nvmod/nvidia-tesla-470.ko"])
        self.assertTrue(self.called("deviceQuery"))
        self.assertFalse(self.called("mknod"))

    def test_rehearsal_driver_does_not_link(self):
        self._write("insmod.mode", "badsym")
        self.kit_run()
        self.assertEqual(self.summary()["status"], "REHEARSAL-FAILED")

    def test_rehearsal_driver_loads_without_gpu(self):
        self._write("insmod.mode", "ok")
        self.kit_run()
        self.assertEqual(self.summary()["status"], "REHEARSAL-FAILED")
        self.assertIn("rmmod nvidia", self.calls())

    def test_rehearsal_other_nvidia_card_loads_nothing(self):
        self.pci_device("0000:02:00.0", "0x1180")
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "REHEARSAL-OK")
        self.assertEqual(s["nvidia_devices"], "1")
        self.assertFalse(self.called("insmod"))
        self.assertFalse(self.called("nvidia-smi"))
        self.assertFalse(self.called("deviceQuery"))

    def test_rehearsal_powers_off_when_asked(self):
        self.after("poweroff")
        self.kit_run()
        self.assertTrue(os.path.exists(os.path.join(self.stub, "poweroff.done")))

    # --- K80 on PCIe, gate not cleared: nothing may touch the cards

    def assert_nothing_loaded(self):
        self.assertFalse(self.called("modprobe"))
        self.assertFalse(self.called("insmod"))
        self.assertFalse(self.called("mknod"))
        self.assertFalse(self.called("nvidia-smi"))
        self.assertFalse(self.called("deviceQuery"))

    def test_gate_template_is_closed(self):
        self.two_k80_gpus()
        shutil.copy(os.path.join(HERE, "GATE.TXT"), self.kit)
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "GATE-CLOSED")
        self.assertEqual(s["k80_gpus"], "2")
        for key in ("fan_control_verified", "cubix_power_qualified", "temp_limit_c", "power_limit_w"):
            self.assertIn(key, s["detail"])
        self.assert_nothing_loaded()

    def test_no_gate_file_is_closed(self):
        self.two_k80_gpus()
        self.kit_run()
        self.assertEqual(self.summary()["status"], "GATE-CLOSED")
        self.assert_nothing_loaded()

    def test_gate_with_one_line_unset_is_closed(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan).replace("cubix_power_qualified=yes", "cubix_power_qualified=no"))
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "GATE-CLOSED")
        self.assertEqual(s["detail"].split(":", 1)[1].split(), ["cubix_power_qualified"])
        self.assert_nothing_loaded()

    def test_gate_rejects_bad_values(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan).replace("temp_limit_c=80", "temp_limit_c=120")
                  .replace("power_limit_w=120", "power_limit_w=lots")
                  .replace("fan_control_verified=yes", "fan_control_verified=Yes"))
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "GATE-CLOSED")
        self.assertEqual(sorted(s["detail"].split(":", 1)[1].split()),
                         ["fan_control_verified", "power_limit_w", "temp_limit_c"])
        self.assert_nothing_loaded()

    def test_no_kit_partition_is_closed(self):
        self.two_k80_gpus()
        self.kit_run(env={"K80_KIT_DIR": "", "K80_WAIT": "1",
                          "K80_MNT": os.path.join(self.tmp, "mnt")})
        with open(os.path.join(self.run_dir, "results", "SUMMARY.TXT")) as f:
            self.assertIn("status: GATE-CLOSED", f.read())
        self.assert_nothing_loaded()

    # --- gate cleared: the fan controller first, then the driver

    def test_silent_fan_controller_stops_before_the_driver(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan))
        os.mkfifo(self.fan)
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "STOPPED")
        self.assertIn("no OK line", s["detail"])
        self.assert_nothing_loaded()

    def test_missing_fan_port_stops_before_the_driver(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan))
        self.kit_run()
        self.assertEqual(self.summary()["status"], "STOPPED")
        self.assert_nothing_loaded()

    def test_fan_fault_stops_before_the_driver(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan))
        self.fan_port(lines=("FAULT fan 2 tach 0 rpm",))
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "STOPPED")
        self.assertIn("FAULT fan 2", s["detail"])
        self.assert_nothing_loaded()

    def test_full_run_with_crlf_gate(self):
        self.two_k80_gpus()
        self.pci_device("0000:02:00.0", "0x1180")  # a display card the tests must leave out
        self.gate(GATE_OPEN.format(fan=self.fan).replace("=", " = "), crlf=True)
        self._write("insmod.mode", "ok")
        self.fan_port()
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "TESTS-PASSED", s)
        self.assertEqual(self.called("modprobe"), ["modprobe drm"])
        self.assertEqual(self.called("insmod"), ["insmod /nvmod/nvidia-tesla-470.ko",
                                                 "insmod /nvmod/nvidia-tesla-470-uvm.ko"])
        self.assertIn("nvidia-smi -i 0,1 -pl 120", self.calls())
        mknod = self.called("mknod")
        self.assertEqual(len(mknod), 1 + 3 + 2, mknod)  # nvidiactl, nvidia0-2, uvm and uvm-tools
        self.assertIn("CUDA_VISIBLE_DEVICES=GPU-k80a,GPU-k80b", self.calls())
        self.assertEqual(len(self.called("bandwidthTest")), 2)
        with open(os.path.join(self.results(), "guard.csv")) as f:
            self.assertGreater(len(f.read().splitlines()), 1)
        self.assertFalse(os.path.exists(os.path.join(self.stub, "poweroff.done")))

    def test_failed_sample_is_reported(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan))
        self._write("insmod.mode", "ok")
        self._write("sample.rc", "1")
        self.fan_port()
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "TESTS-FAILED")
        self.assertIn("deviceQuery", s["detail"])

    def test_limit_not_below_slowdown_stops(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan).replace("temp_limit_c=80", "temp_limit_c=90"))
        self._write("insmod.mode", "ok")
        self.fan_port()
        self.kit_run()
        s = self.summary()
        self.assertEqual(s["status"], "STOPPED")
        self.assertIn("slowdown", s["detail"])
        self.assertFalse(self.called("nvidia-smi -i 0,1 -pl"))
        self.assertFalse(self.called("deviceQuery"))

    def test_refused_power_cap_stops(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan))
        self._write("insmod.mode", "ok")
        self._write("pl.rc", "4")
        self.fan_port()
        self.kit_run()
        self.assertEqual(self.summary()["status"], "STOPPED")
        self.assertFalse(self.called("deviceQuery"))

    # --- the guard

    def start_long_run(self):
        self.two_k80_gpus()
        self.gate(GATE_OPEN.format(fan=self.fan))
        self._write("insmod.mode", "ok")
        self._write("sample.sleep", "60")

    def assert_tripped(self, words):
        self.assertTrue(self.wait_for(os.path.join(self.stub, "poweroff.done"), 30), self.calls())
        with open(os.path.join(self.results(), "GUARD-TRIP.TXT")) as f:
            self.assertIn(words, f.read())
        self.proc.wait(timeout=20)  # the kit returns once the tests are stopped
        self.assertEqual(self.summary()["status"], "TESTS-STOPPED")

    def test_guard_trips_on_temperature(self):
        self.start_long_run()
        self.fan_port()
        self.kit_run(wait=False)
        self.assertTrue(self.wait_for(os.path.join(self.run_dir, "tests.pgid"), 30))
        self._write("temp", "80")
        self.assert_tripped("GPU 0 at 80 C")

    def test_guard_trips_on_missing_temperature(self):
        self.start_long_run()
        self.fan_port()
        self.kit_run(wait=False)
        self.assertTrue(self.wait_for(os.path.join(self.run_dir, "tests.pgid"), 30))
        self._write("temp", "[N/A]")
        self.assert_tripped("no temperature")

    def test_guard_trips_on_fan_fault(self):
        self.start_long_run()
        self.fan_port(lines=("OK",) * 16 + ("FAULT sensor 1",))
        self.kit_run(wait=False)
        self.assert_tripped("FAULT sensor 1")

    def test_guard_trips_when_fan_controller_goes_silent(self):
        self.start_long_run()
        self.fan_port(stop_after=4)
        self.kit_run(wait=False)
        self.assert_tripped("no OK line from the fan controller")


if __name__ == "__main__":
    unittest.main()
