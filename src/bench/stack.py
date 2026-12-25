"""Start and stop the processes a study needs, and sample their CPU and memory."""

from __future__ import annotations

import contextlib
import os
import platform
import resource
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def raise_fd_limit(n: int = 10240) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(n, hard) if hard != resource.RLIM_INFINITY else n
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


def wait_http(url: str, timeout: float = 60.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    raise RuntimeError(f"{url} did not come up")


class Stack:
    """A set of child processes (mocks, gateway) started for one run."""

    def __init__(self, logdir: Path) -> None:
        self.logdir = logdir
        logdir.mkdir(parents=True, exist_ok=True)
        self.procs: dict[str, subprocess.Popen] = {}
        self.assert_ports_free()

    @staticmethod
    def assert_ports_free(ports=(8080, 9001, 9002, 6390)) -> None:
        """Refuse to start if something from an earlier run still listens."""
        import socket

        for port in ports:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    raise RuntimeError(f"port {port} is busy: stale process from an earlier run?")

    def start(self, name: str, args: list[str], health: str | None = None) -> subprocess.Popen:
        log = open(self.logdir / f"{name}.log", "wb")  # noqa: SIM115
        p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        self.procs[name] = p
        if health:
            wait_http(health)
        return p

    def mock(self, name: str, port: int, profile: str, workers: int = 1,
             ledger_dir: Path | None = None, extra: list[str] | None = None) -> None:
        args = [PY, "-m", "mockllm.server", "--port", str(port), "--name", name,
                "--profile", profile, "--workers", str(workers)]
        if ledger_dir:
            args += ["--ledger-dir", str(ledger_dir)]
        self.start(name, args + (extra or []), f"http://127.0.0.1:{port}/healthz")

    def gateway(self, config: Path, port: int = 8080, workers: int = 1) -> None:
        self.start("gateway", [PY, "-m", "gateway", "--config", str(config), "--port", str(port),
                               "--workers", str(workers)],
                   f"http://127.0.0.1:{port}/healthz")
        if workers > 1:
            time.sleep(2.0)  # let every worker finish start-up, not just the first

    def redis(self, port: int = 6390, maxmemory: str = "1gb",
              policy: str = "allkeys-lru") -> str:
        """A fresh, empty Redis for one run: no persistence, LRU eviction."""
        import shutil

        exe = shutil.which("redis-server")
        if not exe:
            raise RuntimeError("redis-server not found (brew install redis)")
        d = self.logdir / "redis-data"
        d.mkdir(parents=True, exist_ok=True)
        self.start("redis", [exe, "--port", str(port), "--bind", "127.0.0.1", "--save", "",
                             "--appendonly", "no", "--maxmemory", maxmemory,
                             "--maxmemory-policy", policy, "--dir", str(d)])
        import socket

        for _ in range(100):
            with socket.socket() as sk:
                if sk.connect_ex(("127.0.0.1", port)) == 0:
                    return f"redis://127.0.0.1:{port}/0"
            time.sleep(0.05)
        raise RuntimeError("redis did not start")

    def pids(self, name: str) -> list[int]:
        p = self.procs.get(name)
        if not p:
            return []
        try:
            pp = psutil.Process(p.pid)
            return [p.pid] + [c.pid for c in pp.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []

    def stop(self) -> None:
        for p in self.procs.values():
            with contextlib.suppress(Exception):
                for c in psutil.Process(p.pid).children(recursive=True):
                    c.terminate()
            p.terminate()
        for p in self.procs.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        self.procs.clear()


class Sampler(threading.Thread):
    """Samples CPU% and RSS for groups of processes once per second."""

    def __init__(self, groups: dict[str, callable], interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.groups = groups
        self.interval = interval
        self.samples: list[dict] = []
        self._halt = threading.Event()
        self._procs: dict[int, psutil.Process] = {}

    def _proc(self, pid: int) -> psutil.Process | None:
        p = self._procs.get(pid)
        if p is None:
            try:
                p = psutil.Process(pid)
                p.cpu_percent(None)
                self._procs[pid] = p
                return None  # first reading is meaningless
            except psutil.NoSuchProcess:
                return None
        return p

    def run(self) -> None:
        psutil.cpu_percent(None)
        while not self._halt.wait(self.interval):
            row: dict = {"t": time.time(), "system_cpu_pct": psutil.cpu_percent(None),
                         "load1": os.getloadavg()[0],
                         "mem_available_mb": psutil.virtual_memory().available / 2**20}
            ours = 0.0
            for g, fn in self.groups.items():
                cpu = rss = top = 0.0
                for pid in fn():
                    p = self._proc(pid)
                    if p is None:
                        continue
                    try:
                        c = p.cpu_percent(None)
                        cpu += c
                        top = max(top, c)
                        rss += p.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                row[f"{g}_cpu_pct"] = cpu
                row[f"{g}_max_proc_cpu_pct"] = top  # busiest single process in the group
                row[f"{g}_rss_mb"] = rss / 2**20
                ours += cpu
            # Everything else on the machine during the run (other agents' builds etc.).
            row["other_cpu_pct_est"] = max(0.0, row["system_cpu_pct"] * psutil.cpu_count() - ours)
            self.samples.append(row)

    def stop(self) -> list[dict]:
        self._halt.set()
        self.join(timeout=5)
        return self.samples


def cpu_probe() -> float:
    """Seconds for a fixed single-thread loop (5M additions). Rises when the CPU is
    throttled or the machine is overloaded; about 0.15 s on this M2 Pro when lightly loaded."""
    t = time.perf_counter()
    s = 0
    for i in range(5_000_000):
        s += i
    return round(time.perf_counter() - t, 3)


def contention_snapshot(exclude: set[int], top: int = 8) -> dict:
    """CPU use by processes that are not part of the benchmark, over one second."""
    procs = []
    for p in psutil.process_iter(["pid", "name"]):
        if p.pid in exclude:
            continue
        with contextlib.suppress(Exception):
            p.cpu_percent(None)
            procs.append(p)
    time.sleep(1.0)
    rows = []
    for p in procs:
        with contextlib.suppress(Exception):
            rows.append((p.cpu_percent(None), p.info["name"]))
    rows.sort(reverse=True)
    return {"other_cpu_pct_total": round(sum(r[0] for r in rows), 1),
            "cpu_probe_s": cpu_probe(),
            "top": [{"name": n, "cpu_pct": round(c, 1)} for c, n in rows[:top]],
            "load_avg": os.getloadavg(), "logical_cpus": psutil.cpu_count()}


def power_source() -> dict:
    """macOS power state: AC or battery, charge, and Low Power Mode."""
    out = {}
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True,
                              timeout=5).stdout
        out["source"] = "AC" if "AC Power" in batt else ("battery" if "Battery Power" in batt
                                                         else "unknown")
        import re

        m = re.search(r"(\d+)%", batt)
        out["charge_pct"] = int(m.group(1)) if m else None
        lp = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"lowpowermode\s+(\d)", lp)
        out["low_power_mode"] = int(m.group(1)) if m else None
    except Exception:  # noqa: BLE001
        out["source"] = "unknown"
    return out


def require_ac() -> dict:
    """Load tests must not run on battery: a draining battery made one round unreliable."""
    p = power_source()
    if p.get("source") == "battery":
        raise RuntimeError(f"on battery power ({p}); plug in before running load tests")
    return p


def machine_info() -> dict:
    def sh(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    return {
        "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "perf_cores": sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "eff_cores": sh(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "mem_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "python": platform.python_version(),
        "fd_limit": resource.getrlimit(resource.RLIMIT_NOFILE),
        "power": power_source(),
    }
