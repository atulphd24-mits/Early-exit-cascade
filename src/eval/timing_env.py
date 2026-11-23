"""
Run-time environment of timing measurements: CPU model and server load, recorded next to every
latency / throughput number. A timing run is "idle" only if the 1-minute load average stayed below
`idle_load` for its whole duration (sampled by a background thread); otherwise "provisional_shared".
"""

import os
import subprocess
import platform
import threading
import time


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _read(path, default="unknown"):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def physical_cores():
    """Distinct (physical id, core id) pairs in /proc/cpuinfo; falls back to the logical count."""
    pairs, phys = set(), "0"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    pairs.add((phys, line.split(":", 1)[1].strip()))
    except OSError:
        pass
    return len(pairs) or os.cpu_count()


def git_commit():
    """Code version the timings were measured with: `git rev-parse` in a checkout, else the COMMIT file that
    scripts/timing_portable.sh pack writes into a bundle (git archive has no .git)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        out = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return _read(os.path.join(root, "COMMIT"), "unknown")


def machine_columns():
    """What a latency number depends on, so timings from different machines are never mixed silently.
    machine_label comes from EEC_MACHINE (a name the user picks; the hostname is not recorded)."""
    import lightgbm
    import numpy
    try:
        import torch
        torch_v, torch_threads = torch.__version__, torch.get_num_threads()
    except ImportError:
        torch_v, torch_threads = "absent", -1
    mem_kb = next((int(l.split()[1]) for l in _read("/proc/meminfo", "").splitlines() if l.startswith("MemTotal")), 0)
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except AttributeError:
        affinity = []
    return {"machine_label": os.environ.get("EEC_MACHINE", "unspecified"), "git_commit": git_commit(),
            "cpu_model": cpu_model(),
            "n_cpus": os.cpu_count(), "n_physical_cores": physical_cores(),
            "cpu_max_mhz": round(int(_read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "0")) / 1000),
            "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "ram_gb": round(mem_kb / 1048576, 1), "os_kernel": platform.release(),
            "python": platform.python_version(), "lightgbm": lightgbm.__version__, "numpy": numpy.__version__,
            "torch": torch_v, "torch_threads": torch_threads,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
            "cpu_affinity": ",".join(map(str, affinity)) if len(affinity) <= 8 else f"{len(affinity)} cpus"}


class LoadMonitor:
    """Context manager: samples os.getloadavg()[0] every `every_s` seconds while the block runs."""

    def __init__(self, idle_load=1.5, every_s=2.0):
        self.idle_load, self.every = idle_load, every_s
        self.samples, self._stop = [], threading.Event()

    def _run(self):
        while not self._stop.wait(self.every):
            self.samples.append(os.getloadavg()[0])

    def __enter__(self):
        self.start = os.getloadavg()[0]
        self.t0 = time.time()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()
        self.end = os.getloadavg()[0]
        return False

    def columns(self):
        peak = max([self.start, self.end, *self.samples])
        return {**machine_columns(), "load_avg_1min_start": round(self.start, 2), "load_avg_1min_end": round(self.end, 2),
                "load_avg_1min_max": round(peak, 2),
                "timing_status": "idle" if peak < self.idle_load else "provisional_shared",
                "timing_run_s": round(time.time() - self.t0, 1)}


def provisional_columns():
    """For timings measured before load was logged (shared server)."""
    return {**machine_columns(), "load_avg_1min_start": float("nan"),
            "load_avg_1min_end": float("nan"), "load_avg_1min_max": float("nan"),
            "timing_status": "provisional_shared"}
