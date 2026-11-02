"""
Run-time environment of timing measurements: CPU model and server load, recorded next to every
latency / throughput number. A timing run is "idle" only if the 1-minute load average stayed below
`idle_load` for its whole duration (sampled by a background thread); otherwise "provisional_shared".
"""

import os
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
        return {"cpu_model": cpu_model(), "n_cpus": os.cpu_count(),
                "load_avg_1min_start": round(self.start, 2), "load_avg_1min_end": round(self.end, 2),
                "load_avg_1min_max": round(peak, 2),
                "timing_status": "idle" if peak < self.idle_load else "provisional_shared",
                "timing_run_s": round(time.time() - self.t0, 1)}


def provisional_columns():
    """For timings measured before load was logged (shared server)."""
    return {"cpu_model": cpu_model(), "n_cpus": os.cpu_count(), "load_avg_1min_start": float("nan"),
            "load_avg_1min_end": float("nan"), "load_avg_1min_max": float("nan"),
            "timing_status": "provisional_shared"}
