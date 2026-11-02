import time

from src.eval.timing_env import LoadMonitor, cpu_model, provisional_columns


def test_load_monitor_columns():
    with LoadMonitor(idle_load=1e9, every_s=0.05) as m:
        time.sleep(0.2)
    c = m.columns()
    assert c["timing_status"] == "idle" and c["n_cpus"] >= 1 and c["load_avg_1min_max"] >= 0
    assert isinstance(cpu_model(), str)
    with LoadMonitor(idle_load=-1, every_s=0.05) as m2:
        time.sleep(0.1)
    assert m2.columns()["timing_status"] == "provisional_shared"
    assert provisional_columns()["timing_status"] == "provisional_shared"
