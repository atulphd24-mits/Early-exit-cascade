import os

import numpy as np
import pandas as pd

from src.eval.objectives import objective_of, read_results, write_results


def test_classification():
    assert objective_of("detection_rate") == "obj1" and objective_of("far_over_alpha") == "obj1"
    assert objective_of("mcc") == "obj1" and objective_of("false_alarms_per_10k_benign") == "obj1"
    assert objective_of("lat_p99_us") == "obj2" and objective_of("ttd_s") == "obj2"
    assert objective_of("stage1_mean_packets") == "obj2" and objective_of("escalation_rate") == "obj2"
    assert objective_of("throughput_flows_per_s") == "obj2"
    assert objective_of("alert_reduction_ratio") == "shared"
    assert objective_of("method") == "context" and objective_of("n_benign") == "context"


def test_single_objective_table_keeps_its_name(tmp_path):
    df = pd.DataFrame({"method": ["a", "b"], "far": [0.1, 0.2], "detection": [0.9, 0.8]})
    out = write_results(df, str(tmp_path / "t.csv"))
    assert out == [str(tmp_path / "t.csv")]
    back = pd.read_csv(out[0])
    assert (back["objective"] == "obj1").all()
    pd.testing.assert_frame_equal(read_results(str(tmp_path / "t.csv")), df)


def test_mixed_table_splits_and_merges_back(tmp_path):
    df = pd.DataFrame({"method": ["a", "b"], "alpha": [0.01, 0.01], "far": [0.1, 0.2],
                       "ttd_s": [0.5, 0.6], "alert_reduction_ratio": [3.0, 4.0]})
    p = str(tmp_path / "grid.csv")
    out = write_results(df, p)
    assert sorted(os.path.basename(x) for x in out) == ["grid.obj1.csv", "grid.obj2.csv", "grid.shared.csv"]
    assert not os.path.exists(p)
    o1 = pd.read_csv(tmp_path / "grid.obj1.csv")
    assert list(o1.columns) == ["method", "alpha", "far", "objective"] and (o1["objective"] == "obj1").all()
    back = read_results(p)
    pd.testing.assert_frame_equal(back[df.columns], df)
    # rewriting removes stale parts
    write_results(df[["method", "alpha", "far"]], p)
    assert os.path.exists(p) and not os.path.exists(tmp_path / "grid.obj2.csv")


def test_row_metric_file_tags_rows(tmp_path):
    s = pd.Series({"far": 0.001, "stage1_event_mean_us": 172.0, "flows": 10}).rename("value").to_frame()
    p = str(tmp_path / "m5" / "replay_timing.csv")
    write_results(s, p, index=True, index_label="metric")
    back = pd.read_csv(p).set_index("metric")
    assert back.loc["far", "objective"] == "obj1"
    assert back.loc["stage1_event_mean_us", "objective"] == "obj2"
    assert back.loc["flows", "objective"] == "shared"


def test_index_round_trip(tmp_path):
    df = pd.DataFrame({"detection": [0.9, 0.5], "escalated": [0.0, 0.1]}, index=pd.Index(["A", "B"]))
    p = str(tmp_path / "per_family.csv")
    write_results(df, p, index=True, index_label="family")
    back = read_results(p, index_col="family")
    assert np.allclose(back.loc["B", "escalated"], 0.1) and list(back.index) == ["A", "B"]
