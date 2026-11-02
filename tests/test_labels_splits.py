import numpy as np
import pandas as pd

from src.data.labels import binarize, join_labels
from src.data.splits import SPLITS, day_order, within_day_blocks

US = 1_000_000
DAY = pd.Timestamp("2017-07-04 12:00").value // 1000  # us


def _flows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    ts = np.sort(DAY + rng.integers(0, 8 * 3600 * US, n))
    return pd.DataFrame({"src_ip": "10.0.0.1", "src_port": np.arange(n) + 1000, "dst_ip": "10.0.0.2",
                         "dst_port": 80, "proto": 6, "first_ts_us": ts})


def test_join_finds_clock_offset_and_ignores_direction():
    flows = _flows()
    # label table in local time (UTC-3), endpoints reversed, small jitter
    lab = pd.DataFrame({"src_ip": "10.0.0.2", "src_port": 80, "dst_ip": "10.0.0.1",
                        "dst_port": flows["src_port"], "proto": 6,
                        "ts_us": flows["first_ts_us"] - 3 * 3600 * US + 500,
                        "label": np.where(np.arange(len(flows)) % 10 == 0, "DoS Hulk", "BENIGN"),
                        "attempted": False})
    out, rep = join_labels(flows, lab.iloc[:-5], tol_s=1.0)
    assert rep["offset_hours"] == -3  # labels in local time = UTC - 3 h
    assert np.isclose(rep["match_rate"], (len(flows) - 5) / len(flows))
    assert (out["label"].iloc[:-5].values == lab["label"].iloc[:-5].values).all()
    y = binarize(out)
    assert len(y) == len(flows) - 5 and y["y"].sum() == (lab["label"].iloc[:-5] != "BENIGN").sum()


def _labelled_day(seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(DAY + rng.integers(0, 8 * 3600 * US, 5000))
    fam = np.full(len(t), "BENIGN", dtype=object)
    att1 = (t > DAY + 1 * 3600 * US) & (t < DAY + 2 * 3600 * US) & (rng.random(len(t)) < 0.5)
    att2 = (t > DAY + 5 * 3600 * US) & (t < DAY + 5.3 * 3600 * US) & (rng.random(len(t)) < 0.5)
    fam[att1], fam[att2] = "DoS", "PortScan"
    return t, fam, (fam != "BENIGN").astype(int)


FR = {"train": 0.6, "val": 0.1, "calib": 0.1, "test": 0.2}


def test_within_day_blocks_time_ordered_and_covering():
    t, fam, y = _labelled_day()
    split = within_day_blocks(t, fam, y, FR, embargo_s=60)
    for f in ("DoS", "PortScan"):
        m = fam == f
        got = {s: (split[m] == s).sum() for s in SPLITS}
        assert all(v > 0 for v in got.values()), (f, got)
        # within the episode, every train flow precedes every val flow, ... precedes test
        last = -np.inf
        for s in SPLITS:
            ts = t[m & (split == s)]
            assert ts.min() > last
            last = ts.max()
    kept = split != None  # noqa: E711
    assert 0.9 < kept.mean() <= 1.0
    att = y == 1
    test_frac = (split[att] == "test").sum() / kept[att].sum()
    assert 0.15 < test_frac < 0.25


def test_embargo_drops_flows_after_boundaries():
    t, fam, y = _labelled_day()
    assert (within_day_blocks(t, fam, y, FR, embargo_s=0) != None).all()  # noqa: E711
    assert (within_day_blocks(t, fam, y, FR, embargo_s=120) == None).any()  # noqa: E711


def test_day_order():
    t = np.array([DAY, DAY + 3600 * US, DAY + 24 * 3600 * US, DAY + 25 * 3600 * US])
    split = day_order(t, {"2017-07-04": [["train", 1.0]],
                          "2017-07-05": [["calib", 0.5], ["test", 0.5]]})
    assert list(split) == ["train", "train", "calib", "test"]


def test_unmatched_flow_inherits_unambiguous_key_label():
    t0 = DAY
    flows = pd.DataFrame({"src_ip": "10.0.0.1", "src_port": [1, 1, 2, 2, 2], "dst_ip": "10.0.0.2",
                          "dst_port": 53, "proto": 17,
                          "first_ts_us": [t0, t0 + 600 * US, t0, t0 + 10 * US * 60, t0 + 1200 * US]})
    lab = pd.DataFrame({"src_ip": "10.0.0.1", "src_port": [1, 2, 2], "dst_ip": "10.0.0.2", "dst_port": 53,
                        "proto": 17, "ts_us": [t0, t0, t0 + 600 * US],
                        "label": ["BENIGN", "BENIGN", "DoS"], "attempted": False})
    out, rep = join_labels(flows, lab, tol_s=1.0, offsets_h=[0])
    assert out["label"].iloc[1] == "BENIGN"          # key 1 is all-benign -> inherited
    assert pd.isna(out["label"].iloc[4])             # key 2 has two labels -> stays unlabelled
    assert rep["n_inherited_by_key"] == 1
    out, _ = join_labels(flows, lab, tol_s=1.0, offsets_h=[0], inherit_by_key=False)
    assert pd.isna(out["label"].iloc[1])


def test_overlapping_sparse_family_does_not_swallow_dense_ones():
    """Friday pattern: a low-rate family over the whole afternoon overlapping two dense bursts."""
    rng = np.random.default_rng(3)
    H = 3600 * US
    benign = DAY + rng.integers(0, 8 * H, 20000)
    bot = DAY + np.sort(rng.integers(0, 7 * H, 3000))          # sparse, all day
    scan = DAY + 2 * H + rng.integers(0, int(0.6 * H), 15000)  # dense burst
    ddos = DAY + 3 * H + rng.integers(0, int(0.3 * H), 9000)   # dense burst
    t = np.r_[benign, bot, scan, ddos]
    fam = np.array(["BENIGN"] * len(benign) + ["Bot"] * len(bot) + ["Scan"] * len(scan) + ["DDoS"] * len(ddos),
                   dtype=object)
    y = (fam != "BENIGN").astype(int)
    split = within_day_blocks(t, fam, y, FR, embargo_s=60, episode_gap_s=600)
    for f in ("Bot", "Scan", "DDoS", "BENIGN"):
        m = fam == f
        share = {s: (split[m] == s).mean() for s in SPLITS}
        assert all(v > 0.03 for v in share.values()), (f, share)
        assert 0.12 < share["test"] < 0.25, (f, share)
    assert (split == None).mean() < 0.05  # noqa: E711


def test_no_inheritance_outside_label_coverage():
    t0 = DAY
    flows = pd.DataFrame({"src_ip": "10.0.0.1", "src_port": 1, "dst_ip": "10.0.0.2", "dst_port": 53,
                          "proto": 17, "first_ts_us": [t0, t0 + 300 * US, t0 + 5 * 3600 * US]})
    lab = pd.DataFrame({"src_ip": "10.0.0.1", "src_port": [1], "dst_ip": "10.0.0.2", "dst_port": 53,
                        "proto": 17, "ts_us": [t0], "label": ["BENIGN"], "attempted": False})
    out, rep = join_labels(flows, lab, tol_s=1.0, offsets_h=[0])
    assert out["label"].iloc[1] == "BENIGN"     # same 10-min bin as a label row -> inherits
    assert pd.isna(out["label"].iloc[2])        # 5 h later, no label rows there -> stays NaN
    assert rep["n_outside_label_coverage"] == 1


def test_config_name_is_the_experiment_not_the_parent():
    from src.config import load_config
    cfg = load_config("configs/cic2017_main.yaml")
    assert cfg["name"] == "cic2017_main" and cfg["flows"]["k_max"] == 20


def test_ambiguous_mask_only_benign_attacker_flows_inside_attack_windows():
    from src.data.ambiguous import ambiguous_mask
    t = DAY + np.array([0, 100, 200, 300, 400, 5000]) * US
    df = pd.DataFrame({"first_ts_us": t,
                       "src_ip": ["1.1.1.1", "9.9.9.9", "10.0.0.5", "10.0.0.5", "10.0.0.6", "10.0.0.5"],
                       "dst_ip": ["10.0.0.9", "10.0.0.9", "9.9.9.9", "8.8.8.8", "9.9.9.9", "9.9.9.9"],
                       "y": [1, 1, 0, 0, 1, 0], "family": ["SSH", "SSH", "BENIGN", "BENIGN", "SSH", "BENIGN"]})
    m = ambiguous_mask(df, ["9.9.9.9"], episode_gap_s=600)
    # row 2: benign, touches attacker, inside the SSH episode (0..400 s) -> ambiguous
    # row 3: benign but not the attacker; row 4: attack; row 5: benign+attacker but 4600 s after the episode
    assert list(m) == [False, False, True, False, False, False]
