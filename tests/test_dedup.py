import numpy as np

from src.correlation.dedup import StreamingCorrelator, correlate, incident_stats

S = 1_000_000


def test_session_window_and_keys():
    t = np.array([0, 5, 30, 31, 200, 0, 2]) * S
    k = np.array(["a", "a", "a", "a", "a", "b", "b"])
    inc = correlate(t, k, 10 * S)
    # a: 0,5 together; 30,31 together (gap 25 > 10); 200 alone. b: 0,2 together
    assert len(set(inc)) == 4
    assert inc[0] == inc[1] and inc[2] == inc[3] and inc[1] != inc[2] and inc[4] not in (inc[0], inc[2])
    assert inc[5] == inc[6] and inc[5] not in inc[:5]
    assert len(set(correlate(t, k, 0))) == 7             # window 0: no correlation


def test_sliding_window_chains_alerts():
    t = np.arange(0, 100, 8) * S                          # every 8 s for 100 s
    assert len(set(correlate(t, ["x"] * len(t), 10 * S))) == 1   # each gap < 10 s -> one incident


def test_streaming_matches_batch():
    rng = np.random.default_rng(0)
    t = np.sort(rng.integers(0, 3600 * S, 2000))
    k = rng.choice(["a", "b", "c", "d"], 2000)
    batch = correlate(t, k, 60 * S)
    sc = StreamingCorrelator(60 * S)
    stream = np.array([sc.add(ti, ki) for ti, ki in zip(t, k)])
    # same partition of alerts into incidents (ids may be numbered differently)
    pairs = set(zip(batch, stream))
    assert len(pairs) == len(set(batch)) == len(set(stream))


def test_incident_stats():
    inc = np.array([0, 0, 1, 2, 2])
    att = np.array([1, 1, 0, 1, 0], bool)
    st = incident_stats(inc, att, episode=np.array([0, 0, -1, 1, -1]))
    assert st["n_alerts"] == 5 and st["n_incidents"] == 3
    assert np.isclose(st["alert_reduction_ratio"], 1 - 3 / 5)
    assert st["n_false_incidents"] == 1 and st["n_attack_incidents"] == 2 and st["n_mixed_incidents"] == 1
    assert st["incidents_per_episode_median"] == 1


def test_window_zero_never_merges_equal_timestamps():
    t = np.zeros(5, dtype=np.int64)
    assert len(set(correlate(t, ["a"] * 5, 0))) == 5
    sc = StreamingCorrelator(0)
    assert len({sc.add(0, "a") for _ in range(5)}) == 5


def test_incident_purity_and_type_accuracy():
    from src.correlation.dedup import incident_labels
    inc = np.array([0, 0, 0, 1, 1, 2])
    att = np.array([1, 1, 1, 1, 1, 0], bool)
    true = np.array(["DoS", "DoS", "Scan", "Bot", "Bot", "Benign"], dtype=object)
    pred = np.array(["DoS", "DoS", "DoS", "Scan", "Bot", "DoS"], dtype=object)
    st = incident_stats(inc, att, true_type=true, pred_type=pred)
    assert np.isclose(st["incident_purity"], 0.5)          # incident 0 mixes DoS + Scan; incident 1 is pure
    assert np.isclose(st["incident_type_accuracy"], 0.5)   # inc 0: DoS==DoS; inc 1: majority pred tie Scan/Bot
    assert list(incident_labels(inc, pred)[:3]) == ["DoS"] * 3
