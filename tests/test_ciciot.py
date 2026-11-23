import numpy as np

from src.data.ciciot import GATEWAY_MAC, label_rule_b

ATT, VIC, DEV = "dc:a6:32:dc:27:d5", "dc:a6:32:c9:e6:f4", "9c:8e:cd:1d:ab:9f"
MCAST, OTHER = "01:00:5e:00:00:fb", "ac:17:02:05:34:27"


def test_rule_b_flood_class():
    src = [ATT, DEV, ATT, ATT, OTHER, VIC]
    dst = [DEV, ATT, GATEWAY_MAC, MCAST, DEV, ATT]
    got = label_rule_b("DDoS-SYN_Flood", src, dst)
    assert list(got) == ["attack", "attack", "excluded", "excluded", "benign", "attack"]


def test_rule_b_web_class_needs_listed_victim():
    got = label_rule_b("CommandInjection", [ATT, ATT, VIC, OTHER], [VIC, DEV, ATT, VIC])
    assert list(got) == ["attack", "excluded", "attack", "benign"]


def test_benign_folder_is_benign():
    assert (label_rule_b("Benign_Final", [ATT], [VIC]) == np.array(["benign"])).all()
