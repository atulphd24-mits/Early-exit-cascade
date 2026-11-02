"""
Residual teardown fragments: TCP flows with no SYN, no payload in any packet and at most
`max_pkts` packets (a lone late RST / ACK / FIN-ACK of a connection that already closed). The
post-close grace period in pcap_flows attaches most of them to their connection; whatever is
left is counted per family and split (a diagnostic of the grace period) and then excluded, since
a payload-less orphan packet carries no evidence of what it belonged to. Caveat: an ACK scan
would look the same; CIC-IDS2017 has none.
"""

import pandas as pd


def fragment_mask(df, max_pkts=3):
    syn = df["ff_fwd_syn"] + df["ff_bwd_syn"]
    payload = df["ff_fwd_payload_bytes"] + df["ff_bwd_payload_bytes"]
    return (df["proto"] == 6) & (syn == 0) & (payload == 0) & (df["n_pkts"] <= max_pkts)


def fragment_report(df, mask):
    """family x split counts of fragments, with totals and each family's fragment share."""
    split = df["split"].fillna("dropped_embargo")
    counts = pd.crosstab(df.loc[mask, "family"], split[mask], margins=True, margins_name="total")
    share = (mask.groupby(df["family"]).mean()).rename("share_of_family")
    return counts.join(share, how="left")
