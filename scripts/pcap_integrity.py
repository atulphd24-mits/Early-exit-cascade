"""
PCAP integrity check: walk every record header from the start of each file and report where the record chain
ends. "ok" = the last record ends exactly at EOF; otherwise the status says how it broke and bytes_after_chain is
how much of the file is past the last complete record (a few bytes = only the final packet is cut, harmless;
> 64 KiB = badly truncated, see src/data/ciciot.BAD_TRUNCATION_BYTES).

  python -I scripts/pcap_integrity.py <pcap_root> <out.json> [workers] [file_list.txt]

Files are <pcap_root>/<class>/*.pcap, or only the paths listed in file_list.txt (one per line). Reads headers
only, but on a buffered / network file system that still streams every byte; results already in out.json are
kept and not re-checked.
"""

import glob
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

MAGIC_LE = (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1")
MAGIC_ALL = MAGIC_LE + (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d")
MAX_SNAP = 262144


def walk(path):
    size, n, pos = os.path.getsize(path), 0, 24
    out = {"path": path, "size": size}
    with open(path, "rb", buffering=1 << 20) as f:
        h = f.read(24)
        if len(h) < 24 or h[:4] not in MAGIC_ALL:
            return {**out, "status": "bad header", "packets": 0, "bytes_after_chain": size}
        fmt = "<IIII" if h[:4] in MAGIC_LE else ">IIII"
        while True:
            r = f.read(16)
            if not r:
                return {**out, "status": "ok", "packets": n, "bytes_after_chain": 0}
            if len(r) < 16:
                return {**out, "status": "truncated record header", "packets": n, "bytes_after_chain": size - pos}
            _, _, incl, orig = struct.unpack(fmt, r)
            if incl > MAX_SNAP or incl > orig:
                return {**out, "status": f"corrupt record at byte {pos}", "packets": n,
                        "bytes_after_chain": size - pos}
            if pos + 16 + incl > size:
                return {**out, "status": "truncated last packet", "packets": n, "bytes_after_chain": size - pos}
            f.seek(incl, 1)
            pos += 16 + incl
            n += 1


def main(root, out, workers=8, file_list=None):
    files = ([ln.strip() for ln in open(file_list) if ln.strip()] if file_list
             else sorted(glob.glob(os.path.join(root, "*", "*.pcap"))))
    done = {r["path"]: r for r in json.load(open(out))} if os.path.exists(out) else {}
    todo = [f for f in files if f not in done]
    print(f"checking {len(todo)} file(s), {len(files) - len(todo)} already done", flush=True)
    with ProcessPoolExecutor(int(workers)) as ex:
        for r in ex.map(walk, todo, chunksize=1):
            done[r["path"]] = r
            json.dump(sorted(done.values(), key=lambda x: x["path"]), open(out + ".tmp", "w"), indent=1)
            os.replace(out + ".tmp", out)
            print(f"  {os.path.relpath(r['path'], root)}: {r['status']}", flush=True)
    res = [done[f] for f in files]
    bad = [r for r in res if r["status"] != "ok"]
    print(f"files {len(res)}, packets {sum(r['packets'] for r in res):,}, ok {len(res) - len(bad)}")
    for r in bad:
        print(f"  {os.path.relpath(r['path'], root)}: {r['status']}, {r['packets']:,} packets, "
              f"{r['bytes_after_chain']:,} bytes after the last complete record")


if __name__ == "__main__":
    main(*sys.argv[1:])
