"""CASIA-OLHWDB1.x isolated characters (Pot*.zip) -> a PenGPT .hand.parquet.

Each character is one "word": label = the character, writer = the .pot file's number.
Frame: y down, every writer scaled so that their median Chinese character is --height tall, each character's ink box
centred on y = -height / 2 with its left edge at x = 0, points about 0.01 apart.

usage: prep_casia.py OUT.hand.parquet Pot1.1Train.zip [Pot1.1Test.zip ...] [--height 0.22]
"""
import argparse, os, struct, sys, zipfile
from multiprocessing import Pool

import numpy as np

sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pengpt"))
from strokes import save_strokes

SPACING = 0.01


def is_cjk(c):
    return len(c) == 1 and "一" <= c <= "鿿"


def read_pot(raw):
    pos, out = 0, []
    while pos + 8 <= len(raw):
        size, = struct.unpack_from("<H", raw, pos)
        tag = raw[pos + 2:pos + 6]
        code = bytes(b for b in (tag[1], tag[0]) if b)
        pts = np.frombuffer(raw, dtype="<i2", count=(size - 8) // 2, offset=pos + 8).reshape(-1, 2)
        pos += size
        try:
            char = code.decode("gbk")
        except UnicodeDecodeError:
            continue
        ends = np.flatnonzero(pts[:, 0] == -1)
        strokes = [pts[a:b].astype(float) for a, b in zip(np.r_[0, ends[:-1] + 1], ends) if b > a]
        if strokes:
            out.append((char, strokes))
    return out


def resample(s, step):
    s = s[np.r_[True, (np.diff(s, axis=0) != 0).any(1)]]
    if len(s) < 2:
        return s
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    t = np.linspace(0, L[-1], max(2, int(round(L[-1] / step)) + 1))
    return np.c_[np.interp(t, L, s[:, 0]), np.interp(t, L, s[:, 1])]


def one_writer(job):
    path, name, height = job
    samples = read_pot(zipfile.ZipFile(path).read(name))
    writer = "c" + name.split("/")[-1].split(".")[0]
    tall = [np.ptp(np.concatenate(s)[:, 1]) for c, s in samples if is_cjk(c)]
    if len(tall) < 100:
        return []
    k, records = height / np.median(tall), []
    for i, (char, strokes) in enumerate(samples):
        if not is_cjk(char):
            continue
        p = np.concatenate(strokes)
        lo, hi = p.min(0), p.max(0)
        if (hi - lo).max() * k > 4 * height:
            continue
        origin = np.array([lo[0], (lo[1] + hi[1]) / 2 + height / (2 * k)])
        records.append({"id": f"{writer}/{i}", "label": char, "writer": writer,
                        "strokes": [resample((s - origin) * k, SPACING) for s in strokes]})
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--height", type=float, default=0.22)
    a = ap.parse_args()
    jobs = [(z, n, a.height) for z in a.zips for n in sorted(zipfile.ZipFile(z).namelist()) if n.endswith(".pot")]
    with Pool(min(32, os.cpu_count())) as pool:
        records = [r for rs in pool.imap(one_writer, jobs) for r in rs]
    print(f"{len(records):,} characters, {len({r['writer'] for r in records})} writers, {len({r['label'] for r in records})} classes")
    save_strokes(records, a.out, unit=1e-3)
    print(a.out)
