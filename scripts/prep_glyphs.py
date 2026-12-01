"""The standard strokes of Chinese characters, in the same frame as the handwriting, for use as a condition.

The stroke centre lines of Make Me a Hanzi (graphics.txt, standard stroke order) become one "word" per character.
Frame, as in prep_casia.py: y down, the median character is --height tall, a character's ink box has its left edge at
x = 0 and its middle at y = -height / 2.

usage: prep_glyphs.py OUT.hand.parquet graphics.txt LABELS.hand.parquet [...] [--height 0.22]
The characters kept are the labels of the LABELS files; those of the first one set the scale.
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pengpt"))
from strokes import save_strokes

SPACING = 0.01


def resample(s, step):
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    t = np.linspace(0, L[-1], max(2, int(round(L[-1] / step)) + 1))
    return np.c_[np.interp(t, L, s[:, 0]), np.interp(t, L, s[:, 1])]


def skeletons(graphics, chars, height, common):
    raw = {}
    for line in open(graphics, encoding="utf-8"):
        d = json.loads(line)
        if d["character"] in chars and d["medians"]:
            raw[d["character"]] = [np.array(m, float) * [1, -1] + [0, 900] for m in d["medians"]]
    k = height / np.median([np.ptp(np.concatenate(raw[c])[:, 1]) for c in common if c in raw])
    records = []
    for c in sorted(raw):
        p = np.concatenate(raw[c])
        lo, hi = p.min(0), p.max(0)
        origin = np.array([lo[0], (lo[1] + hi[1]) / 2 + height / (2 * k)])
        strokes = [resample((s - origin) * k, SPACING) for s in raw[c] if len(s) > 1]
        records.append({"id": f"kai/{c}", "label": c, "writer": "kai", "strokes": strokes})
    return records


if __name__ == "__main__":
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("graphics"); ap.add_argument("labels", nargs="+")
    ap.add_argument("--height", type=float, default=0.22)
    a = ap.parse_args()
    labels = lambda p: set(pq.read_table(p, columns=["label"])["label"].to_pylist())
    chars = {c for p in a.labels for c in labels(p) if len(c) == 1 and "一" <= c <= "鿿"}
    common = sorted(labels(a.labels[0]) & chars)
    records = skeletons(a.graphics, chars, a.height, common)
    save_strokes(records, a.out, unit=1e-3)
    print(f"{a.out}: {len(records):,} of {len(chars):,} characters, {np.mean([len(r['strokes']) for r in records]):.1f} strokes each")
