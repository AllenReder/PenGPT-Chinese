"""Scores a checkpoint the way the literature does: writers of ICDAR 2013 (never trained on), SDT's evaluators.

For each of the 60 writers the model is shown 3 of their real characters (in the stroke sequence, as a prefix) and asked
for 60 characters it was trained on and 30 it never saw (splits/unseen500.txt). The targets and references are fixed in
splits/eval_manifest.json, so every model gets the same ones. Scores, per condition and per subset:
  content  SDT's recogniser reads the character         style  SDT's writer classifier names the writer from 15 characters
  dtw      distance to the writer's own real character  (see sdt_metrics.py for how each is computed)
Real ink and real ink after the tokenizer round trip are scored on the same targets as reference rows.

A model is asked in every way it was trained for: by "text" (the character's id), by "shape" (its printed shape), by both.

usage: eval.py CHECKPOINT OUT_PREFIX [--rescore] [--refs 1,3,7,15] [--only shape,text]
Writes OUT_PREFIX.json and OUT_PREFIX.tokens.pkl; --rescore scores the saved tokens again without generating.
--refs asks for other numbers of reference characters (the manifest holds 15 per writer; the first 3 are the default ones);
a model can take at most max_words - 1 of them.
"""
import argparse, json, os, pickle
from multiprocessing import Pool

import numpy as np
import torch

import sdt_metrics as M
from sdt_metrics import DEVICE, ROOT, WORKERS

DATA, POT = f"{ROOT}/data/icdar13.hand.parquet", f"{ROOT}/data/raw/competition_POT.zip"
MANIFEST, HELD_OUT = f"{ROOT}/splits/eval_manifest.json", f"{ROOT}/splits/unseen500.txt"
REFS, MORE_REFS, SEEN, UNSEEN, GEN_EPS, B = 3, 12, 60, 30, 3.0, 128


def _dtw(pair):
    return M.dtw(*pair)


class Bench:
    """The fixed test: who writes what, their real ink, and the three scores."""

    def __init__(self):
        from strokes import StrokeFile
        self.file = f = StrokeFile(DATA)
        self.labels = np.array([f.tables["label"][j] for j in f.cols["label"]])
        self.writers = np.array([f.tables["writer"][j] for j in f.cols["writer"]])
        self.ids = [f.meta(i)["id"] for i in range(len(self.labels))]
        cal = json.load(open(M.CALIBRATION, encoding="utf-8"))
        self.units, self.order = cal["tablet_units_per_frame_unit"], cal["writers"]
        self.plan = self.manifest()
        self.refs = {w: self.plan[w]["refs"] + self.plan[w]["more_refs"] for w in self.order}
        self.both = {w: self.plan[w]["seen"] + self.plan[w]["unseen"] for w in self.order}
        self.cut = {"seen": slice(0, SEEN), "unseen": slice(SEEN, None)}
        self.real = M.load_real(POT)
        self.content, self.style = M.Content(), M.Style()

    def manifest(self):
        """Rows of DATA for every writer: 3 references, 60 targets seen in training, 30 never seen, 12 more references."""
        if os.path.exists(MANIFEST):
            return json.load(open(MANIFEST, encoding="utf-8"))
        held_out = set(open(HELD_OUT, encoding="utf-8").read().split())
        plan = {}
        for k, w in enumerate(self.order):
            first = {}
            for i in np.flatnonzero(self.writers == "c" + w):
                first.setdefault(self.labels[i], int(i))
            old, new = sorted(c for c in first if c not in held_out), sorted(c for c in first if c in held_out)
            rng = np.random.default_rng([0, k])
            picked = rng.choice(old, REFS + SEEN, replace=False)
            unseen = rng.choice(new, UNSEEN, replace=False)
            more = np.random.default_rng([2, k]).choice(sorted(set(old) - set(picked)), MORE_REFS, replace=False)
            plan[w] = {"refs": [first[c] for c in picked[:REFS]], "seen": [first[c] for c in picked[REFS:]],
                       "unseen": [first[c] for c in unseen], "more_refs": [first[c] for c in more]}
        json.dump(plan, open(MANIFEST, "w", encoding="utf-8"))
        return plan

    def truth(self, i):
        """The writer's real character, straight from the POT file, as SDT would see it."""
        w, k = self.ids[i].split("/")
        return self.real[w[1:]][int(k)][1]

    def score(self, seqs_by_writer, subset, pool):
        """seqs_by_writer: for each writer, one sequence (or None) per target of that subset, in manifest order."""
        rows = [i for w in self.order for i in self.both[w][self.cut[subset]]]
        seqs = [s for w in self.order for s in seqs_by_writer[w]]
        ok = [k for k, s in enumerate(seqs) if s is not None and len(s) >= 2]
        read = self.content.read([seqs[k] for k in ok])
        right = sum(a == self.labels[rows[k]] for a, k in zip(read, ok))
        groups, who = [], []
        for n, w in enumerate(self.order):
            mine = [s for s in seqs_by_writer[w] if s is not None and len(s) >= 2]
            for g in range(len(mine) // 15):
                groups.append(mine[g * 15:(g + 1) * 15])
                who.append(n)
        named = self.style.classes(groups) == np.array(who)
        pairs = [(self.truth(rows[k]), seqs[k]) for k in ok if self.truth(rows[k]) is not None]
        return {"n": len(seqs), "unreadable": len(seqs) - len(ok), "content": right / len(seqs), "style": float(named.mean()),
                "style_groups": len(groups), "dtw": float(np.mean(pool.map(_dtw, pairs, chunksize=64))),
                "points": float(np.mean([len(seqs[k]) for k in ok]))}


def show(key, r):
    print(f"{key:44s} content {r['content'] * 100:5.1f}  style {r['style'] * 100:5.1f}  dtw {r['dtw']:.3f}  "
          f"points {r['points']:.0f}  unreadable {r['unreadable']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint"); ap.add_argument("out")
    ap.add_argument("--rescore", action="store_true"); ap.add_argument("--refs", default=str(REFS)); ap.add_argument("--only", default="")
    a = ap.parse_args()
    ckpt_path, out = os.path.abspath(a.checkpoint), os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.chdir(f"{ROOT}/pengpt")           # a checkpoint remembers its shape file by the path given at training, relative to here
    from pengpt import _smooth_strokes, load_for_sampling
    from strokes import to_points, to_strokes
    model, ds, cfg, ckpt = load_for_sampling(ckpt_path, DEVICE)
    st, bench = ds.stroke_tok, Bench()
    order, labels, f = bench.order, bench.labels, bench.file
    torch.manual_seed(0)

    def from_tokens(tokens):            # ink off the grid -> SDT's layout; smoothing and tolerance were set on real ink
        try:
            ink = to_strokes(_smooth_strokes(st.decode_word(tokens, smooth=False), 3))
            return M.sdt_format([s[:, :2] * bench.units for s in ink if len(s)], GEN_EPS)
        except (ValueError, IndexError):
            return None

    def first_word(row):
        row = st.before_end(row)
        row = row[(row != st.PAD) & (row != st.BOS)]
        words = [w[w != st.WORD] for w in np.split(row, np.flatnonzero(row == st.WORD))]
        words = [w for w in words if len(w)]
        return words[0] if words else np.zeros(0, np.int64)

    def generate(prefix, contexts, sample, room):
        seq, rows = [st.BOS, *prefix], []
        for k in range(0, len(contexts), B):
            C = torch.from_numpy(np.stack(contexts[k:k + B])).to(DEVICE)
            got = model.generate(torch.tensor([seq] * len(C), device=DEVICE), C, room, temperature=1.0, do_sample=sample,
                                 end_token=st.END, pad_token=st.PAD, source=torch.zeros(len(C), dtype=torch.long, device=DEVICE))
            rows += [first_word(r) for r in got[:, len(seq):].cpu().numpy()]
        return rows

    tokens_of = lambda i: st.encode_word(to_points(f.strokes(int(i))))
    conditions = [("text", True, False)] + [("shape", False, True), ("text+shape", True, True)] * bool(cfg.glyph)
    if a.only:
        conditions = [c for c in conditions if c[0] in a.only.split(",")]
    saved = out + ".tokens.pkl"
    made = pickle.load(open(saved, "rb")) if a.rescore else {}
    counts = [k for k in map(int, a.refs.split(",")) if k < cfg.max_words]
    used = {}
    for name, text, shape in conditions:
        for refs, sample in [(k, s) for k in counts for s in (False, True)] + [(0, False)]:
            key = f"{name}, {refs} refs, {'sampled' if sample else 'greedy'}"
            if key in made:
                continue
            made[key] = {}
            room, fitted = 230 if refs <= 3 else 140, []
            for w in order:
                ref = bench.refs[w][:refs]
                parts = [[*tokens_of(i), st.WORD, st.WORD] for i in ref]
                while sum(map(len, parts)) + room + 2 > cfg.max_seq_length:      # too long for the model: give fewer references
                    parts, ref = parts[:-1], ref[:-1]
                fitted.append(len(ref))
                prefix = [int(t) for part in parts for t in part]
                chars = [[*labels[ref], labels[i]] for i in bench.both[w]]
                contexts = [ds.encode_text(" ".join(c) if text else "", shapes=c if shape else []) for c in chars]
                made[key][w] = generate(prefix, contexts, sample, room)
            used[key] = float(np.mean(fitted))
            print("generated", key, "| references that fitted, on average:", used[key], flush=True)
            pickle.dump(made, open(saved, "wb"))

    res = {"checkpoint": a.checkpoint, "step": ckpt["step"], "glyph": cfg.glyph, "references_fitted": used, "results": {}}
    with Pool(WORKERS) as pool:
        for subset, cut in bench.cut.items():
            rows = {w: bench.both[w][cut] for w in order}
            res["results"][f"real ink | {subset}"] = bench.score({w: [bench.truth(i) for i in rows[w]] for w in order}, subset, pool)
            res["results"][f"real ink, tokenised | {subset}"] = bench.score(
                {w: [from_tokens(tokens_of(i)) for i in rows[w]] for w in order}, subset, pool)
            for key, gen in made.items():
                res["results"][f"{key} | {subset}"] = bench.score({w: [from_tokens(t) for t in gen[w][cut]] for w in order}, subset, pool)
    for key, r in res["results"].items():
        show(key, r)
    json.dump(res, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", out + ".json")
