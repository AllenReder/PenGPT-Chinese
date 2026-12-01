"""InkFormer's released character generator (TMLR 2026) on the same fixed test as eval.py, scored the same way.

InkFormer is told what to write by the standard trajectory of the character (Make Me a Hanzi centre lines, the same
source as our skeletons) and sees the writer through real trajectories of their characters. Three settings:
  15 refs       its own protocol: 15 of the writer's characters drawn at random
  15 same refs  the 15 reference characters of our manifest
  3 refs        the 3 reference characters our models get (it was trained with more, so this is off its recipe)
It was trained on all characters, so the subset called "unseen" here is not unseen for it. Decoding is its own: at every
step one mixture component is drawn at random and its mean is the next point, so the scores move a little with the seed.
Its test file lacks some characters of some writers; those targets are counted as unreadable.

usage: inkformer_baseline.py OUT_PREFIX
"""
import json, os, pickle, sys
from multiprocessing import Pool

import numpy as np
import torch

import sdt_metrics as M
from eval import REFS, Bench, show
from sdt_metrics import DEVICE, ROOT, WORKERS

sys.path.insert(0, f"{ROOT}/third_party/InkFormer")
DATA = f"{ROOT}/data/inkformer"
CKPT = f"{DATA}/ar_generator_5000.pth"
SIZE = 0.22 * 1054.5            # a character's size in tablet units, so that SDT's point reduction means the same


def to_sequence(points):
    """InkFormer's (L, 3) absolute x, y in [0, 1] with y up, pen = -1 on a stroke's last point -> SDT's layout."""
    if points is None or len(points) < 2:
        return None
    xy = np.c_[points[:, 0], 1 - points[:, 1]] * SIZE
    strokes = [s for s in np.split(xy, np.flatnonzero(points[:, 2] < 0) + 1) if len(s)]
    try:
        return M.sdt_format(strokes)
    except ValueError:
        return None


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bench = Bench()
    from dataset_char import collate_fn
    from modules import Transformer_AR
    from utils import rmv_pads, v2x, x2v
    hw = np.load(f"{DATA}/competition_set_pp1.npy", allow_pickle=True).item()
    std = np.load(f"{DATA}/stand_zi.npy", allow_pickle=True).item()
    model = Transformer_AR(in_dim=3, embed_dim=512, n_heads=16, n_layers=4, dropout=0.1, M=20)
    model.load_state_dict({k.replace("module.", ""): v for k, v in torch.load(CKPT, map_location="cpu").items()})
    model = model.to(DEVICE).eval()
    print("InkFormer parameters:", f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
    labels, collate = bench.labels, collate_fn(128, 3)
    torch.manual_seed(0)
    made = {f"InkFormer, {k} refs": {} for k in (15, "15 same", REFS)}
    real, missing = {}, 0
    for n, w in enumerate(bench.order):
        mine, rng = hw[w], np.random.default_rng([3, n])
        targets = [labels[i] for i in bench.both[w]]
        have = [c for c in targets if c in mine and c in std]
        missing += len(targets) - len(have)
        real[w] = [to_sequence(mine[c]) if c in mine else None for c in targets]
        for k in (15, "15 same", REFS):
            if k == 15:
                pick = lambda c: list(rng.choice([r for r in mine if r != c and r in std], 15, replace=False))
            else:
                same = [labels[i] for i in bench.refs[w][:15 if k == "15 same" else REFS]]
                same = [r for r in same if r in mine and r in std]
                pick = (lambda c, same=same: same) if same else (lambda c: list(rng.choice([r for r in mine if r != c and r in std], REFS, replace=False)))
            got = {}
            for a in range(0, len(have), 45):
                batch = []
                for c in have[a:a + 45]:
                    refs = pick(c)
                    batch.append((0, c, x2v(mine[c]), x2v(std[c]), [x2v(mine[r]) for r in refs], [x2v(std[r]) for r in refs]))
                b = collate(batch)
                with torch.no_grad():
                    told = [b[k].to(DEVICE) for k in ("sty_refs", "sty_mask", "sty_stds", "sty_stds_mask", "std_chars", "std_mask")]
                    syn = model.inference(b["hw_chars"].size(1), *told).cpu().numpy()
                syn[..., :2] = np.clip(syn[..., :2], -1, 1)
                syn[..., 2] = np.sign(syn[..., 2])
                for c, s in zip(have[a:a + 45], syn):
                    got[c] = v2x(rmv_pads(s))
            made[f"InkFormer, {k} refs"][w] = [to_sequence(got.get(c)) for c in targets]
        print("generated", w, flush=True)
    pickle.dump(made, open(out + ".sequences.pkl", "wb"))
    res = {"checkpoint": CKPT, "targets_missing_from_its_test_file": missing, "results": {}}
    with Pool(WORKERS) as pool:
        for subset, cut in bench.cut.items():
            res["results"][f"real ink, InkFormer's preprocessing | {subset}"] = bench.score({w: real[w][cut] for w in bench.order}, subset, pool)
            for key, gen in made.items():
                res["results"][f"{key} | {subset}"] = bench.score({w: gen[w][cut] for w in bench.order}, subset, pool)
    print("targets missing from InkFormer's test file:", missing)
    for key, r in res["results"].items():
        show(key, r)
    json.dump(res, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
