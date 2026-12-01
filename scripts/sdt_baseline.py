"""SDT's released Chinese generator on the same fixed test as eval.py, scored the same way.

SDT sees a writer through pictures of their characters. Two settings:
  15 refs  SDT's own protocol: 15 pictures drawn at random from the writer's pool (never the target character itself)
  3 refs   the same 3 reference characters our models get, as pictures. SDT was trained with 15, so this is off its recipe.
  15 same  the same 15 reference characters our models get when asked for 15.
SDT was trained on all 3,755 characters, so the subset called "unseen" here is not unseen for it.
Its decoding is its own: the mean of the most likely mixture component at every step (no sampling).

usage: sdt_baseline.py OUT_PREFIX
"""
import json, os, pickle, sys
from multiprocessing import Pool

import numpy as np
import torch

from eval import REFS, Bench, show
from sdt_metrics import DEVICE, WORKERS, ZOO

PACK, WEIGHTS = f"{ZOO}/CASIA_CHINESE", f"{ZOO}/checkpoint-iter199999.pth"


def to_sequence(pred):
    """What SDT's test.py + loader turn one generated row list (T, 5) into before it is scored."""
    rows = np.r_[[[0, 0, 1, 0, 0]], pred]
    ends = np.flatnonzero(rows[:, 4] == 1)
    if len(ends):                                        # cut at the end row; ink after the last pen-up is dropped
        rows = rows[:ends[0]]
        ups = np.flatnonzero(rows[:, 3] == 1)
        rows = rows[:ups[-1] + 1] if len(ups) else rows[:0]
    if len(rows) < 2:
        return None
    out = np.zeros((len(rows), 5), np.float32)
    out[:, :2], out[:, 2] = rows[:, :2], 1
    last = np.r_[np.flatnonzero(rows[:, 3] == 1), len(rows) - 1]
    out[last, 2], out[last, 3] = 0, 1
    return out


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bench = Bench()
    import torchvision
    plain = torchvision.models.resnet18
    torchvision.models.resnet18 = lambda pretrained=False, **kw: plain(weights=None)     # no download; the checkpoint fills it
    from models.model import SDT_Generator
    model = SDT_Generator(num_encoder_layers=2, num_head_layers=1, wri_dec_layers=2, gly_dec_layers=2).to(DEVICE).eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
    printed = pickle.load(open(f"{PACK}/Chinese_content.pkl", "rb"))
    labels, made = bench.labels, {f"SDT, {k} refs": {} for k in (15, REFS, "15 same")}
    with torch.no_grad():
        for n, w in enumerate(bench.order):
            pool_ = pickle.load(open(f"{PACK}/test_style_samples/{w}.pkl", "rb"))
            by_label = {s["label"]: s["img"] for s in pool_}
            rng = np.random.default_rng([1, n])
            targets = [labels[i] for i in bench.both[w]]
            chars = torch.tensor(np.stack([printed[c] for c in targets]) / 255.0, dtype=torch.float32).to(DEVICE)[:, None]
            for k in (15, REFS, "15 same"):
                if k != 15:
                    refs = np.stack([[by_label[labels[i]] for i in bench.refs[w][:3 if k == REFS else 15]]] * len(targets))
                else:
                    refs = np.stack([[pool_[j]["img"] for j in rng.choice([j for j, s in enumerate(pool_) if s["label"] != c], k, replace=False)]
                                     for c in targets])
                styles = torch.tensor(refs / 255.0, dtype=torch.float32).to(DEVICE)[:, :, None]
                preds = model.inference(styles, chars, 120).cpu().numpy()
                made[f"SDT, {k} refs"][w] = [to_sequence(p) for p in preds]
            print("generated", w, flush=True)
    pickle.dump(made, open(out + ".sequences.pkl", "wb"))
    res = {"checkpoint": WEIGHTS, "results": {}}
    with Pool(WORKERS) as pool:
        for subset, cut in bench.cut.items():
            for key, gen in made.items():
                res["results"][f"{key} | {subset}"] = bench.score({w: gen[w][cut] for w in bench.order}, subset, pool)
    for key, r in res["results"].items():
        show(key, r)
    json.dump(res, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
