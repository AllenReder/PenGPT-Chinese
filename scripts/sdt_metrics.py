"""The three scores of SDT (Dai et al., CVPR 2023), computed with SDT's released evaluators on ink from any model.

  Content Score  SDT's 1D-CNN recogniser reads the pen trajectory; share of characters read correctly
  Style Score    SDT's writer classifier looks at 15 rendered characters of one writer; share of groups named correctly
  DTW            fastdtw between a generated character and the same writer's real one, divided by the real point count

SDT's released evaluate.py does not reproduce the paper's accuracies on real ink (content 95.43%, style 99.98%).
The settings below were found by making real ICDAR 2013 ink score close to that; `calibrate` repeats the check.

  points      Ramer-Douglas-Peucker per stroke with eps = 2 tablet units, as the paper says (SDT's Chinese pack averages
              46 points a character, which eps = 2 gives; its English pack was made with eps = 1).
  layout      utils/util.py:normalize_xys, then point-to-point differences with pen states (down, up, end).
  content     sequences are padded with end rows (0, 0, 0, 0, 1), as SDT's training collate does. On SDT's own test
              data this reads 94.8%; the zero padding of evaluate.py reads 82.3%.
  style       256 px canvas, 5 px line, saved as JPEG (quality 75), shrunk to 113 px: 98.9% on real ink. test.py's
              256 px / 8 px picture does not fit the classifier's input size.
  classes     content: the 6,763 characters of data/sdt/CASIA_CHINESE/character_dict.pkl (GB2312 in Unicode order);
              style: the 60 ICDAR 2013 file names in sorted order.

The result of the check is kept in splits/sdt_calibration.json, which the other scripts read.

usage: sdt_metrics.py calibrate COMPETITION_POT.zip OUT.json
"""
import io, json, os, struct, sys, types, zipfile
from multiprocessing import Pool

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZOO = f"{ROOT}/data/sdt"                      # SDT's released evaluators and generator; its data pack in CASIA_CHINESE/
CALIBRATION = f"{ROOT}/splits/sdt_calibration.json"
DEVICE, WORKERS = "cuda" if torch.cuda.is_available() else "cpu", min(32, os.cpu_count())
sys.modules.setdefault("ptflops", types.SimpleNamespace(get_model_complexity_info=None))   # SDT imports it, never uses it here
sys.path.insert(1, f"{ROOT}/pengpt")
sys.path.insert(0, f"{ROOT}/third_party/SDT")
from models.eval_model import Character_Net, offline_style  # noqa: E402

EPS = 2.0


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
        strokes = [pts[a:b].astype(np.float64) for a, b in zip(np.r_[0, ends[:-1] + 1], ends) if b > a]
        if strokes:
            out.append((char, strokes))
    return out


def rdp(p, eps=EPS):
    """Ramer-Douglas-Peucker on one stroke (N, 2); gives the same points as the `rdp` package."""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d, q = p[b] - p[a], p[a + 1:b] - p[a]
        n = np.hypot(*d)
        dist = np.hypot(*q.T) if n == 0 else np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]) / n
        i = int(dist.argmax())
        if dist[i] > eps:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return p[keep]


def normalize_xys(xys):
    """SDT's utils/util.py:normalize_xys, vectorised: centre on the ink's centroid, divide by its spread along x."""
    same = np.cumsum(np.r_[0, xys[:-1, 3]])
    seg = np.flatnonzero(same[:-2] == same[1:-1]) if len(xys) > 2 else np.zeros(0, int)   # the original loop stops 2 short
    a, b = xys[seg, :2], xys[seg + 1, :2]
    L = np.hypot(*(b - a).T)
    if L.sum() == 0:
        raise ValueError("broken character")
    mu = (L[:, None] * (a + b) / 2).sum(0) / L.sum()
    var = (L[:, None] * ((a - mu) ** 2 + (b - mu) ** 2 + (a - mu) * (b - mu)) / 3).sum(0) / L.sum()
    sigma = np.sqrt(var[0]) or np.sqrt(var[1])
    out = xys.copy()
    out[:, :2] = (xys[:, :2] - mu) / sigma
    return out


def sdt_format(strokes, eps=EPS):
    """strokes: list of (N, 2) in tablet units, y down. Returns (T, 5): dx, dy, pen down, pen up, end; first dx, dy are 0.
    Raises ValueError for ink with no length."""
    rows = []
    for s in strokes:
        s = rdp(np.asarray(s, np.float64)[:, :2], eps)
        state = np.tile([1.0, 0.0, 0.0], (len(s), 1))
        state[-1] = [0, 1, 0]
        rows.append(np.c_[s, state])
    xys = normalize_xys(np.concatenate(rows))
    xys[1:, :2] = xys[1:, :2] - xys[:-1, :2]
    xys[0, :2] = 0
    return xys.astype(np.float32)


def render(seq, canvas=256, thickness=5, quality=75, size=113):
    """SDT's utils/util.py:coords_render with no margin, then the JPEG round trip and shrink found by calibration."""
    from PIL import Image, ImageDraw
    xy = np.cumsum(seq[:, :2], 0)
    xy = (xy - xy.min(0)) / max(np.ptp(xy, 0).max(), 1e-6) * canvas
    im = Image.new("L", (canvas, canvas), 255)
    draw = ImageDraw.Draw(im)
    for part in np.split(xy, np.flatnonzero(seq[:, 3] == 1) + 1):
        if len(part):
            draw.line(np.round(part).reshape(-1).tolist(), fill=0, width=thickness)
    packed = io.BytesIO()
    im.save(packed, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(packed.getvalue())).convert("L").resize((size, size), Image.Resampling.BILINEAR))


class Content:
    """.classes(seqs) -> class numbers; .read(seqs) -> characters, once calibrated."""

    def __init__(self, device=DEVICE, calibration=CALIBRATION):
        self.net = Character_Net(nclass=6763).to(device).eval()   # all of GB2312, not only the 3,755 tested
        self.net.load_state_dict(torch.load(f"{ZOO}/Chinese_content_iter30k_acc95.pth", map_location=device))
        self.device, self.names = device, None
        try:
            self.names = np.array(json.load(open(calibration, encoding="utf-8"))["content_names"])
        except FileNotFoundError:
            pass

    @torch.no_grad()
    def classes(self, seqs, batch=1024):
        out = np.zeros(len(seqs), int)
        by_len = np.argsort([len(s) for s in seqs])
        for k in range(0, len(seqs), batch):
            rows = by_len[k:k + batch]
            x = torch.zeros(len(rows), max(len(seqs[i]) for i in rows) + 8, 5)
            x[:, :, 4] = 1
            for j, i in enumerate(rows):
                x[j, :len(seqs[i])] = torch.from_numpy(seqs[i])
            lens = torch.tensor([len(seqs[i]) for i in rows])
            out[rows] = self.net(x.transpose(1, 2).to(self.device), lens.to(self.device)).argmax(1).cpu().numpy()
        return out

    def read(self, seqs):
        return self.names[self.classes(seqs)]


class Style:
    """.classes(groups) -> for each group of 15 sequences, the writer's number in the sorted list of ICDAR 2013 file names."""

    def __init__(self, device=DEVICE):
        self.net = offline_style(num_class=60).to(device).eval()
        self.net.load_state_dict(torch.load(f"{ZOO}/Chinese_style_iter60k_acc999.pth", map_location=device))
        self.device = device

    @torch.no_grad()
    def classes(self, groups, batch=60):
        out = []
        for k in range(0, len(groups), batch):
            imgs = np.stack([[render(s) for s in g] for g in groups[k:k + batch]])
            x = torch.from_numpy(imgs).float().div(255).sub(0.5).div(0.5)
            out += self.net(x.to(self.device)).argmax(1).cpu().tolist()
        return np.array(out)


def dtw(real, fake):
    """SDT's utils/metrics.py:fast_norm_len_dtw for one pair of (T, 5) sequences."""
    from fastdtw import fastdtw
    euclidean = lambda x, y: np.sqrt(sum((x - y) ** 2))
    d, _ = fastdtw(np.cumsum(real[:, :2], 0), np.cumsum(fake[:, :2], 0), dist=euclidean)
    return d / len(real)


def _writer(job):
    path, name = job
    out = []
    for char, strokes in read_pot(zipfile.ZipFile(path).read(name)):
        try:
            out.append((char, sdt_format(strokes), float(np.ptp(np.concatenate(strokes)[:, 1]))))
        except ValueError:
            out.append((char, None, 0.0))
    return name.split("/")[-1].split(".")[0], out


def load_real(pot_zip):
    """{writer: [(character, sequence or None, height in tablet units), ...]} in file order."""
    names = sorted(n for n in zipfile.ZipFile(pot_zip).namelist() if n.endswith(".pot"))
    with Pool(WORKERS) as pool:
        return dict(pool.map(_writer, [(pot_zip, n) for n in names]))


if __name__ == "__main__" and sys.argv[1:2] == ["calibrate"]:
    pot_zip, out = sys.argv[2:4]
    real = load_real(pot_zip)
    writers = sorted(real)
    rows = [(i, c, s) for i, w in enumerate(writers) for c, s, _ in real[w] if s is not None and "一" <= c <= "鿿"]
    who, chars, seqs = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), [r[2] for r in rows]
    heights = [np.median([h for c, s, h in real[w] if s is not None and "一" <= c <= "鿿"]) for w in writers]
    res = {"n": len(rows), "points_per_character": float(np.mean([len(s) for s in seqs])),
           "tablet_units_per_frame_unit": float(np.median(heights) / 0.22)}
    print(res, flush=True)

    # Content: each character's class is the one most of its real samples land in. To see how well real ink is read,
    # the classes are named from half of the writers and the other half is scored.
    got = Content(calibration="").classes(seqs)
    labels = sorted(set(chars))
    lab = np.searchsorted(labels, chars)

    def named(rows):
        votes = np.zeros((len(labels), 6763), int)
        np.add.at(votes, (lab[rows], got[rows]), 1)
        return votes.argmax(1)

    for half in (0, 1):
        cls = named(who % 2 == half)
        res[f"content_real_named_from_other_half_{half}"] = float((got == cls[lab])[who % 2 != half].mean())
    cls = named(np.ones(len(rows), bool))
    res["content_real"] = (res["content_real_named_from_other_half_0"] + res["content_real_named_from_other_half_1"]) / 2
    res["content_classes_distinct"] = len(set(cls))
    names = np.full(6763, "", dtype=object)
    names[cls] = labels
    try:                                                   # SDT's own dictionary, when its data pack is there
        import pickle
        theirs = list(pickle.load(open(f"{ROOT}/data/sdt/CASIA_CHINESE/character_dict.pkl", "rb")))
        res["content_names_agree_with_sdt_dictionary"] = f"{sum(a == b for a, b in zip(names, theirs) if a)} of {sum(bool(a) for a in names)}"
        names = np.array(theirs, dtype=object)
        res["content_real_sdt_dictionary"] = float((names[got] == chars).mean())
    except FileNotFoundError:
        pass
    print({k: v for k, v in res.items() if k.startswith("content")}, flush=True)

    # Style: groups of 15 real characters of one writer; the classes turn out to be the file names in sorted order
    rng = np.random.default_rng(0)
    mine = [np.flatnonzero(who == i) for i in range(len(writers))]
    groups = [(i, rng.choice(mine[i], 15, replace=False)) for i in range(len(writers)) for _ in range(20)]
    pred = Style().classes([[seqs[j] for j in g] for _, g in groups])
    res["style_real"] = float((pred == np.array([i for i, _ in groups])).mean())
    res["style_groups"] = len(groups)
    print({k: v for k, v in res.items() if k.startswith("style")})
    json.dump({**res, "content_names": names.tolist(), "writers": writers}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
