"""Writes Chinese text with a trained checkpoint, two characters at a time, each pair continuing from the character before.

usage: write.py CHECKPOINT "床前明月光" OUT.png [--writer NAME] [--temperature 0.7] [--greedy] [--seed 0] [--width 3.2] [--device mlx]
--writer is one of the writers the model was trained on (an unknown name lists them); without it the model writes in no
one's hand in particular. Characters the model cannot be asked for are skipped: anything that is not a hanzi, and, for a
model trained on printed shapes alone, a hanzi that has no shape in its shape file. --device is cuda when there is one and
cpu otherwise; mlx runs the model with MLX on an Apple GPU (scripts/mlx_model.py).
"""
import argparse, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, f"{ROOT}/pengpt")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pengpt import SampleParams, load_for_sampling, plot_words, write_paragraph

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint"); ap.add_argument("text"); ap.add_argument("out")
ap.add_argument("--writer", default=""); ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--width", type=float, default=3.2)
ap.add_argument("--greedy", action="store_true"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
checkpoint, out = os.path.abspath(a.checkpoint), os.path.abspath(a.out)
os.makedirs(os.path.dirname(out), exist_ok=True)
os.chdir(f"{ROOT}/pengpt")               # a checkpoint remembers its shape file by the path given at training, relative to here
if a.device == "mlx":
    from mlx_model import load
    model, ds, cfg, ckpt = load(checkpoint, a.seed)
else:
    if a.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))   # a model this small is slower on many threads
    model, ds, cfg, ckpt = load_for_sampling(checkpoint, a.device)
shapes_only = cfg.glyph and cfg.text_drop >= 1
chars = [c for c in a.text if "一" <= c <= "鿿" and (not shapes_only or c in ds.told.shape_rows)]
skipped = [c for c in a.text if c not in chars and not c.isspace()]
if skipped:
    print("skipped:", "".join(skipped))
params = SampleParams(temperature=a.temperature, do_sample=not a.greedy, max_tokens=cfg.max_seq_length - 1, source=a.writer,
                      n_at_a_time=2, burn_in=1, seed=a.seed, space_width=0.07, line_width=a.width, line_height=0.34, linewidth=1.1)
words = write_paragraph(model, ds, " ".join(chars), params)
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
plot_words(ax, words, params, color="k")
fig.savefig(out, bbox_inches="tight")
print(out, len(chars), "characters")
