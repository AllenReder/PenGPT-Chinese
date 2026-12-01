"""The model on Apple silicon: PenTransformer's writing loop in MLX, behind `write.py --device mlx`. Needs `pip install mlx`.

It reads the same checkpoints and, decoding greedily, writes the same tokens as the PyTorch model. Only what the released
models use is ported: standard-stroke or character-id conditions, one sequence at a time, no guidance. PyTorch is still
imported, for the checkpoint and PenGPT's tokenizer.
"""
import math, os

os.environ.setdefault("MLX_ENABLE_TF32", "0")           # on an M5, MLX otherwise multiplies matrices at reduced precision
import mlx.core as mx
import numpy as np
import torch
import pengpt

EPS = 1.1920929e-07                     # PyTorch's rms_norm adds the float32 epsilon


def rms(x, weight=None):
    x = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + EPS)
    return x if weight is None else x * weight


class MlxPen:
    """Stands in for a PenTransformer in pengpt.generate, write and write_paragraph. Unlike the PyTorch loop it projects the
    condition to keys and values once per call instead of once per token, which is where most of that loop's time goes."""

    def __init__(self, cfg, state, seed=0):
        assert not cfg.pen_rotary and not cfg.context_slots and cfg.shape_kind in ("", "skeleton") and cfg.pen_pos_bands > 0
        self.cfg, self.key = cfg, mx.random.key(seed)
        self.w = w = {k: mx.array(v.numpy()) for k, v in state.items()}
        self.deltas = w["pen_deltas"].astype(mx.int32)
        self.heads, self.head_dim = cfg.n_head, cfg.n_embd // cfg.n_head
        self.bands = math.pi / 2 ** mx.arange(1, cfg.pen_pos_bands + 1)
        angles = mx.arange(cfg.block_size)[:, None] * 10_000 ** -(mx.arange(0, self.head_dim, 2) / self.head_dim)
        self.cos, self.sin = mx.cos(angles), mx.sin(angles)
        self.step = mx.compile(self._step)

    def parameters(self):               # pengpt.generate asks the model which device its inputs go to
        yield torch.zeros(0)

    def placed(self, xy):
        angles = xy[..., None].astype(mx.float32) * self.bands
        return mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1).flatten(-2) @ self.w["pen_pos_proj.weight"].T

    def split(self, t):                 # (T, C) -> (heads, T, head_dim)
        return t.reshape(t.shape[0], self.heads, self.head_dim).transpose(1, 0, 2)

    def keys_values(self, name, x, rotary=None):
        k, v = (self.split(t) for t in mx.split(x @ self.w[f"{name}.kv.weight"].T, 2, axis=-1))
        k = rms(k, self.w[f"{name}.k_norm.weight"])
        return (k if rotary is None else self.turn(k, *rotary)), v

    def turn(self, x, cos, sin):
        x1, x2 = mx.split(x, 2, axis=-1)
        return mx.concatenate([x1 * cos + x2 * sin, x2 * cos - x1 * sin], axis=-1)

    def attend(self, name, x, k, v, mask, rotary=None):
        q = rms(self.split(x @ self.w[f"{name}.q.weight"].T), self.w[f"{name}.q_norm.weight"])
        q = q if rotary is None else self.turn(q, *rotary)
        scores = (q @ k.transpose(0, 2, 1)) * self.head_dim ** -0.5 + mask
        y = (mx.softmax(scores, axis=-1) @ v).transpose(1, 0, 2).reshape(x.shape[0], -1)
        return y @ self.w[f"{name}.proj.weight"].T

    def condition(self, context, source):
        """The condition as PenTransformer.encode_context builds it, with the padding dropped and already projected."""
        cfg, w, n = self.cfg, self.w, self.cfg.context_block_size
        text = mx.array(context[:n])
        c, keep = [rms(w["ctx_emb.weight"][text] + w["ctx_pos_emb.weight"][:n])], [context[:n] != 0]
        if cfg.shape_kind:
            shapes = mx.array(context[n:].reshape(cfg.shape_slots, cfg.shape_len))
            at = self.placed(mx.cumsum(self.deltas[shapes], axis=1))
            c.append(rms((w["tok_emb.weight"][shapes] + at + w["shape_pos_emb.weight"]
                          + w["shape_slot_emb.weight"][:, None]).reshape(-1, cfg.n_embd)))
            keep.append(context[n:] != cfg.vocab_size - 4)
        if cfg.n_sources > 0:
            c.insert(0, rms(w["source_emb.weight"][source])[None])
            keep.insert(0, np.ones(1, bool))
        keep = np.concatenate(keep)
        c = mx.concatenate(c)[mx.array(np.flatnonzero(keep if keep.any() else ~keep))]
        pad = -len(c) % 64              # a few lengths only, so the compiled step is traced a few times
        c = mx.concatenate([c, mx.zeros((pad, cfg.n_embd))])
        mask = mx.array([0.0] * (len(c) - pad) + [-math.inf] * pad)
        return [self.keys_values(f"blocks.{i}.cross_attn", c) for i in range(cfg.n_layer)], mask

    def _step(self, token, pen, t, cache, told, told_mask, key, temperature, sample):
        """One token in, the next one out. cache holds every layer's keys and values, (layers, 2, heads, slots, head_dim)."""
        cfg, w = self.cfg, self.w
        pen = mx.where(token == cfg.vocab_size - 2, 0, pen + self.deltas[token]) if cfg.pen_reset else pen + self.deltas[token]
        x0 = x = rms(w["tok_emb.weight"][token] + self.placed(pen))[None]
        slots = mx.arange(cache.shape[3])
        rotary, here, mask = (self.cos[t], self.sin[t]), (slots == t)[:, None], mx.where(slots <= t, 0.0, -math.inf)
        layers = []
        for i in range(cfg.n_layer):
            name = f"blocks.{i}"
            x = w["resid_scale"][i] * x + w["x0_scale"][i] * x0
            h = rms(x)
            k, v = self.keys_values(f"{name}.attn", h, rotary)
            k, v = mx.where(here, k, cache[i, 0]), mx.where(here, v, cache[i, 1])
            layers.append(mx.stack([k, v]))
            x = x + self.attend(f"{name}.attn", h, k, v, mask, rotary)
            x = x + self.attend(f"{name}.cross_attn", rms(x), *told[i], told_mask)
            x = x + mx.square(mx.maximum(rms(x) @ w[f"{name}.fc.weight"].T, 0)) @ w[f"{name}.fc_out.weight"].T
        logits = 15 * mx.tanh(rms(x) @ w["head.weight"].T / 15)[0]
        key, draw = mx.random.split(key)
        nxt = mx.where(sample, mx.random.categorical(logits / temperature, key=draw), mx.argmax(logits))
        return nxt.astype(mx.int32), pen, mx.stack(layers), key, logits

    def generate(self, idx, context, max_new_tokens, temperature=1.0, top_k=None, do_sample=True, end_token=None, pad_token=None,
                 source=None, guidance=1.0, blank=None, every=8):
        """PenTransformer.generate for a batch of one. The end token is looked for every few tokens, so some may follow it."""
        assert len(idx) == 1 and top_k is None and guidance == 1, "not ported"
        cfg, seq = self.cfg, idx[0].tolist()
        n = min(len(seq) + max_new_tokens, cfg.block_size)
        told, told_mask = self.condition(context[0].numpy(), 0 if source is None else int(source[0]))
        cache = room = mx.zeros((cfg.n_layer, 2, self.heads, 64, self.head_dim))        # the cache grows by this much at a time
        pen, temperature, sample = mx.zeros(2, dtype=mx.int32), mx.array(temperature), mx.array(do_sample)
        given = [mx.array(t, dtype=mx.int32) for t in seq]
        tokens, token = list(given), given[0]
        for step in range(n - 1):
            if step == cache.shape[3]:
                cache = mx.concatenate([cache, room], axis=3)
            nxt, pen, cache, self.key, _ = self.step(token, pen, mx.array(step), cache, told, told_mask, self.key, temperature, sample)
            if step < len(given) - 1:
                token = given[step + 1]
                continue
            tokens.append(nxt)
            token = nxt
            if len(tokens) % every == 0:
                mx.eval(tokens[-every:], pen, cache, self.key)
                if end_token is not None and end_token in [t.item() for t in tokens[-every:]]:
                    break
        return torch.from_numpy(np.array(mx.stack(tokens)))[None]


def load(path, seed=0):
    """pengpt.load_for_sampling with the model in MLX. seed is for the sampling; MLX draws its own random numbers, so the
    ink differs from what the PyTorch model writes with that seed."""
    ckpt = pengpt.read_checkpoint(path)
    cfg = pengpt.restore(ckpt["data_config"])
    tok = pengpt.stroke_tokenizer(cfg, ckpt["merges"])
    dataset = pengpt.PenDataset([], [], [], tok, pengpt.Labels(cfg), cfg, sources=ckpt["sources"])
    return MlxPen(ckpt["model_config"], ckpt["model"], seed), dataset, cfg, ckpt
