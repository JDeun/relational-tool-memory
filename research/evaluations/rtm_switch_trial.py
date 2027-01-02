"""Qwen causal interchange. The two novel operands never enter the model."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from rtm_switch_space import Readout, align, anonymous_pairs, replace
from rtm_switch_verify import direct

KINDS = ("same", "cross", "placebo")
SEED = {"06": 1, "17": 2}


def texts(groups):
    return [
        f"{x['inputs'][0]}={a};{x['inputs'][1]}={b};"
        for x in groups
        for a, b in x["observed"]
    ]


def indices(group, answers):
    return [group["choices"][i].index(v) for i, v in enumerate(answers)]


def encode(tag, histories):
    """Causal forward to the final attention residual without chat formatting."""
    import rtm_qwen3_stream as q
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, tok, tensors = q.load(tag)
    with torch.inference_mode():
        seq = [tok.encode(t, add_special_tokens=False) for t in histories]
        assert len({tuple(s) for s in seq}) == len(seq)
        ids = sorted({k for row in seq for k in row})
        emb = q.weight(tensors["token_embd.weight"], np.asarray(ids))
        lookup = {v: i for i, v in enumerate(ids)}
        batches = []
        for length in sorted(set(map(len, seq))):
            subset = [i for i, row in enumerate(seq) if len(row) == length]
            for st in range(0, len(subset), 12):
                indices = subset[st : st + 12]
                x = emb[
                    torch.tensor([[lookup[token] for token in seq[i]] for i in indices])
                ]
                batches.append((indices, x))
        rotary = q.Qwen3RotaryEmbedding(cfg)
        output = torch.empty((len(seq), cfg.hidden_size))
        for i in range(cfg.num_hidden_layers):
            layer = q.block(cfg, tensors, i)
            for k, (which, x) in enumerate(batches):
                pos = torch.arange(x.size(1))[None]
                rot = rotary(x, pos)
                if i + 1 == cfg.num_hidden_layers:
                    att = layer.self_attn(
                        layer.input_layernorm(x),
                        position_embeddings=rot,
                        attention_mask=None,
                    )[0]
                    output[which] = x[:, -1] + att[:, -1]
                else:
                    batches[k] = (
                        which,
                        layer(
                            x,
                            position_embeddings=rot,
                            attention_mask=None,
                            position_ids=pos,
                            use_cache=False,
                        ),
                    )
            if i + 1 < cfg.num_hidden_layers:
                del layer
        return (
            output.double().numpy(),
            layer,
            {
                "sha256": q.DIGEST[tag],
                "layers": cfg.num_hidden_layers,
                "width": cfg.hidden_size,
                "lengths": list(map(len, seq)),
            },
        )


def finish(h, layer, external=False):
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        x = torch.tensor(h, dtype=torch.float32)
        norm = layer.post_attention_layernorm
        f = layer.mlp
        if external:
            v = (
                x
                * torch.rsqrt((x * x).mean(-1, keepdim=True) + norm.variance_epsilon)
                * norm.weight
            )
            z = F.silu(F.linear(v, f.gate_proj.weight)) * F.linear(v, f.up_proj.weight)
            y = x + F.linear(z, f.down_proj.weight)
        else:
            y = x + f(norm(x))
        return y.double().numpy()


def scenarios(n):
    for kind, g, s, a in product(KINDS, range(n), range(4), range(2)):
        place = kind == "placebo"
        source = g if kind == "same" else g ^ 1
        donor = s ^ (1 << a) if place else s ^ 3
        actual = s if place else s ^ (2 >> a)
        yield kind, g, s, a, source, donor, actual


class Journal:
    """A correction is a replacement event. Always replay against the original state."""

    def __init__(self, original):
        self.original = original.copy()
        self.original.flags.writeable = False
        self.pending = {}

    def put(self, key, value, unit):
        self.pending[key] = (value.copy(), unit.copy())

    def withdraw(self, key):
        del self.pending[key]

    def read(self, key):
        h = self.original[key]
        if key not in self.pending:
            return h.copy()
        return replace(h, *self.pending[key])


def replay(h, keys, src, u):
    book = Journal(h)
    result = []
    undo = []
    redo = []
    for key, y, v in zip(keys, src, u, strict=True):
        other = (key + 1) % len(h)
        book.put(key, y, v)
        result.append(book.read(key))
        if not np.array_equal(h[other], book.read(other)):
            raise AssertionError("spill")
        book.withdraw(key)
        undo.append(book.read(key))
        book.put(key, y, v)
        redo.append(book.read(key))
        book.withdraw(key)
    a, b, c = map(np.asarray, (result, undo, redo))
    assert (
        np.array_equal(b, h[keys])
        and np.array_equal(a, c)
        and np.array_equal(book.original, h)
    )
    return a, b, c


def train(states, post, groups):
    y = [indices(g, pair) for g in groups for pair in g["answers"]]
    u, up = align(states.reshape(len(groups), 4, -1))
    v, vp = align(post.reshape(len(groups), 4, -1))
    return (Readout(states, y), Readout(post, y), u, v), {"before": up, "after": vp}


def evaluate(groups, h, f, learnt, ff, random, geometry_rng):
    early, late, u, v = learnt
    rows = list(scenarios(len(groups)))
    base = np.array([4 * g + s for _, g, s, *_ in rows])
    donor = np.array([4 * j + d for *_, j, d, _ in rows])
    actual = np.array([4 * g + k for _, g, _, _, _, _, k in rows])
    axis = np.array([a for _, _, _, a, *_ in rows])
    x, y = h[base], h[donor]
    ordinary = late(f)
    z, undo, redo = replay(h, base, y, u[axis])
    after = ff(z)
    duplicate = ff(z, True)
    error = float(np.max(np.abs(after - duplicate)))
    assert error <= 1e-4
    assert np.array_equal(ff(redo), after)
    assert np.array_equal(late(ff(undo)), ordinary[base])
    wrong = ff(2 * x - z)
    erased = ff(replace(x, early.mean, u[axis]))
    pred = {
        "base": ordinary[base],
        "full": ordinary[donor],
        "natural": ordinary[actual],
        "swap": late(after),
        "external": late(duplicate),
        "random": late(ff(replace(x, y, random[axis]))),
        "reverse": late(wrong),
        "erase": late(erased),
        "late": late(replace(f[base], f[donor], v[axis])),
        "pre": early(z),
    }
    assert np.array_equal(pred["swap"], pred["external"])
    out = []
    for i, (kind, g, s, a, j, d, _) in enumerate(rows):
        group = groups[g]
        src = groups[j]
        exact = direct(
            group["inputs"],
            group["observed"][s],
            src["inputs"][:2],
            src["observed"][d],
            a,
        )
        choices = {k: ans[i].tolist() for k, ans in pred.items()}
        choices["direct"] = indices(group, exact)
        out.append({"group": g, "state": s, "axis": a, "kind": kind, "pred": choices})
    checks = {
        "external_max": error,
        "restored": len(rows),
        "diagonal": anonymous_pairs(h.reshape(-1, 4, h.shape[-1]), geometry_rng),
        "sum_squared": {},
    }
    for k in KINDS:
        reports = []
        for a in (0, 1):
            select = np.array([row[0] == k and row[3] == a for row in rows])
            ref = h[actual[select]]
            reports.append([float(np.square(t[select] - ref).sum()) for t in (x, z, y)])
        checks["sum_squared"][k] = reports
    return {"rows": out, "checks": checks}


def trial(protocol, tag):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    hist = [s for k in ("train", "A", "B") for s in texts(protocol[k])]
    h, layer, meta = encode(tag, hist)

    def ff(x, external=False):
        return finish(x, layer, external)

    f = ff(h)
    learnt, fit = train(h[:24], f[:24], protocol["train"])
    seed = SEED[tag]
    rng = np.random.default_rng(512102000 + seed)
    random = rng.normal(size=(2, h.shape[1]))
    random /= np.linalg.norm(random, axis=-1, keepdims=True)
    geom = np.random.default_rng(512103000 + seed)
    panels = {}
    for key, start in (("A", 24), ("B", 40)):
        selection = slice(start, start + 16)
        panels[key] = evaluate(
            protocol[key], h[selection], f[selection], learnt, ff, random, geom
        )
    return {"tag": tag, "meta": meta, "fit": fit, "panels": panels}


if __name__ == "__main__":
    result = trial(json.loads(Path(sys.argv[1]).read_bytes()), sys.argv[2])
    print(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")))
