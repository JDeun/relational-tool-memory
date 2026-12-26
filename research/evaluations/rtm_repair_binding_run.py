"""R6880/81. Write a signed marker at earlier feature mentions before the request."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_binding_data as src
import rtm_repair_pairwrite_data as archive
import torch
from rtm_repair_pairwrite_run import fit, ordinary
from rtm_repair_relay_spans import _offsets

io, PINS = src.io, src.PINS


def sites(tok, prompts, tokens):
    out = []
    for value, ids in zip(prompts, tokens, strict=True):
        text = str(value)
        a, b, marker, _, _, _ = text.split("\n")
        if not (a.startswith("A. ") and b.startswith("B. ") and marker == src.MARKER):
            raise ValueError("Bad header")
        last = len(a) + 1 + len(b)
        ends = (
            len(a),
            last,
            last + 1 + len("Record one"),
            last + 1 + len("Record one. Record two"),
        )
        offsets = _offsets(tok, text, ids)
        row = []
        for end in ends:
            indices = [i for i, (lo, hi) in enumerate(offsets) if lo < end <= hi]
            if len(indices) != 1 or offsets[indices[0]][1] > last + 1 + len(marker) + 1:
                raise ValueError("Ambiguous marker boundary")
            row.append(indices[0])
        if sorted(set(row)) != row or row[-1] >= len(ids) - 1:
            raise ValueError("Expected four ordered sites before the query")
        out.append(row)
    return torch.tensor(out, dtype=torch.long)


def block(net):
    """Last available KV producer if the midpoint only reuses cached values."""
    lm = net.model.language_model
    depth = len(lm.layers)
    first_shared = getattr(lm, "first_kv_shared_layer_idx", depth)
    if not 1 <= first_shared <= depth:
        raise ValueError("No KV producer")
    return min(depth // 2, first_shared - 1)


def intervene(net, tokens, ids, where, write, control=False):
    layers = net.model.language_model.layers
    if (
        where.shape != (len(tokens), 4)
        or write.ndim != 2
        or write.shape[0] != len(tokens)
    ):
        raise ValueError("Expected write direction and four sites per item")
    norms = []

    def hook(module, args):
        x = args[0]
        rows = torch.arange(len(tokens))[:, None]
        size = x[rows, where].detach().norm(dim=-1)
        norms.append(size)
        loc = slice(2, 4) if control else slice(0, 2)
        delta = size[:, loc, None] * torch.stack([write, -write], dim=1)
        z = x.clone()
        z[rows, where[:, loc]] = x[rows, where[:, loc]] + delta
        return (z, *args[1:])

    with layers[block(net)].register_forward_pre_hook(hook):
        out = net(input_ids=tokens, use_cache=False, logits_to_keep=1)
    if len(norms) != 1 or not (norms[0] > 0).all():
        raise ValueError("Bad residual scale")
    return out.logits[:, -1, ids], norms[0]


@torch.enable_grad()
def gradient(net, tokens, ids, where):
    w = torch.zeros((len(tokens), net.lm_head.weight.shape[-1]), requires_grad=True)
    z, norm = intervene(net, tokens, ids, where, w)
    (g,) = torch.autograd.grad((z[:, 0] - z[:, 1]).sum(), w)
    return z.detach().numpy(), norm.numpy(), g.detach().numpy()


@torch.no_grad()
def apply(net, tokens, ids, where, coef, norm):
    direction = torch.from_numpy(
        (src.SCALE * coef / np.linalg.norm(coef)).astype(np.float32)
    )

    def one(control, sign):
        z, s = intervene(
            net, tokens, ids, where, (sign * direction).expand(len(tokens), -1), control
        )
        np.testing.assert_allclose(s.numpy(), norm, rtol=2e-5, atol=1e-5)
        return z.numpy()

    return np.stack(
        [np.stack([one(c, t) for t in (1, -1)], axis=1) for c in (False, True)], axis=1
    )


def learn(g, pairs):
    def train(p):
        # fit() accepts a two-slice direction. A zero second slice is inert.
        r = fit(np.stack((g, np.zeros_like(g)), axis=3), p)
        if r["coef"][1].any():
            raise ValueError("Unexpected nonzero padding")
        r["coef"] = r["coef"][0]
        return r

    result = train(pairs)
    flipped = train(pairs[:, ::-1])
    restored = train(pairs[:, ::-1][:, ::-1])
    for k, v in result.items():
        np.testing.assert_array_equal(v, restored[k])
        np.testing.assert_array_equal(v, flipped[k] if k == "scale" else -flipped[k])
    return result


def run(name, model, root, out):
    tic = perf_counter()
    torch.set_num_threads(4)
    j = src.MODELS.index(name)
    n = 6880 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / src.DEST.name, PINS[6879])
    path = root / archive.file(6845 + j, name).name
    if io.sha(path) != PINS[6845 + j]:
        raise ValueError("Incorrect reference")
    ref = json.loads(path.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, model, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != ref["revision"]
        or ids != ref["ids"]
    ):
        raise ValueError("Unexpected backbone")
    versions = [p._version for p in net.parameters()]
    before = ordinary(net, tok)
    start = perf_counter()
    text = data["prompt"].ravel()
    if data["prompt"].shape != (96, 2, 2):
        raise ValueError("Wrong data")
    rows = {}
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, text)):
        where = sites(tok, text[idx], tokens)
        vals = gradient(net, tokens, ids, where)
        for k, v in zip(
            ("base", "norm", "gradient", "sites"), (*vals, where.numpy()), strict=True
        ):
            if k not in rows:
                rows[k] = np.empty((384, *v.shape[1:]), v.dtype)
            rows[k][idx] = v
        seen.extend(idx)
        if step % 10 == 0:
            print("gradient", len(seen), round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(384))
    result = learn(rows["gradient"][:192].reshape(48, 2, 2, -1), data["trainPairs"])
    mid = perf_counter()
    signed = np.empty((192, 2, 2, 2), np.float32)
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, text[192:])):
        ix = 192 + np.array(idx)
        signed[idx] = apply(
            net,
            tokens,
            ids,
            torch.from_numpy(rows["sites"][ix]),
            result["coef"],
            rows["norm"][ix],
        )
        seen.extend(idx)
        if step % 5 == 0:
            print("writes", len(seen), round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(192))
    end = perf_counter()
    after = ordinary(net, tok)
    result.update({k: v.reshape(96, 2, 2, *v.shape[1:]) for k, v in rows.items()})
    result.update(
        signed=signed.reshape(48, 2, 2, 2, 2, 2),
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Backbone or output changed")
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [PINS[6879], PINS[6845 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "ids": ids,
            "prefix": prefix,
            "block": block(net),
            "relativeNorm": src.SCALE,
            "seconds": perf_counter() - tic,
            "gradientSeconds": mid - start,
            "signedSeconds": end - mid,
            "layout": "Gradient with respect to opposite normalized writes at the two feature ends. Sites are both feature ends then both placebo markers. Signed held-out logits by request, role, order, real/placebo, positive/negative, option. No test pairing or targets.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
