"""R6899/6900. Bind two memories before a request using one held-out model."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_binding_data as archive
import rtm_repair_binding_run as base
import rtm_repair_dispatch_data as src
import torch
from rtm_repair_dispatch_layer import PairMemory, StatusAdapter, fit
from rtm_repair_relay_spans import _offsets

io, PINS = src.io, src.PINS


def positions(tok, text, tokens):
    loc = []
    for value, ids in zip(text, tokens, strict=True):
        prompt = str(value)
        a, b, c = prompt.split(src.PLACE)
        if not b.startswith("\n") or not c.startswith("\n") or not c.strip():
            raise ValueError("Expected status markers before the request")
        ends = (len(a) + len(src.PLACE), len(prompt) - len(c))
        row = []
        offsets = _offsets(tok, prompt, ids)
        for end in ends:
            found = [i for i, (u, v) in enumerate(offsets) if u < end <= v]
            if len(found) != 1 or offsets[found[0]][1] > end + 1:
                raise ValueError("Ambiguous status marker")
            row.append(found[0])
        if not row[0] < row[1] < len(ids) - 1:
            raise ValueError("Missing status")
        loc.append(row)
    return torch.tensor(loc, dtype=torch.long)


def apply(net, ids, tokens, loc, w):
    layer = net.model.language_model.layers[base.block(net)]
    norms = []

    def hook(module, args):
        x = args[0]
        ix = torch.arange(len(x))[:, None]
        before = x[ix, loc]
        scale = before.detach().norm(dim=-1)
        norms.append(scale)
        z = x.clone()
        z[ix, loc] = before + scale[..., None] * w
        return (z, *args[1:])

    with layer.register_forward_pre_hook(hook):
        y = net(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1, ids]
    if len(norms) != 1 or not (norms[0] > 0).all():
        raise ValueError("Missing residual")
    return y, norms[0]


@torch.enable_grad()
def gradient(net, ids, tokens, loc):
    w = torch.zeros((len(tokens), 2, net.lm_head.weight.shape[-1]), requires_grad=True)
    y, norm = apply(net, ids, tokens, loc, w)
    (g,) = torch.autograd.grad((y[:, 0] - y[:, 1]).sum(), w)
    return y.detach().numpy(), norm.numpy(), g.detach().numpy()


def receipts(indices):
    """Cover acceptance, refusal and alignment using response pairs, not targets."""
    n = len(indices)
    seq = torch.arange(n)
    strong = seq % 2
    events = torch.ones(n, 37, 2, dtype=torch.int8)
    events[:, :8, 1] = -1
    # Fresh agreements 20 and 10. A disagreement at 20 needs an override.
    events[:, 16:26, 1] = torch.where((seq // 2) % 2 == 0, 1, -1).to(torch.int8)[
        :, None
    ]
    events[:, -1, 1] = -1
    return events, strong, torch.full((n,), 0.5, dtype=torch.float64)


@torch.no_grad()
def correction(net, ids, tokens, loc, adapter, flip):
    # Repeat the first actual request to cover both strong roles and gate states.
    n = 4
    tokens = tokens[:1].repeat(n, 1)
    loc = loc[:1].repeat(n, 1)
    records, strong, draw = receipts(range(n))
    mem = PairMemory(flip)
    mem.load(records, strong, draw)

    def capture():
        m = mem()
        z, _ = apply(net, ids, tokens, loc, adapter(m))
        return m.numpy(), z.numpy()

    first = capture()
    own = mem(False).numpy()
    if (first[0] != own).sum() != 2:
        raise ValueError("Need both transfer and refusal")
    wrong = records[:, -1].clone()
    wrong[torch.arange(n), 1 - strong] *= -1
    mem.replace(36, wrong)
    bad = capture()
    mem.replace(36, records[:, -1])
    fixed = capture()
    np.testing.assert_array_equal(first[0], fixed[0])
    np.testing.assert_array_equal(first[1].argmax(-1), fixed[1].argmax(-1))
    np.testing.assert_allclose(first[1], fixed[1], rtol=0, atol=0.002)
    if np.array_equal(first[0], bad[0]) or not torch.equal(mem.events, records):
        raise ValueError("Broken transaction")
    return {
        "correctionEvents": records.numpy(),
        "strong": strong.numpy(),
        "correctionSigns": np.stack([first[0], bad[0], fixed[0]]),
        "correctionLogits": np.stack([first[1], bad[1], fixed[1]]),
    }


@torch.no_grad()
def direct(net, tok, ids, text, tic):
    logits = np.empty((len(text), 2), np.float32)
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, text)):
        logits[idx] = (
            net(input_ids=tokens, use_cache=False, logits_to_keep=1)
            .logits[:, -1, ids]
            .numpy()
        )
        seen.extend(idx)
        if step % 10 == 0:
            print("direct", len(seen), round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(len(text)))
    return logits


def run(name, path, root, out):
    torch.set_num_threads(4)
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6899 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / src.DEST.name, PINS[6898])
    refpath = root / archive.file(6880 + j, name).name
    if io.sha(refpath) != PINS[6880 + j]:
        raise ValueError("Backbone reference changed")
    ref = json.loads(refpath.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != ref["revision"]
        or ids != ref["ids"]
        or base.block(net) != ref["block"]
        or data["train"].shape != (48,)
    ):
        raise ValueError("Unexpected backbone or labels")
    versions = [p._version for p in net.parameters()]
    before = base.ordinary(net, tok)
    start = perf_counter()
    rows = {}
    text = data["prompt"].ravel()
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, text)):
        loc = positions(tok, text[idx], tokens)
        for k, v in zip(
            ("base", "norm", "gradient", "sites"),
            (*gradient(net, ids, tokens, loc), loc.numpy()),
            strict=True,
        ):
            if k not in rows:
                rows[k] = np.empty((192, *v.shape[1:]), v.dtype)
            rows[k][idx] = v
        seen.extend(idx)
        if step % 6 == 0:
            print("gradient", len(seen), round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(192))
    coef, scales = fit(rows["gradient"][:96].reshape(48, 2, 2, -1), data["train"])
    adapter = StatusAdapter(coef, src.SCALE[j])
    result = {"coef": coef, "scale": scales, "unit": adapter.unit.numpy()}
    mid = perf_counter()
    signed = np.empty((96, 4, 2), np.float32)
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, text[96:])):
        loc = torch.from_numpy(rows["sites"][96 + np.array(idx)])
        if step == 0:
            result.update(correction(net, ids, tokens, loc, adapter, data["flip"]))
            result["correctionIndex"] = np.asarray(idx[0])
        with torch.no_grad():
            for i, sign in enumerate(torch.from_numpy(src.SIGNS)):
                w = adapter(sign.expand(len(tokens), -1))
                v, s = apply(net, ids, tokens, loc, w)
                np.testing.assert_allclose(
                    s.numpy(), rows["norm"][96 + np.array(idx)], rtol=2e-5, atol=1e-5
                )
                signed[idx, i] = v.numpy()
        seen.extend(idx)
        if step % 5 == 0:
            print("status", len(seen), round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(96))
    last = perf_counter()
    route = direct(net, tok, ids, data["route"][48:].ravel(), tic)
    pivot = perf_counter()
    literal = direct(
        net, tok, ids, [src.literal(s, m) for s in text[96:] for m in src.SIGNS], tic
    )
    end = perf_counter()
    after = base.ordinary(net, tok)
    result.update({k: v.reshape(96, 2, *v.shape[1:]) for k, v in rows.items()})
    result.update(
        signed=signed.reshape(48, 2, 4, 2),
        route=route.reshape(48, 2, 2),
        literal=literal.reshape(48, 2, 4, 2),
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Parameters changed or non-finite response")
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [PINS[6898], PINS[6880 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "block": base.block(net),
            "relativeNorm": src.SCALE[j],
            "ids": ids,
            "prefix": prefix,
            "seconds": perf_counter() - tic,
            "gradientSeconds": mid - start,
            "statusSeconds": last - mid,
            "routeSeconds": pivot - last,
            "literalSeconds": end - pivot,
            "layout": "Per request and display order. Gradients split the two displayed slots. Signed internal and literal logits use --,-+,+-,++ in display order, then A/B. Replay demonstrates one erroneous current response and restoration at one request.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(p) for p in sys.argv[2:]))
