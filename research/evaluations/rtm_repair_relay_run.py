"""R6755/56. Exercise the two writes separately and jointly before any training."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoints
import rtm_repair_relay_data as src
import torch
from rtm_repair_relay_reader import Relay
from rtm_repair_relay_spans import masks

REG, io, PINS = src.REG, src.io, src.PINS
MODELS = {"qwen": 6755, "gemma": 6756}
ARMS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def unit(x):
    z = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(z).all() or (z == 0).any():
        raise ValueError("Degenerate gradient")
    return x / z


def difference(z):
    return z[:, 0] - z[:, 1]


@torch.enable_grad()
def directions(reader, order):
    r = torch.zeros_like(reader.x, requires_grad=True)
    e = r.new_zeros((len(r), 2, reader.heads, reader.width), requires_grad=True)
    logits, mass, _ = reader.read(r, e)
    dm = difference(mass).mean(-1)
    (dr,) = torch.autograd.grad(dm.sum(), r, retain_graph=True)
    # Derivatives below keep display orientation. Only the experience probe is
    # aligned to the canonical first option at construction.
    gr, ge = torch.autograd.grad(difference(logits).sum(), (r, e))
    relation = unit(dr) * (0.05 * reader.x.norm(dim=-1, keepdim=True))
    orient = (1 - 2 * order)[:, None, None, None] * r.new_tensor([1.0, -1.0])[
        None, :, None, None
    ]
    episode = unit(ge) * orient * (0.05 * reader.value_scale[:, None, :, None])
    slope = torch.stack(
        (
            (gr.double() * relation.double()).sum(1),
            (ge.double() * episode.double()).sum((1, 2, 3)),
        ),
        1,
    )
    return relation, episode, slope


def discrepancy(first, second):
    return torch.stack(
        [(a - b).abs().flatten(1).amax(1) for a, b in zip(first, second, strict=True)],
        1,
    )


@torch.no_grad()
def measure(reader, order, full):
    r, e, slope = directions(reader, order)
    arms = [reader.read(i * r, j * e) for i, j in ARMS]
    logits = torch.stack([a[0] for a in arms], 1)
    mass = torch.stack([a[1] for a in arms], 1)
    controls = []
    restored = []
    for i, j in ARMS[5:]:
        controls.append(reader.read(i * r, j * e, fixed=mass[:, 0])[0])
        # Inject the negated state, then restore both inputs with the same cache.
        reader.read(-i * r, -j * e)
        restored.append(reader.read(i * r, j * e)[0])
    values = {
        "base": reader.base,
        "logits": logits,
        "mass": mass,
        "slope": slope,
        "fixed": torch.stack(controls, 1),
        "restore": torch.stack(restored, 1),
        "relation": r,
        "episode": e,
        "inputNorm": reader.x.norm(dim=-1),
        "valueScale": reader.value_scale,
    }
    if full:
        live = []
        for k in (0, 1, 3, 5, 0):
            i, j = ARMS[k]
            live.append(discrepancy(arms[k], reader.live(i * r, j * e)))
        values["live"] = torch.stack(live, 1)
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite probe values")
    return {k: v.cpu().numpy() for k, v in values.items()}


def run(name, model, root, out):
    tic = perf_counter()
    torch.set_num_threads(4)
    n = MODELS[name]
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    f = root / src.DEST.name
    a = io.load(f, PINS[6754])
    ref = n - 82
    origin = root / f"rtm-autoresearch-{ref}-prefix-repair-crossbody-{name}.json"
    if io.sha(origin) != PINS[ref] or json.loads(f.read_text())["registration"] != REG:
        raise ValueError("Changed reference")
    known = json.loads(origin.read_text())
    net, tok, rev, mapped = checkpoints.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != known["revision"]
    ):
        raise ValueError("Unexpected checkpoint")
    ids, prefix = checkpoints.alternatives(tok)
    versions = [p._version for p in net.parameters()]
    result = {}
    seen = []
    # Keep full checks separate to avoid checking arbitrary same-length displays.
    for first, stop in ((0, 8), (8, 48)):
        for ix, tokens in checkpoints.batches(tok, a["prompt"][first:stop]):
            indices = np.array(ix) + first
            seen.extend(indices)
            order = a["order"][indices]
            mask = masks(tok, a["prompt"][indices], order, tokens)
            reader = Relay(net, name, tokens, mask, ids)
            rows = measure(reader, torch.from_numpy(order), first == 0)
            rows["maskCount"] = mask.sum(-1).numpy()
            rows["tokens"] = np.full(len(indices), tokens.shape[1])
            rows["kv"] = np.tile(reader.kv_shape[1:], (len(indices), 1))
            for k, v in rows.items():
                if k not in result:
                    result[k] = np.empty(
                        (8 if k == "live" else 48, *v.shape[1:]), dtype=v.dtype
                    )
                result[k][indices] = v
            print(
                "record", len(seen), "/ 48", round(perf_counter() - tic, 2), flush=True
            )
    np.testing.assert_array_equal(np.sort(seen), np.arange(48))
    if [p._version for p in net.parameters()] != versions:
        raise ValueError("Weights changed")
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "sources": [PINS[ref], PINS[6754]],
            "seconds": perf_counter() - tic,
            "arms": ARMS,
            "ids": ids,
            "prefix": prefix,
            "heads": reader.heads,
            "width": reader.width,
            "layout": "Unbalanced display logits by arm. Slopes are directional derivatives of raw A-B at zero. Fixed holds only the masses for the value contribution constant. Restore follows a sign inversion for each joint setting. Live compares zero, relation, experience, joint, restored zero with full sequences on the first eight displays. Error axes are logits, masses, final block input. KV records stored heads, length and width.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
