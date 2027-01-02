"""R5904/5. Estimate a residual direction from historical display pairs."""

import sys
from pathlib import Path
from time import perf_counter

import rtm_retrieval_writer as previous
import torch

middle = previous.middle
REG = "a99cbd4201b40536fbac2a2a4e2af43687658000"
SOURCE = "5b3f5bdeee96b5e76eef78247af99773bc94df974e53611d01ac9fe7a1256f53"


def validate(pairs, fold):
    if (
        pairs.shape != (64, 2)
        or pairs.dtype != torch.long
        or fold.shape != (224,)
        or fold.dtype != torch.long
    ):
        raise ValueError("Expected two historical displays per item")
    if (
        not torch.equal(pairs.flatten().sort().values, torch.where(fold < 16)[0])
        or (fold > 16).any()
        or not torch.equal(
            fold[pairs], torch.arange(16).repeat_interleave(8).view(64, 2)
        )
    ):
        raise ValueError("Pair overlap, evaluation label or wrong tool")


def unit(x):
    size = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Unidentifiable direction")
    return x / size


def directions(dev):
    if dev.ndim != 2 or dev.shape[0] != 128 or dev.dtype != torch.float32:
        raise ValueError("Missing training pairs")
    diff = unit(dev[::2].double() - dev[1::2].double())
    group = torch.arange(64) // 4
    return unit(torch.stack([diff[group != i].mean(0) for i in range(17)])).float()


def writer(theta, header, saved, fold, d, states, *, scale=0.05):
    baseline = previous.writer(theta, header, saved, scale=scale)

    def make(rows, ids, active):
        inner, allowed = baseline(rows, ids, active)
        vector = d[fold[rows]]

        def apply(h, keys, head_reference, mask):
            last = h[:, -1].float()
            if torch.isnan(states[rows]).all():
                states[rows] = last
            elif not torch.equal(states[rows], last):
                raise ValueError("Changed pre-write input")
            return inner(h, keys, vector, mask)

        return apply, allowed

    return make


def attend(net, tok, name, text, labels, *, scale=0.05):
    x = dict(text)
    pairs = torch.as_tensor(x.pop("trainPairs"))
    fold = torch.as_tensor(x.pop("fold"))
    validate(pairs, fold)
    for model in ("qwen", "gemma"):
        w = x.pop(model + "Theta")
        head = x.pop(model + "Header")
        if model == name:
            theta = torch.as_tensor(w, dtype=torch.float64)
            header = torch.as_tensor(head, dtype=torch.long)
    if theta.shape != (224, 3):
        raise ValueError("Missing retrieval coefficients")
    layers = net.model.language_model.layers
    start = perf_counter()
    h, _ = middle.trace(
        tok, x["direct"][pairs.flatten().numpy()], layers[len(layers) // 2], net
    )
    dev = h.float()
    d = directions(dev)
    seconds = perf_counter() - start
    print("development", len(dev), seconds, flush=True)
    states = torch.full((224, d.shape[1]), torch.nan, dtype=torch.float32)
    saved = torch.full((224,), torch.nan, dtype=torch.float64)
    m, v = middle.attend(
        net,
        tok,
        name,
        x,
        labels,
        make_writer=writer(theta, header, saved, fold, d, states, scale=scale),
    )
    if not torch.isfinite(saved).all() or not torch.isfinite(states).all():
        raise ValueError("Incomplete trace")
    v["headReference"] = v.pop("value")
    return {
        **m,
        "scale": scale,
        "write": "answer prompt token only",
        "direction": "mean unit development contrasts",
        "fitSeconds": seconds,
        "directionBytes": d[0].numel() * d.element_size(),
    }, {
        **v,
        "signal": saved.numpy(),
        "devH": dev.numpy(),
        "lastH": states.numpy(),
        "directions": d.numpy(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    _, name, model, data, out = sys.argv
    n = {"qwen": 5904, "gemma": 5905}[name]
    middle.run.run(
        name,
        Path(model),
        Path(data),
        Path(out),
        kind="attention",
        func=attend,
        registered=(n, REG),
        source=SOURCE,
    )
