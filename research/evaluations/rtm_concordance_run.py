"""R5923/24. Use learned residuals and an active key assignment at the middle block."""

import sys
from pathlib import Path
from time import perf_counter

import rtm_concordance_gradient as gradient
import rtm_retrieval_writer as memory
import torch

middle = memory.middle
SOURCE = "be586e83d341fb0d513ddedc525eac31d16966b320ca29b67ad51454b9a2f065"
REG = "d6aeb0ebfafdf71b252803f2938726407e5b9433"
PARAMS = ("normal", "size", "residual", "proxy", "heading", "theta", "contrast")


def terms(t, last, params):
    h = last.double()
    cosine = (h @ params["contrast"]) / h.norm(dim=-1)
    mean, sd, scale = params["normal"]
    c = ((cosine - mean) / sd).clamp(-3.0, 3.0)
    f = torch.stack((t, t * t.abs(), t * c.abs(), t * c.square()), -1)
    u = scale * ((f / params["size"]) @ params["residual"]).clamp(-1.0, 1.0)
    b = params["proxy"][0] + params["proxy"][1] * c
    return cosine, c, u, b


def writer(params, d, k, lasts, signals):
    if not (torch.isfinite(d).all() and k > 0 and k < float("inf")):
        raise ValueError("Missing sensitivity")
    heading = params["heading"]
    n = len(heading)

    def make(rows, ids, active, reference):
        if not torch.equal(ids[:, :n], heading.expand(len(ids), n)):
            raise ValueError("Changed prefix")
        if (reference[:, 0] == reference[:, 1]).all(-1).any():
            raise ValueError("Ambiguous error keys")
        writable = torch.zeros_like(active)
        writable[:, -1] = True

        def apply(h, keys, unused, mask):
            # Compare to the two immutable key identities, never the call index.
            same = (keys == reference).all(dim=(1, 2))
            flipped = (keys == reference.flip(1)).all(dim=(1, 2))
            if not torch.all(same ^ flipped):
                raise ValueError("Unknown role assignment")
            sigma = 2 * same.double() - 1
            alpha = middle.core.read_weights(h, keys, mask)
            z = memory.signal(alpha, mask, n, params["theta"].expand(len(rows), 3))
            last = h[:, -1].float()
            cosine, c, u, b = terms(z.tanh(), last, params)
            # Swapping the keys already switches the sign of u.
            request = u + (sigma - 1) * b
            cap = 0.05 * last.double().norm(dim=-1)
            step = (request / k).clamp(-cap, cap)
            out = h.clone()
            out[:, -1] = (last + step[:, None].float() * d).to(h.dtype)
            if torch.isnan(lasts[rows]).all():
                lasts[rows] = last
            elif not torch.equal(last, lasts[rows]):
                raise ValueError("Changed pre-write state")
            parts = torch.stack([z, cosine, c, u, b, request, step], dim=-1)
            if not torch.isfinite(parts).all():
                raise ValueError("Invalid training fit or state")
            index = flipped.long()
            before = signals[rows, index]
            if not torch.all(torch.isnan(before) | (before == parts)):
                raise ValueError("Changed relation response")
            signals[rows, index] = parts
            return out, alpha

        return apply, writable

    return make


def attend(net, tok, name, text, labels):
    x = dict(text)
    train = x.pop("practice")
    mask = x.pop("gradientMask")
    if (
        train.shape != (128,)
        or mask.shape != (128,)
        or mask.dtype.kind != "b"
        or mask.sum() != 64
        or set(train) & set(x["direct"])
    ):
        raise ValueError("Disjoint training displays required")
    for model in ("qwen", "gemma"):
        values = {k: torch.from_numpy(x.pop(model + k)) for k in PARAMS}
        if model == name:
            params = values
    layers = net.model.language_model.layers
    start = perf_counter()
    fit = gradient.fit(net, tok, train[mask], layers[len(layers) // 2], labels)
    k = float(fit["sensitivity"])
    d = torch.from_numpy(fit["direction"])
    seconds = perf_counter() - start
    print("training derivatives", len(fit["grad"]), seconds, flush=True)
    last = torch.full((224, len(d)), torch.nan, dtype=torch.float32)
    signals = torch.full((224, 2, 7), torch.nan, dtype=torch.float64)
    m, v = middle.attend(
        net, tok, name, x, labels, linked_writer=writer(params, d, k, last, signals)
    )
    if not torch.isfinite(signals).all() or not torch.isfinite(last).all():
        raise ValueError("Incomplete role trace")
    for j in (0, 3):
        if not torch.equal(signals[:, 0, j], -signals[:, 1, j]):
            raise ValueError("Role change did not reverse retrieval")
    v["headReference"] = v.pop("value")
    return {
        **m,
        "fitSeconds": seconds,
        "write": "role-dependent final position",
        "scale": 0.05,
        "directionBytes": d.numel() * d.element_size(),
        "trace": "display,initial or reversed role,[signal,cosine,standardized cosine,signed residual,proxy margin,requested change,applied step]",
    }, {
        **v,
        **fit,
        "lastH": last.numpy(),
        "roleTrace": signals.numpy(),
        "signal": signals[:, 0, 0].numpy(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    _, name, model, data, out = sys.argv
    n = {"qwen": 5923, "gemma": 5924}[name]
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
