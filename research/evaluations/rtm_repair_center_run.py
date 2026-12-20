"""R6287/88. Remove historical order bias inside the frozen residual stream."""

import json
import sys
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_center_capture as cap
import torch
from rtm_prefix_locks import PINS

old = cap.old
io = cap.io
balance = old.adapter.balance


def offset(anchor, residual):
    # Four old statements per family, equally weighted across both behaviors.
    bias = (anchor[..., 0, :] - anchor[..., 1, :]).mean((1, 2)) * 0.5
    direction = bias[:, None] * torch.tensor([-1.0, 1.0])[:, None]
    size = direction.norm(dim=-1).clamp_min(1e-9)
    factor = (0.1 * residual.norm(dim=-1) / size).clamp_max(1.0)
    return direction * factor[..., None]


def normalizer(net, name):
    block = net.model.language_model.layers[-1]
    return (
        block.pre_feedforward_layernorm
        if name == "gemma"
        else block.post_attention_layernorm
    )


@torch.no_grad()
def live(net, tok, name, w, prompts, family, shift, z, d, ref):
    # Modify only the final position of a temporary activation. Both the
    # residual branch and its normalization must see the identical value.
    rows = np.repeat([np.flatnonzero(family == f)[0] for f in range(6)], 4)
    order = np.arange(len(rows)) % 2
    case = np.tile([1, 1, 2, 2], 6)
    block = net.model.language_model.layers[-1]
    errors = []
    for ix, tokens in old.capture.read.batches(tok, prompts[rows, order]):

        def adjust(module, args, ix=ix):
            args[0][:, -1].add_(shift[rows[ix], order[ix]])

        def apply(module, args, ix=ix):
            x = args[0].clone()
            delta = z[rows[ix], case[ix]].float() @ d
            x[:, -1] += (
                0.1
                * x[:, -1].norm(dim=-1, keepdim=True)
                * w.order[order[ix], None]
                * delta
            )
            return (x, *args[1:])

        with (
            normalizer(net, name).register_forward_pre_hook(adjust),
            block.mlp.register_forward_pre_hook(apply),
        ):
            values = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, w.ids]
                .numpy()
            )
        errors.append(abs(values - ref[rows[ix], case[ix], order[ix]]).max())
    if not np.isfinite(errors).all() or max(errors) > 0.001:
        raise ValueError("Live residual mismatch", errors)
    return [len(rows), float(max(errors))]


@torch.no_grad()
def evaluate(net, name, w, shift, sign, scale, trust, d):
    w.r = w.r + shift
    w.x = normalizer(net, name)(w.r)
    w.norm = w.x.norm(dim=-1)
    _, base = w.read(w.x)
    margin = balance(base)
    weights = torch.stack([trust, 1 - trust], 1)
    z = (margin / scale).tanh()[:, None, None, None] * sign[:, :, None] * weights
    output = []
    states = []
    limit = 0.0
    for i in range(48):
        # Read one prompt pair against all 256 combinations. Tail.resume
        # takes the residual in the batch dimension.
        slot = copy(w)
        for key in ("r", "g", "x", "norm"):
            setattr(slot, key, getattr(w, key)[i : i + 1])
        inputs = old.write(slot, z[i, :, :, None], d)
        h, y = slot.read(inputs)
        if not y.isfinite().all():
            raise ArithmeticError("Invalid tail logits")
        index = torch.arange(64) ^ 1
        damaged = old.write(slot, z[i][:, index, None], d)
        restored = old.write(slot, z[i][:, index][:, index, None], d)
        if not torch.equal(inputs[:, index], damaged) or not torch.equal(
            restored, inputs
        ):
            raise ValueError("Invalid edit")
        rh, ry = slot.read(restored)
        if not torch.equal(rh, h) or not torch.equal(ry, y):
            raise ValueError("Inexact correction")
        if i % 8 == 0:
            states.append(h[:, 0, 0])
        output.append(y[:, :, 0])
        limit = max(limit, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max()))
    return base, torch.stack(output), torch.stack(states), z, limit


@torch.no_grad()
def run(name, model, root, out):
    torch.set_num_threads(4)
    n = cap.MODELS[name]
    dest = out / f"rtm-autoresearch-{n + 3}-prefix-repair-center-apply-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def fetch(number, label):
        return io.load(
            root / f"rtm-autoresearch-{number}-prefix-repair-{label}.json", PINS[number]
        )

    start = perf_counter()
    a = fetch(6283, "center-data")
    v = fetch(n, "center-" + name)
    m = fetch(6286, "center-calibrate")
    t = fetch(6274, "stream-train")
    fit = fetch(n - 21, "credit-" + name)
    prev = fetch(n - 12, "stream-" + name)
    meta = json.loads(
        (root / f"rtm-autoresearch-{n}-prefix-repair-center-{name}.json").read_text()
    )
    net, tok, rev, mapped = old.capture.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
    ):
        raise ValueError("Backbone changed")
    versions = [p._version for p in net.parameters()]

    def reader():
        return old.adapter.TwoWrites(
            net,
            name,
            {k: v[k].reshape(48, 2, v[k].shape[-1]) for k in old.FIELDS},
            meta,
        )

    def gather(key):
        return torch.from_numpy(m[name + "_" + key][a["family"]])

    w = reader()
    center = offset(gather("residual"), w.r)
    used = float((center.norm(dim=-1) / w.r.norm(dim=-1)).max())
    if used > 0.10001:
        raise ValueError("Residual limit")
    general = old.adapter.TwoWrites(
        net,
        name,
        {k: prev[k][-48:].reshape(24, 2, prev[k].shape[-1]) for k in old.FIELDS},
        meta,
    )
    control = general.read(general.x)[1]
    gap = float((control - general.raw).abs().max())
    if gap > 0.001 or not torch.equal(general.raw.argmax(-1), control.argmax(-1)):
        raise ValueError("General control")
    stats = []
    rows = []
    for j, seed in enumerate((627103, 627104)):
        trust = torch.from_numpy(t["probability"][j, 0])
        direction = torch.from_numpy(fit["directions"][j])
        results = []
        for adjust in (center, torch.zeros_like(center)):
            base, y, h, z, ratio = evaluate(
                net,
                name,
                reader(),
                adjust,
                gather("sign"),
                gather("scale"),
                trust,
                direction,
            )
            if ratio > 0.10001:
                raise ValueError("Injection limit")
            results.append(
                {"base": base.numpy(), "logits": y.numpy(), "hidden": h.numpy()}
            )
        c = (3, 60)[j]
        # Reconstruct active trust signals for the live centered rows.
        margin = balance(torch.from_numpy(results[0]["base"]))
        z = (
            (margin / gather("scale")).tanh()[:, None, None]
            * gather("sign")
            * torch.stack([trust[c], 1 - trust[c]])
        )
        err = live(
            net,
            tok,
            name,
            w,
            a["current"],
            a["family"],
            center,
            z,
            direction,
            results[0]["logits"][:, :, c],
        )
        off = float(abs(results[1]["base"] - w.raw.numpy()).max())
        if off > 0.001:
            raise ValueError("Unshifted residual")
        stats.append({"seed": seed, "live": err, "off": off, "history": c})
        rows.append({k: np.stack([r[k] for r in results]) for k in results[0]})
        print(name, stats[-1], perf_counter() - start, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Weight change")
    io.save(
        dest,
        {
            "run": n + 3,
            "registration": cap.REG,
            "name": name,
            "sources": [PINS[i] for i in (6283, n, 6286, 6274, n - 21, n - 12)],
            "revision": rev,
            "seconds": perf_counter() - start,
            "mapped": mapped,
            "details": stats,
            "generalGap": gap,
            "residualRatio": used,
            "layout": "Seed, intervention (centered, original), new prompt, history linkage, six-bit sequence, order, A/B. Base omits linkage and sequence, hidden at stride 8 and sequence zero.",
        },
        {
            "shift": center.numpy(),
            "ordinary": control.numpy(),
            **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
