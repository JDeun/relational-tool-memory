"""R6398/99. Train for the post-write answer with a learnable base-margin feature."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_cause_run as old
import rtm_repair_focus_capture as src
import torch
from torch import nn

io = old.io
PINS = old.PINS
SEEDS = (639401, 639402)
READS = ("post", "differenceTrained", "dropBaseFeature", "legacy")
REPLAY = np.array([0, 1, 2])


def extended(features, parts, base):
    x = old.bind(features, parts)
    extra = torch.broadcast_to(base, x.shape[:-1]).float()
    return torch.cat([x, extra[..., None]], -1)


def fit(seed, read, features, raw, v, z, j, dim):
    torch.manual_seed(seed)
    start = perf_counter()
    ix = z["row"][j]
    target = torch.from_numpy(z["target"][j])
    parts = torch.from_numpy(v["part"][z["partIndex"][j]])
    x = extended(features[ix], parts, raw[ix])
    init = torch.randn(13, dim) * 0.01
    matrices = [nn.Parameter(init.clone()) for _ in range(2)]
    width = (init.numel() - 1) // 15
    heads = [
        nn.Linear(13, 1),
        nn.Sequential(nn.Linear(13, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    optim = [
        torch.optim.Adam(params, lr=0.003)
        for params in ([matrices[0]], [matrices[1]], *(m.parameters() for m in heads))
    ]
    losses = []
    for batch in np.arange(len(ix)).reshape(128, 32):
        slot = read(ix[batch])
        tx = x[batch]
        delta = old.bounded(tx @ torch.stack(matrices))
        _, logits = slot.read(old.write(slot, delta))
        margin = old.balance(logits)
        answers = [
            margin[0],
            margin[1] - old.balance(slot.raw),
            *[m(tx).ravel().double() for m in heads],
        ]
        loss = torch.stack(
            [
                nn.functional.binary_cross_entropy_with_logits(a, target[batch])
                for a in answers
            ]
        )
        if not torch.isfinite(loss).all():
            raise ArithmeticError("Unstable training")
        for opt in optim:
            opt.zero_grad()
        loss.sum().backward()
        for opt in optim:
            opt.step()
        losses.append(loss.detach().numpy())
    params = {
        f"ext{h}_{k}": p.detach().numpy()
        for h, m in enumerate(heads)
        for k, p in m.state_dict().items()
    }
    matrix = torch.stack(matrices).detach()
    return (
        matrix,
        heads,
        {"matrix": matrix.numpy(), "loss": np.array(losses), **params},
        perf_counter() - start,
    )


def cost(net, dim, heads):
    block = net.model.language_model.layers[-1]
    # Report scalar multiply-accumulates for one decision after shared prompts.
    # Two displayed orders share a single projected direction.
    layers = [block.mlp]
    if getattr(block, "hidden_size_per_layer_input", 0):
        layers.extend([block.per_layer_input_gate, block.per_layer_projection])
    tail = sum(
        m.weight.numel()
        for layer in layers
        for m in layer.modules()
        if isinstance(m, nn.Linear)
    )
    if tail <= 0:
        raise ValueError("No dense tail")
    external = sum(
        m.weight.numel() for m in heads[1].modules() if isinstance(m, nn.Linear)
    )
    n = sum(p.numel() for p in heads[1].parameters())
    if n > 13 * dim:
        raise ValueError("External parameter limit")
    return {
        "internalParams": 13 * dim,
        "externalParams": n,
        "internalMAC": 13 * dim + 2 * (tail + 2 * dim),
        "tanhMAC": external,
        "linearMAC": 13,
    }


@torch.no_grad()
def evaluate(net, tok, read, a, features, raw, v, general, matrix, heads, legacy):
    t0 = perf_counter()
    parts = torch.from_numpy(v["part"])
    x = extended(features[:, None], parts[None], raw[:, None])
    tic = perf_counter()
    outside = torch.stack([m(x).squeeze(-1) for m in heads])
    external_time = perf_counter() - tic
    no_base = matrix[0].clone()
    no_base[-1] = 0
    padded = torch.cat([legacy, torch.zeros_like(legacy[:1])])
    bank = torch.stack([*matrix, no_base, padded])
    gap = ratio = 0.0
    restored = []
    logits = []
    snapshot = []
    read_seconds = 0.0
    for i in range(48):
        slot = read([i])
        tic = perf_counter()
        delta = old.bounded(x[i] @ bank)
        inputs = old.write(slot, delta[:, :, None, :])
        h, y = slot.read(inputs)
        read_seconds += perf_counter() - tic
        if not torch.isfinite(y).all() or not torch.isfinite(h).all():
            raise ArithmeticError("Nonfinite replay")
        gap = max(gap, float((slot.read(slot.x)[1] - slot.raw).abs().max()))
        ratio = max(ratio, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max()))
        if i % 8 == 0:
            ctx = np.arange(128) * 30 + i // 8
            act = np.arange(128) % 8
            reply = np.arange(128) // 8 % 2

            def lookup(bit, ctx=ctx, act=act, i=i, slot=slot):
                ix = v["index"][0, 1 + 2 * act + bit, ctx]
                values = extended(features[i], parts[ix], raw[i])
                return slot.read(
                    old.write(slot, old.bounded(values @ matrix[0])[:, None, :])
                )

            before, by = lookup(reply)
            reply ^= 1
            wrong, wy = lookup(reply)
            reply ^= 1
            again, ay = lookup(reply)
            if not torch.equal(before, again) or not torch.equal(by, ay):
                raise ValueError("Receipt replay")
            restored.append(
                [float((wrong - before).abs().max()), float((wy - by).abs().max())]
            )
        snapshot.append(delta[0, REPLAY])
        logits.append(y[:, :, 0])
    if gap > 0.001 or ratio > 0.10001 or np.min(restored) <= 0:
        raise ValueError("Invalid adapter")
    y = torch.stack(logits, 1)
    delta = torch.stack(snapshot)
    control = old.old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(old.write(general, delta[:24, 1]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("General path changed")
    err = old.live(
        net, tok, slot, a["current"], a["family"], delta, y[0, :, REPLAY].numpy()
    )
    return {
        "margin": old.balance(y).numpy(),
        "external": outside.numpy(),
        "repair": np.array(restored),
        "sample": y[0, :, REPLAY].numpy(),
        **{"ordinary_" + k: w for k, w in control.items()},
    }, {
        "ratio": ratio,
        "gap": gap,
        "live": err,
        "seconds": perf_counter() - t0,
        "bankSeconds": read_seconds,
        "externalSeconds": external_time,
    }


def run(name, model, root, out):
    t = perf_counter()
    torch.set_num_threads(4)
    n = src.MODELS[name]
    dest = src.path(out, n + 3, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    a = load(6394, "focus-data")
    z = load(6397, "focus-train")
    v = load(6383, "transfer-channel")
    dev = load(n - 101, "scope-" + name)
    legacy = load(n - 26, "cause-apply-" + name)
    current = load(n, "focus-" + name)
    meta = json.loads(src.path(root, n, name).read_text())
    former = json.loads(
        (
            root / f"rtm-autoresearch-{n - 101}-prefix-repair-scope-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != former["revision"]
        or meta["question"] != former["question"]
    ):
        raise ValueError("Wrong revision")
    versions = [p._version for p in net.parameters()]
    train, tr = old.build(a, dev, True)
    held, te = old.build(a, current, False)
    scale = torch.from_numpy(legacy["scale"])
    np.testing.assert_allclose(tr.numpy(), legacy["devFeatures"], atol=1e-10, rtol=0)

    def reader(data):
        def read(ix):
            return old.old.adapter.TwoWrites(
                net, name, {k: v[ix] for k, v in data.items()}, meta
            )

        return read

    general = old.old.adapter.TwoWrites(
        net,
        name,
        {
            k: current[k][-48:].reshape(24, 2, current[k].shape[-1])
            for k in old.old.FIELDS
        },
        meta,
    )
    raw, test = [
        old.balance(torch.from_numpy(r["logits"]).double()) for r in (train, held)
    ]
    dim = held["mlpInput"].shape[-1]
    logs = []
    checks = []
    for j, seed in enumerate(SEEDS):
        matrix, heads, params, elapsed = fit(
            seed, reader(train), (tr / scale).clamp(-3, 3), raw, v, z, j, dim
        )
        print("fit", seed, elapsed, flush=True)
        log, check = evaluate(
            net,
            tok,
            reader(held),
            a,
            (te / scale).clamp(-3, 3),
            test,
            v,
            general,
            matrix,
            heads,
            torch.from_numpy(legacy["matrix"][j]),
        )
        logs.append({**params, **log})
        checks.append({"seed": seed, "fitSeconds": elapsed, **check})
        print(name, checks[-1], flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed model")
    io.save(
        dest,
        {
            "run": n + 3,
            "registration": src.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - t,
            "details": checks,
            "reads": READS,
            "cost": cost(net, dim, heads),
            "sources": [PINS[k] for k in (n - 101, n - 26, 6383, 6394, n, 6397)],
            "layout": "Matrices by seed, post or change objective, input, hidden. Raw displayed margins by seed, bank, report, unique write. External two controls and post replay sample. MACs count extra dense operations, excluding shared features and elementwise operations. Timings cover four inner variants and two external heads on different batch shapes.",
        },
        {
            "features": te.numpy(),
            "base": test.numpy(),
            "scale": scale.numpy(),
            **{k: np.stack([r[k] for r in logs]) for k in logs[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
