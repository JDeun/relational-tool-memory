"""R6449/50. Joint two-history writes and matched direct learners."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_cause_run as old
import rtm_repair_ordered_capture as src
import rtm_repair_reweight_run as replay
import torch
from torch import nn

io = old.io
PINS = old.PINS
SEEDS = (644801, 644802)
READS = ("post", "swapped", "pureEpisode", "pureRelation")
REPLAY = np.array([0, 1, 2])


def extended(features, parts, base):
    # Posterior action mean = half-difference + signed focus * half-sum.
    x = old.bind(features, parts.mean(-2))
    contrast = (parts[..., 0, :] - parts[..., 1, :]) * 0.5
    contrast = torch.broadcast_to(contrast, (*x.shape[:-1], 2)).float()
    extra = torch.broadcast_to(base, x.shape[:-1]).float()
    return torch.cat([x, contrast, extra[..., None]], -1)


def fit(seed, read, features, raw, v, z, j, dim):
    torch.manual_seed(seed)
    start = perf_counter()
    ix = z["row"][j]
    target = torch.from_numpy(z["target"][j])
    parts = torch.from_numpy(v["part"][z["ids"][j]])
    x = extended(features[ix], parts, raw[ix])
    init = torch.randn(15, dim) * 0.01
    matrix = nn.Parameter(init)
    width = (init.numel() - 1) // 17
    heads = [
        nn.Linear(15, 1),
        nn.Sequential(nn.Linear(15, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    optim = [
        torch.optim.Adam(params, lr=0.003)
        for params in ([matrix], *(m.parameters() for m in heads))
    ]
    losses = []
    for batch in np.arange(len(ix)).reshape(128, 32):
        slot = read(ix[batch])
        tx = x[batch]
        delta = old.bounded(tx @ matrix)
        _, logits = slot.read(old.write(slot, delta))
        margin = old.balance(logits)
        answers = [margin, *[m(tx).ravel().double() for m in heads]]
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
    matrix = matrix.detach()
    return (
        matrix,
        heads,
        {"matrix": matrix.numpy(), "loss": np.array(losses), **params},
        perf_counter() - start,
    )


def cost(net, dim, heads, *, inputs=15):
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
    if n > inputs * dim:
        raise ValueError("External parameter limit")
    return {
        "internalParams": inputs * dim,
        "externalParams": n,
        "internalMAC": inputs * dim + 2 * (tail + 2 * dim),
        "tanhMAC": external,
        "linearMAC": inputs,
    }


@torch.no_grad()
def evaluate(net, tok, read, a, features, raw, v, general, matrix, heads, z):
    t0 = perf_counter()
    parts = torch.from_numpy(v["part"])
    pairs = parts[z["eval"].reshape(-1, 2)]
    pure = parts[v["pure"]][:, None, :].expand(-1, 2, -1)
    all_parts = torch.cat([pairs, pairs.flip(1), pure])
    output = []
    outside = []
    read_seconds = external_time = gap = ratio = 0.0
    samples = []
    logits = []
    restored = []
    for i in range(48):
        slot = read([i])
        gap = max(gap, float((slot.read(slot.x)[1] - slot.raw).abs().max()))

        def execute(x, slot=slot):
            delta = old.bounded(x @ matrix)
            inputs = old.write(slot, delta[:, None, :])
            h, y = slot.read(inputs)
            return h, y[:, 0], delta, inputs

        x = extended(features[i], all_parts, raw[i])
        tic = perf_counter()
        outside.append(torch.stack([head(x[: len(pairs)]).flatten() for head in heads]))
        external_time += perf_counter() - tic
        margins = []
        tic = perf_counter()
        for batch in torch.split(x, 768):
            h, y, _, inputs = execute(batch)
            ratio = max(
                ratio, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max())
            )
            if not torch.isfinite(y).all() or not torch.isfinite(h).all():
                raise ArithmeticError("Nonfinite replay")
            margins.append(old.balance(y))
        read_seconds += perf_counter() - tic
        row = torch.cat(margins)
        output.append(row)
        _, y, delta, _ = execute(x[REPLAY])
        if float((old.balance(y) - row[REPLAY]).abs().max()) > 0.001:
            raise ArithmeticError("Batch mismatch")
        samples.append(delta)
        logits.append(y)
        if i % 8 == 0:
            k = i // 8
            one = replay.correction(v, k)
            two = replay.correction(v, (k + 1) % 6)
            r = np.arange(len(one))
            bit = np.stack([r % 2, (r // 2) % 2])

            def recover(bit, one=one, two=two, r=r, i=i, execute=execute):
                ix = np.stack([one[r, bit[0]], two[r, bit[1]]], -1)
                return execute(extended(features[i], parts[ix], raw[i]))[:2]

            before, by = recover(bit)
            for arm in (0, 1):
                bit[arm] ^= 1
                wrong, wy = recover(bit)
                bit[arm] ^= 1
                after, ay = recover(bit)
                if not torch.equal(before, after) or not torch.equal(by, ay):
                    raise ArithmeticError("Correction failure")
                restored.append(
                    [
                        float((wrong - before).abs().max()),
                        float((wy - by).abs().max()),
                        int((wrong != before).flatten(1).any(1).sum()),
                        int((wy != by).flatten(1).any(1).sum()),
                    ]
                )
        if i % 12 == 11:
            print("read", i + 1, round(perf_counter() - t0, 2), flush=True)
    if gap > 0.001 or ratio > 0.10001 or np.min(restored) <= 0:
        raise ArithmeticError("Failed recovery or read bound")
    delta = torch.stack(samples)
    y = torch.stack(logits).numpy()
    err = old.live(net, tok, slot, a["current"], a["family"], delta, y)
    control = old.old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(old.write(general, delta[:24, 1]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("Inactive path changed")
    margins = torch.stack(output).numpy()
    return {
        "margin": margins[:, :-2].reshape(48, 2, -1),
        "pure": margins[:, -2:],
        "external": torch.stack(outside, 1).numpy(),
        "repair": np.array(restored).reshape(6, 2, 4),
        "sample": y,
        **{"ordinary_" + k: w for k, w in control.items()},
    }, {
        "live": err,
        "gap": gap,
        "ratio": ratio,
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

    a = load(6445, "ordered-data")
    prior = load(6428, "priority-data")
    dev_data = load(6394, "focus-data")
    extra = load(n - 17, "priority-" + name)
    z = load(6448, "ordered-sample")
    v = load(6412, "reweight-channel")
    dev = load(n - 152, "scope-" + name)
    legacy = load(n - 77, "cause-apply-" + name)
    current = load(n, "ordered-" + name)
    meta = json.loads(src.path(root, n, name).read_text())
    former = json.loads(
        (
            root / f"rtm-autoresearch-{n - 152}-prefix-repair-scope-{name}.json"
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
    train, tr = old.build(dev_data, dev, True)
    more, mf = old.build(prior, extra, False)
    held, te = old.build(a, current, False)
    scale = torch.from_numpy(legacy["scale"])
    np.testing.assert_allclose(tr.numpy(), legacy["devFeatures"], atol=1e-10, rtol=0)
    train = {k: np.concatenate([x, more[k]]) for k, x in train.items()}
    tr = torch.cat([tr, mf])
    if len(tr) != len(z["labels"]):
        raise ValueError("Wrong ticket count")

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
            z,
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
            "sources": [
                PINS[k]
                for k in (n - 152, n - 77, n - 17, 6394, 6412, 6428, 6445, n, 6448)
            ],
            "layout": "Joint post-write matrix and external heads by seed. Margin axes after seed are ticket, ordered or swapped, sampled pair. Pure reads use the same fixed positive input twice. Corrections cover each source separately. Dense MACs after shared text reads.",
        },
        {
            "devFeatures": tr.numpy(),
            "devBase": raw.numpy(),
            "features": te.numpy(),
            "base": test.numpy(),
            "scale": scale.numpy(),
            **{k: np.stack([r[k] for r in logs]) for k in logs[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
