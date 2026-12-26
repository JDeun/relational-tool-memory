"""R6517/18. Factor agreement masking and a training-only reversal loss."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_equivariant_capture as src
import rtm_repair_ordered_run as prior
import rtm_repair_routing_probe as probe
import torch
from rtm_repair_routing_run import loaded, route
from torch import nn

old = prior.old
replay = prior.replay
VERSIONS = ("joint", "base", "mask", "penalty")
REPLAY = prior.REPLAY
SEEDS = prior.SEEDS
PINS = prior.PINS
io = prior.io


def check_blocks(tickets, ids, reverse, target):
    rows = tickets.reshape(-1, 4)
    if not (rows == rows[:, :1]).all():
        raise ValueError("Mismatched tickets in reversal block")
    a = ids.reshape(-1, 4, 2)
    np.testing.assert_array_equal(a[:, ::-1], reverse[a])
    for j, flip in enumerate((2, 1)):
        wanted = a.copy()
        wanted[..., j] = reverse[a[..., j]]
        np.testing.assert_array_equal(a[:, np.arange(4) ^ flip], wanted)
    t = target.reshape(-1, 4)
    np.testing.assert_allclose(t + t[:, ::-1], 1.0, atol=1e-12, rtol=0)


def extended(features, parts, base, mask):
    x = prior.extended(features, parts, base)
    if mask:
        evidence = parts.sum(-1)
        same = evidence[..., 0] * evidence[..., 1] < 0
        x[..., :12] = torch.where(same[..., None], 0.0, x[..., :12])
    return x


def objective(scores, target, penalize):
    loss = nn.functional.binary_cross_entropy_with_logits(scores, target)
    if penalize:
        row = scores.reshape(-1, 4)
        even = (row + row.flip(-1)) * 0.5
        loss = loss + 0.5 * even.square().mean()
    return loss


def fit(seed, read, features, raw, v, z, j, dim, mask, penalize, *, encode=extended):
    torch.manual_seed(seed)
    start = perf_counter()
    ix = z["row"][j]
    target = torch.from_numpy(z["target"][j])
    parts = torch.from_numpy(v["part"][z["ids"][j]])
    check_blocks(ix, z["ids"][j], v["reverse"], z["target"][j])
    x = encode(features[ix], parts, raw[ix], mask)
    inputs = x.shape[-1]
    init = torch.randn(inputs, dim) * 0.01
    matrix = nn.Parameter(init)
    width = (init.numel() - 1) // (inputs + 2)
    heads = [
        nn.Linear(inputs, 1),
        nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, 1)),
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
        loss = torch.stack([objective(a, target[batch], penalize) for a in answers])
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


@torch.no_grad()
def evaluate(net, tok, read, a, features, raw, v, general, matrix, heads, z, mask):
    t0 = perf_counter()
    parts = torch.from_numpy(v["part"])
    pairs = parts[z["eval"].reshape(-1, 2)]
    pure = parts[v["pure"]][:, None, :].expand(-1, 2, -1)
    all_parts = torch.cat([pairs, pure])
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

        x = extended(features[i], all_parts, raw[i], mask)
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
                return execute(extended(features[i], parts[ix], raw[i], mask))[:2]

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
        "margin": margins[:, :-2].reshape(48, 1, len(pairs)),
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

    a = load(6513, "equivariant-data")
    earlier = load(6428, "priority-data")
    dev_data = load(6394, "focus-data")
    extra = load(n - 85, "priority-" + name)
    z = load(6516, "equivariant-sample")
    v = load(6412, "reweight-channel")
    dev = load(n - 220, "scope-" + name)
    legacy = load(n - 47, "routing-apply-" + name)
    weights = load(6465, "routing-probe")
    current = load(n, "equivariant-" + name)
    meta = json.loads(src.path(root, n, name).read_text())
    former = json.loads(
        (
            root / f"rtm-autoresearch-{n - 220}-prefix-repair-scope-{name}.json"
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
    more, mf = old.build(earlier, extra, False)
    held, te = old.build(a, current, False)
    scale = torch.from_numpy(legacy["scale"])
    np.testing.assert_allclose(
        tr.numpy(), legacy["devFeatures"][:96], atol=1e-10, rtol=0
    )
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
    np.testing.assert_allclose(tr.numpy(), legacy["devFeatures"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        raw.numpy(),
        load(n - 65, "ordered-apply-" + name)["devBase"],
        atol=1e-10,
        rtol=0,
    )
    coef = weights["coef_" + name]
    gate = probe.predict(probe.design(current, False), coef)
    train_features = route((tr / scale).clamp(-3, 3), weights["train_" + name])
    original = (te / scale).clamp(-3, 3)
    held_features = route(original, gate)
    results = {}
    metadata = {}
    for label in VERSIONS:
        mask = label in ("joint", "mask")
        penalize = label in ("joint", "penalty")
        logs = []
        checks = []
        for j, seed in enumerate(SEEDS):
            if label == "base":
                matrix, heads = loaded(legacy, j)
                params = {"matrix": matrix.numpy()}
                elapsed = 0.0
            else:
                matrix, heads, params, elapsed = fit(
                    seed,
                    reader(train),
                    train_features,
                    raw,
                    v,
                    z,
                    j,
                    dim,
                    mask,
                    penalize,
                )
            print("fit", label, seed, elapsed, flush=True)
            log, check = evaluate(
                net,
                tok,
                reader(held),
                a,
                held_features,
                test,
                v,
                general,
                matrix,
                heads,
                z,
                mask,
            )
            checks.append({"seed": seed, "fitSeconds": elapsed, **check})
            logs.append({**params, **log})
            print(name, label, checks[-1], flush=True)
        metadata[label] = checks
        results.update(
            {label + "_" + k: np.stack([r[k] for r in logs]) for k in logs[0]}
        )
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed model")
    cost = prior.cost(net, dim, heads)
    cost["probeMAC"] = len(coef) - 1
    cost["probeParams"] = len(coef)
    io.save(
        dest,
        {
            "run": n + 3,
            "registration": src.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - t,
            "details": metadata,
            "cost": cost,
            "sources": [
                PINS[k]
                for k in (
                    n - 220,
                    n - 85,
                    n - 65,
                    n - 47,
                    6394,
                    6412,
                    6428,
                    6513,
                    n,
                    6465,
                    6516,
                )
            ],
            "layout": "Prefixes joint, base, mask and penalty for trained variants. Base uses frozen R6467/68 weights, same routed data. Each version reads each action once. Recovery and full forward verification are diagnostics.",
        },
        {
            "gate": gate,
            "devFeatures": tr.numpy(),
            "features": te.numpy(),
            "base": test.numpy(),
            "scale": scale.numpy(),
            **results,
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
