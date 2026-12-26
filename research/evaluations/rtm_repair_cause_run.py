"""R6369/70. Use interventions to write separate relational and episode increments."""

import json
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_cause_capture as source
import torch
from rtm_prefix_locks import PINS
from rtm_repair_offset_run import balance, bounded, cap, io, live, old, write
from torch import nn

SEEDS = (636402, 636403)
ARMS = ("joint", "episode", "relation", "skip", "damaged")


def build(a, v, dev):
    family = a["dev_family" if dev else "family"]
    n = len(family)
    order = np.arange(4 * n).reshape(n, 2, 2) if dev else None

    def split(k):
        values = v[k]
        if dev:
            x, y = values[order[:, 0]], values[order[:, 1]]
            past = values[384:480]
        else:
            x = values[:96].reshape(n, 2, -1)
            y = values[144:240].reshape(n, 2, -1)
            past = values[96:144]
        return x, y, past.reshape(len(past) // 8, 2, 2, 2, values.shape[-1])[family]

    read = {k: split(k)[0] for k in old.FIELDS}
    raw, defer, anchors = [torch.from_numpy(u).double() for u in split("logits")]
    x, y, past = [torch.from_numpy(u).double() for u in split("mlpInput")]
    past = past.mean(-2)
    axis = past[:, :, 0] - past[:, :, 1]

    def proj(h):
        dot = 2 * ((h.mean(1)[:, None] - past.mean(2)) * axis).sum(-1)
        return (dot / axis.square().sum(-1).clamp_min(1e-12)).tanh()

    before = balance(anchors)
    gap = (before[:, :, 0] - before[:, :, 1]) / 2
    offset = balance(raw)[:, None] - before.mean(-1)
    diff = (balance(raw) - balance(defer))[:, None].expand_as(offset) / 2
    p = proj(x)
    features = torch.stack(
        [offset, diff, p, (p - proj(y)) / 2, offset * gap, diff * gap], -1
    )
    return read, features


def rebuild(plan, z, j, flip):
    unit = np.eye(4, dtype=int)
    masks = np.array(
        [*unit, *(unit[i] + unit[k] for i, k in combinations(range(4), 2))]
    ).repeat(2, 0)

    def state(u):
        return ((u @ masks.T) % 2) ^ (np.arange(20) % 2)

    match = state(unit)[z["actions"][j]] == (z["reply"][j] ^ flip)[:, None]
    target = state(plan["target"])

    def orient(p):
        w = match * p
        return 1 - 2 * (target * w).sum(-1) / w.sum(-1)

    relation = orient(plan["solo"][j])
    return np.stack([orient(plan["probs"][j]) - relation, relation], 1)


def bind(features, parts):
    return (features * parts[..., None]).flatten(-2).float()


def fit(seed, a, read, features, z, j, dim):
    torch.manual_seed(seed)
    index = z["trainRow"][j]
    labels = z["trainDirection"][j] ^ a["train"][index]
    rows = np.stack([index, labels], 1)
    x = bind(features[index], torch.from_numpy(z["train"][j, :, :2]))
    matrix = nn.Parameter(torch.randn(12, dim) * 0.01)
    width = (12 * dim - 1) // 14
    external = [
        nn.Linear(12, 1),
        nn.Sequential(nn.Linear(12, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    optim = [
        torch.optim.Adam(p, lr=0.003)
        for p in ([matrix], *(m.parameters() for m in external))
    ]
    losses = []
    for batch in np.arange(4096).reshape(128, 32):
        ix, topic = rows[batch].T
        w = read(ix)
        local = x[batch]
        y = w.read(write(w, bounded(local @ matrix)))[1]
        inside = balance(y) - balance(w.raw)
        pred = [inside] + [m(local).flatten().double() for m in external]
        step = []
        for opt, value in zip(optim, pred, strict=True):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                value, torch.tensor(1 - topic, dtype=torch.float64)
            )
            if not loss.isfinite():
                raise ArithmeticError("Divergent training")
            loss.backward()
            opt.step()
            step.append(loss.item())
        losses.append(step)
    params = {
        f"ext{j}_{k}": w.detach().numpy()
        for j, m in enumerate(external)
        for k, w in m.state_dict().items()
    }
    return (
        matrix.detach(),
        external,
        {
            "trainIndex": rows,
            "matrix": matrix.detach().numpy(),
            "loss": np.array(losses),
            **params,
        },
    )


@torch.no_grad()
def evaluate(net, tok, a, read, general, features, plan, z, j, matrix, external, hist):
    row = a["family"][:, None] * 256 + np.arange(256)
    ch = z["channels"][j]
    correct = rebuild(plan, z, j, 0)
    np.testing.assert_allclose(ch[:, :2], correct, rtol=0, atol=1e-12)
    corrupted = rebuild(plan, z, j, 1)
    episode = np.column_stack([ch[:, 2], np.zeros(len(ch))])
    relation = np.column_stack([np.zeros(len(ch)), ch[:, 1]])
    parts = np.stack([correct, episode, relation, ch[:, 3:5], corrupted])
    parts = torch.from_numpy(parts[:, row]).reshape(5, 48, 4, 64, 2)
    x = bind(features[:, None, None, :], parts)
    outside = torch.stack([m(x[0]).squeeze(-1) for m in external])
    outputs = []
    sample = []
    hidden = []
    gap = ratio = 0.0
    for i in range(48):
        slot = read([i])
        delta = bounded(x[:, i] @ matrix)
        inputs = write(slot, delta[:, :, :, None, :])
        h, logits = slot.read(inputs)
        off = slot.read(slot.x)[1]
        gap = max(gap, float((off - slot.raw).abs().max()))
        ratio = max(ratio, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max()))
        if not logits.isfinite().all():
            raise ArithmeticError("Invalid readout")
        if i % 8 == 0:
            # Edit a receipt, recompute all posterior weights after correction
            # and replay the complete write without updating the backbone.
            restored = z["reply"].copy()
            restored[j] ^= 1
            broken = rebuild(plan, {**z, "reply": restored}, j, 0)
            np.testing.assert_array_equal(broken, corrupted)
            restored[j] ^= 1
            slots = parts[:, i].clone()
            repair = rebuild(plan, {**z, "reply": restored}, j, 0)
            slots[0] = torch.from_numpy(repair[row[i]]).reshape(4, 64, 2)
            again = bounded(bind(features[i], slots) @ matrix)
            rh, ry = slot.read(write(slot, again[:, :, :, None, :]))
            if not torch.equal(h, rh) or not torch.equal(logits, ry):
                raise ValueError("Restoration mismatch")
            hidden.append(h[:, :, hist, 0])
        outputs.append(logits[:, :, :, 0])
        sample.append(delta[0, :, hist])
    if gap > 0.001 or ratio > 0.10001:
        raise ValueError("Bounds", gap, ratio)
    y = torch.stack(outputs, 1)
    inspection = torch.stack(sample)
    err = live(
        net,
        tok,
        read([0]),
        a["current"],
        a["family"],
        inspection,
        y[0, :, :, hist].numpy(),
    )
    control = old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(write(general, inspection[:24, 0]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("Interference")
    return {
        "logits": y.numpy(),
        "hidden": torch.stack(hidden).numpy(),
        "snapshot": inspection.numpy(),
        "external": outside.numpy(),
        **{"ordinary_" + k: v for k, v in control.items()},
    }, {"live": err, "gap": gap, "ratio": ratio, "draw": hist}


def run(name, model, root, out):
    started = perf_counter()
    torch.set_num_threads(4)
    n = source.MODELS[name]
    dest = source.path(out, n + 4, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, tag):
        return io.load(root / f"rtm-autoresearch-{k}-prefix-repair-{tag}.json", PINS[k])

    a = load(6364, "cause-data")
    earlier = load(n - 71, "scope-" + name)
    current = load(n, "cause-" + name)
    plan = load(6367, "cause-plan")
    z = load(6368, "cause-observe")
    meta = json.loads(source.path(root, n, name).read_text())
    oldmeta = json.loads(
        (
            root / f"rtm-autoresearch-{n - 71}-prefix-repair-scope-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != oldmeta["revision"]
        or meta["question"] != oldmeta["question"]
    ):
        raise ValueError("Wrong revision or tokenizer")
    versions = [p._version for p in net.parameters()]
    dev, train = build(a, earlier, True)
    held, test = build(a, current, False)
    scale = train.square().mean(0).sqrt().clamp_min(1e-9)
    general = old.adapter.TwoWrites(
        net,
        name,
        {k: current[k][-48:].reshape(24, 2, current[k].shape[-1]) for k in old.FIELDS},
        meta,
    )

    def reader(data):
        def read(ix):
            return old.adapter.TwoWrites(
                net, name, {k: v[ix] for k, v in data.items()}, meta
            )

        return read

    params = []
    stats = []
    for j, seed in enumerate(SEEDS):
        matrix, external, rows = fit(
            seed,
            a,
            reader(dev),
            (train / scale).clamp(-3, 3),
            z,
            j,
            held["mlpInput"].shape[-1],
        )
        print("trained", name, seed, perf_counter() - started, flush=True)
        log, check = evaluate(
            net,
            tok,
            a,
            reader(held),
            general,
            (test / scale).clamp(-3, 3),
            plan,
            z,
            j,
            matrix,
            external,
            (3, 60)[j],
        )
        params.append({**rows, **log})
        stats.append({"seed": seed, **check})
        print(name, stats[-1], perf_counter() - started, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed weights")
    io.save(
        dest,
        {
            "run": n + 4,
            "name": name,
            "registration": source.REG,
            "seconds": perf_counter() - started,
            "revision": rev,
            "mapped": mapped,
            "details": stats,
            "arms": ARMS,
            "sources": [PINS[k] for k in (6364, n - 71, n, 6367, 6368)],
            "layout": "Internal logits by seed, arm, held report, condition, draw, display, A/B. External logits by seed, linear or tanh, report, condition and draw. Snapshot at the indicated draw and hidden outputs every eighth report. Training index columns report and selected target. Experimental receipt inverted and repaired on six reports.",
        },
        {
            "devFeatures": train.numpy(),
            "features": test.numpy(),
            "scale": scale.numpy(),
            **{k: np.stack([p[k] for p in params]) for k in params[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
