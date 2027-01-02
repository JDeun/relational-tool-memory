"""R6675/76. Fit a separate tangent head and replay six matched alternatives."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_crossbody_capture as cap
import rtm_repair_crossbody_tangent as direct
import rtm_repair_guard_run as prior
import torch

REG = cap.REG
PINS = cap.PINS
io = cap.io
old = prior.old
probe = prior.prev.probe
HEADS = ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty")
FIELDS = (*old.old.FIELDS, "middle")


def intent(training, query):
    x = np.concatenate([training[:120], query]).astype(float)
    if x.shape[0] != 1872 or not np.isfinite(x).all():
        raise ValueError("Wrong prefix rows")
    x = probe.unit(x - x[:120].mean(0))

    def apply(n):
        w = probe.fit(x[:120], np.r_[np.ones(n), -np.ones(120 - n)])
        return probe.predict(x[120:], w)

    return apply(48), apply(96)


def layout(a, packet, old_packet, coef, scale, index):
    """Replace all displayed and defer prompts. Only past anchors are shared."""
    current = {
        k: np.concatenate(
            [
                packet[k][96 * index : 96 * (index + 1)],
                old_packet[k][96:144],
                packet[k][-96:],
            ]
        )
        for k in FIELDS
    }
    focus = probe.predict(probe.design(current, False), coef)
    held, te = old.build(a, current, False)
    features = prior.fit.fusion.focus((te / scale).clamp(-3, 3), focus, True)
    base = old.balance(torch.from_numpy(held["logits"]).double())
    return held, features, base


def train(net, name, meta, dev, z, train, v, j):
    tic = perf_counter()
    joint = {
        k: np.concatenate([train[k][:96], train["literal_" + k]]).reshape(
            96, 2, train[k].shape[-1]
        )
        for k in old.old.FIELDS
    }
    slot = prior.reader(net, name, joint, meta)(np.arange(96))
    grad, zero = direct.tangent(slot)
    base = torch.from_numpy(dev["devBase"])
    torch.testing.assert_close(old.balance(slot.raw), base, rtol=0, atol=0)
    torch.testing.assert_close(zero, base, rtol=0, atol=1e-3)
    x = torch.from_numpy(dev["devFeatures"])
    strength = torch.from_numpy(z["trainScore"][j].reshape(-1))
    matrices = []
    curves = []
    for s, seed in enumerate(prior.prev.SEEDS):
        w, loss = direct.fit(grad, x, base, strength, v, z, s, seed)
        matrices.append(w)
        curves.append(loss)
    return (
        matrices,
        {
            "tangentMatrix": torch.stack(matrices).numpy(),
            "devGradient": grad.numpy(),
            "loss": np.stack(curves),
        },
        perf_counter() - tic,
    )


@torch.no_grad()
def evaluate(slot, base, x, grad, matrix, heads, other, empty):
    # Each history index precedes the ticket axis so the two display axes align.
    started = perf_counter()
    u = old.bounded(x @ matrix)
    written = perf_counter()
    series = []
    gap = 0.0
    for block in u.split(8):
        value = old.write(slot, block)
        gap = max(gap, float(((value - slot.x).norm(dim=-1) / slot.norm).max()))
        _, y = slot.read(value)
        series.append(old.balance(y))
    internal = torch.cat(series)
    inside = perf_counter()
    tangent = direct.margin(base, grad, u)
    alternative = direct.margin(base, grad, old.bounded(x @ other))
    linear = perf_counter()
    residual = [prior.fit.direct(h, x, base) for h in heads]
    stop = perf_counter()
    null = old.balance(slot.read(old.write(slot, old.bounded(empty @ matrix)))[1])
    result = torch.stack(
        [
            base.expand_as(internal),
            internal,
            *residual,
            tangent,
            alternative,
            null.expand_as(internal),
        ]
    )
    if (
        gap > 0.10001
        or result.shape != (7, 128, 48)
        or not torch.isfinite(result).all()
    ):
        raise ValueError("Invalid paired reads")
    return result.transpose(1, 2).reshape(7, 48, 4, 2, 16).numpy(), [
        written - started,
        inside - written,
        linear - inside,
        stop - linear,
        gap,
    ]


@torch.no_grad()
def live(net, tok, slot, prompt, family, x, matrix):
    u = old.bounded(x[:3] @ matrix)
    _, reference = slot.read(old.write(slot, u))
    return old.live(
        net,
        tok,
        slot,
        prompt,
        family,
        u.transpose(0, 1),
        reference.transpose(0, 1).numpy(),
    )


def run(name, model, root, out):
    start = perf_counter()
    torch.set_num_threads(4)
    capture = cap.MODELS[name]
    n = capture + 2
    j = capture - 6673
    dest = cap.path(out, n, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    files = {}

    def load(i, label):
        f = root / f"rtm-autoresearch-{i}-prefix-repair-{label}.json"
        result = io.load(f, PINS[i])
        files[i] = json.loads(f.read_text())
        return result

    v = load(6412, "reweight-channel")
    coef = load(6465, "routing-probe")["coef_" + name]
    scale = torch.from_numpy(load(6568 + j, "tied-apply-" + name)["scale"])
    z = load(6642, "guard-data")
    train_packet = load(6643 + j, "guard-" + name)
    dev = load(6645 + j, "guard-apply-" + name)
    net, tok, rev, mapped = cap.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != files[6643 + j]["revision"]
    ):
        raise ValueError("Unexpected checkpoint")
    versions = [p._version for p in net.parameters()]
    other, result, elapsed = train(
        net, name, files[6643 + j], dev, z, train_packet, v, j
    )
    print("trained", name, elapsed, flush=True)
    readers = [prior.prev.loaded(dev, i) for i in range(2)]
    span = load(6620 + j, "span-" + name)
    a = load(6672, "crossbody-data")
    packet = load(capture, "crossbody-" + name)
    meta = files[capture]
    if (
        meta["revision"] != rev
        or meta["registration"] != REG
        or meta["question"] != files[6620 + j]["question"]
    ):
        raise ValueError("Wrong model or vocabulary")
    strength, task = intent(span["middle_mean"], packet["middle_mean"])
    result.update(strength=strength, task=task)
    bank = torch.from_numpy(a["history"][j]).reshape(48, 128, 2, 2).transpose(0, 1)
    margins = np.empty((2, len(HEADS), 36, 48, 4, 2, 16))
    timing = np.empty((2, 36, 5))
    features = []
    gradients = []
    zero = []
    checks = []
    tangent_seconds = []
    for i in range(36):
        held, te, base = layout(a, packet, span, coef, scale, i)
        score = torch.from_numpy(strength[48 * i : 48 * (i + 1)])
        x = prior.fit.encode(te, bank, base, score)
        empty = prior.fit.encode(te, torch.zeros_like(bank[0]), base, score)
        features.append(
            torch.cat([te, score[:, None, None].expand(-1, 2, 1)], -1).numpy()
        )
        slot = prior.reader(net, name, held, meta)(np.arange(48))
        tic = perf_counter()
        grad, b = direct.tangent(slot)
        tangent_seconds.append(perf_counter() - tic)
        torch.testing.assert_close(b, base, rtol=0, atol=0.001)
        gradients.append(grad.numpy())
        zero.append(b.numpy())
        for s, (matrix, heads) in enumerate(readers):
            margins[s, :, i], timing[s, i] = evaluate(
                slot, base, x, grad, matrix, heads, other[s], empty
            )
            if i in (0, 9, 28, 35):
                checks.append(
                    live(
                        net,
                        tok,
                        slot,
                        a["full"][i * 48 : (i + 1) * 48],
                        a["family"],
                        x,
                        matrix,
                    )
                )
        print("paired", i + 1, 36, perf_counter() - start, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Parameter change")
    result.update(
        margin=margins.reshape(2, len(HEADS), 18, 2, 48, 4, 2, 16),
        features=np.stack(features).reshape(18, 2, 48, 2, 7),
        gradient=np.stack(gradients).reshape(18, 2, 48, -1),
        zero=np.stack(zero).reshape(18, 2, 48),
        timing=timing,
        tangentSeconds=np.array(tangent_seconds),
        live=np.asarray(checks),
    )
    dim = result["gradient"].shape[-1]
    cost = prior.prev.prior.cost(net, dim, readers[0][1], inputs=16)
    if cost != files[6645 + j]["cost"]:
        raise ValueError("Tail cost changed")
    cost["tangentFreshMAC"] = 2 * cost["internalMAC"] - 15 * dim
    cost["tangentCachedMAC"] = 17 * dim
    cost["tangentAmortized128"] = 17 * dim + (cost["internalMAC"] - 16 * dim) * 2 / 128
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "heads": HEADS,
            "sources": [PINS[k] for k in sorted(files)],
            "seeds": prior.prev.SEEDS,
            "trainingSeconds": elapsed,
            "seconds": perf_counter() - start,
            "cost": cost,
            "layout": "Reader margin by seed, head, style, role, ticket, condition, population, path. Tangent uses the native no-write offset for both fitted and shared matrix. Timing records shared projection, internal tail, both direct tangent reads with the second projection, both residual heads and maximum relative write norm. Tangent seconds include the no-write rerun and input gradient once per display pair.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
