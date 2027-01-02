"""R6307/08. Fit two outcome-conditioned memory matrices and matched controls."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_offset_capture as source
import torch
from rtm_prefix_locks import PINS
from torch import nn

cap = source.cap
old = cap.old
io = cap.io
balance = old.adapter.balance
SEEDS = (630402, 630403)
ARMS = ("joint", "prior", "episode", "relation")


def build(a, v, dev):
    family = a["dev_family" if dev else "family"]
    history = a["dev_history" if dev else "history"]
    rows = np.arange(384).reshape(96, 2, 2)[:, 0].ravel() if dev else np.arange(96)
    anchors = slice(384, 480) if dev else slice(96, 144)

    def current(k):
        return v[k][rows].reshape(len(family), 2, v[k].shape[-1])

    def past(k):
        t = v[k][anchors].reshape(len(history), 2, 2, 2, -1)
        return torch.from_numpy(t[family]).double()

    data = {k: current(k) for k in old.FIELDS}
    x = torch.from_numpy(data["mlpInput"]).double().mean(1)
    prior = past("mlpInput").mean(-2)
    axis = prior[:, :, 0] - prior[:, :, 1]
    dot = 2 * ((x[:, None] - prior.mean(2)) * axis).sum(-1)
    projected = (dot / axis.square().sum(-1).clamp_min(1e-12)).tanh()
    margins = balance(past("logits"))
    gap = (margins[:, :, 0] - margins[:, :, 1]) * 0.5
    base = balance(torch.from_numpy(data["logits"]).double())
    raw = base[:, None].expand_as(gap)
    feat = torch.stack(
        [raw, margins.mean(-1), gap, projected, raw * gap, torch.ones_like(raw)], -1
    )
    changed = torch.tensor(history[..., 1] != history[..., 2], dtype=torch.long)
    wins = torch.stack([changed[:, :, :, 0], changed[:, :, :, 1:].sum(-2)], 2)
    links = (wins[..., 0] - wins[..., 1]).sign()
    if (links == 0).any() or not torch.equal(links[..., 0], -links[..., 1]):
        raise ValueError("Ambiguous history")
    sign = links[family][:, a["cases"], torch.arange(2), 0]
    return data, feat, sign


def signed(features, sign, trust):
    w = torch.stack([trust, 1 - trust], dim=-1)
    return (
        (features[:, None, None] * sign[:, :, None, :, None] * w[:, :, None])
        .flatten(-2)
        .float()
    )


def training(a, seed):
    rng = np.random.default_rng(seed)
    r = rng.integers(96, size=4096)
    c = rng.integers(4, size=4096)
    y = a["observed"]
    h = y[:, :6] @ (2 ** np.arange(5, -1, -1))
    target = a["train"][r] ^ a["cases"][c, 1 - y[:, 6]]
    return np.stack([r, c, h, target], 1)


def bounded(delta):
    return delta / delta.norm(dim=-1, keepdim=True).clamp_min(1.0)


def write(w, delta):
    return w.x + 0.1 * w.norm[..., None] * w.order[:, None] * delta[..., None, :]


def fit(seed, a, read, features, sign, trust, dim):
    torch.manual_seed(seed)
    rows = training(a, seed)
    i, c, h, _ = rows.T
    x = signed(features, sign, trust)[i, c, h]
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
        ix, _, _, topic = rows[batch].T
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
def live(net, tok, w, prompts, family, delta, ref):
    layer = net.model.language_model.layers[-1]
    rows = np.repeat([np.flatnonzero(family == k)[0] for k in range(6)], 4)
    order = np.arange(24) % 2
    case = np.tile([1, 1, 2, 2], 6)
    error = []
    for ix, tokens in cap.read.batches(tok, prompts[rows, order]):

        def inject(module, args, ix=ix):
            x = args[0].clone()
            change = delta[rows[ix], case[ix]]
            x[:, -1] += (
                0.1
                * x[:, -1].norm(dim=-1, keepdim=True)
                * w.order[order[ix], None]
                * change
            )
            return (x, *args[1:])

        with layer.mlp.register_forward_pre_hook(inject):
            logits = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, w.ids]
                .numpy()
            )
        error.append(abs(logits - ref[rows[ix], case[ix], order[ix]]).max())
    if not np.isfinite(error).all() or max(error) > 0.001:
        raise ValueError("Full model replay", error)
    return [24, float(max(error))]


@torch.no_grad()
def evaluate(
    net, tok, a, read, general, scaled, f, sign, trust, matrix, external, prior, hist
):
    x = signed(f, sign, trust)
    outside = torch.stack([m(x).squeeze(-1) for m in external])
    w = torch.stack([trust, 1 - trust], 1)
    z = scaled.tanh()[:, None, None, None] * sign[:, :, None] * w
    outputs = []
    states = []
    sample = []
    gap = ratio = 0.0
    for i in range(48):
        slot = read([i])
        part = x[i]
        joint = bounded(part @ matrix)
        delta = torch.stack(
            [
                joint,
                z[i].float() @ prior,
                bounded(part[..., :6] @ matrix[:6]),
                bounded(part[..., 6:] @ matrix[6:]),
            ]
        )
        inputs = write(slot, delta[:, :, :, None, :])
        h, logits = slot.read(inputs)
        off = slot.read(slot.x)[1]
        gap = max(gap, float((off - slot.raw).abs().max()))
        ratio = max(ratio, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max()))
        if not logits.isfinite().all():
            raise ArithmeticError("Nonfinite output")
        # Recompute the joint write from a corrected audit record. Use the
        # same compute shape for both sides of the exact equality check.
        idx = torch.arange(64) ^ 1
        edited = part[:, idx]
        restored = bounded(edited[:, idx] @ matrix)
        if not torch.equal(restored, joint):
            raise ValueError("Damaged record was not restored")
        if i % 8 == 0:
            test = inputs.clone()
            test[0] = write(slot, restored[:, :, None, :])
            rh, ry = slot.read(test)
            if not torch.equal(rh, h) or not torch.equal(ry, logits):
                raise ValueError("Restored hidden mismatch")
            states.append(h[:, :, hist, 0])
        sample.append(joint[:, hist])
        outputs.append(logits[:, :, :, 0])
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
        "hidden": torch.stack(states).numpy(),
        "snapshot": inspection.numpy(),
        "external": outside.numpy(),
        **{"ordinary_" + k: v for k, v in control.items()},
    }, {"live": err, "gap": gap, "ratio": ratio, "history": hist}


def run(name, model, root, out):
    started = perf_counter()
    torch.set_num_threads(4)
    n = source.MODELS[name]
    dest = source.path(out, n + 2, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, tag):
        return io.load(root / f"rtm-autoresearch-{k}-prefix-repair-{tag}.json", PINS[k])

    a = load(6304, "offset-data")
    earlier = load(n - 11, "scope-" + name)
    current = load(n, "offset-" + name)
    base = load(n - 42, "credit-" + name)
    b = load(6274, "stream-train")
    meta = json.loads(source.path(root, n, name).read_text())
    oldmeta = json.loads(
        (
            root / f"rtm-autoresearch-{n - 11}-prefix-repair-scope-{name}.json"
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
    dev, train, link = build(a, earlier, True)
    held, test, sign = build(a, current, False)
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
        trust = torch.from_numpy(b["probability"][j, 0])
        matrix, external, rows = fit(
            seed,
            a,
            reader(dev),
            (train / scale).clamp(-3, 3),
            link,
            trust,
            held["mlpInput"].shape[-1],
        )
        print("trained", name, seed, perf_counter() - started, flush=True)
        log, check = evaluate(
            net,
            tok,
            a,
            reader(held),
            general,
            test[:, 0, 0] / scale[0, 0],
            (test / scale).clamp(-3, 3),
            sign,
            trust,
            matrix,
            external,
            torch.from_numpy(base["directions"][j]),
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
            "run": n + 2,
            "name": name,
            "registration": source.REG,
            "seconds": perf_counter() - started,
            "revision": rev,
            "mapped": mapped,
            "details": stats,
            "arms": ARMS,
            "sources": [PINS[k] for k in (6304, n - 11, n, n - 42, 6274)],
            "layout": "Internal logits by seed, arm, held report, linkage, history, display, A/B. External logits by seed, linear or tanh, report, linkage and history. Snapshot at the indicated history and hidden outputs every eighth report. Training index columns report, linkage, history, selected target.",
        },
        {
            "devFeatures": train.numpy(),
            "features": test.numpy(),
            "devLink": link.numpy(),
            "link": sign.numpy(),
            "scale": scale.numpy(),
            **{k: np.stack([p[k] for p in params]) for k in params[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
