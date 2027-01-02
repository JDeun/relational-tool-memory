"""R6275/76. Apply the learned reliability in a frozen, two-channel RTM write."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_notice_run as old
import rtm_repair_stream_capture as capture
import torch
from rtm_prefix_locks import PINS
from torch import nn

io = old.io
balance = old.adapter.balance
HOLD = 24


def features(a, b, v, j):
    raw = balance(torch.from_numpy(v["logits"][:96].reshape(48, 2, 2)).double())
    sign = torch.from_numpy(v["signs"])
    sim = torch.from_numpy(v["similarity"])
    scale = raw[a["family"] < 3].square().mean().sqrt().clamp_min(1e-9)
    normalized = raw / scale
    trust = torch.from_numpy(b["probability"][j, 0]).double()
    credit = torch.stack([trust, 1 - trust], -1)
    linked = sign[:, :, None] * credit
    signal = normalized.tanh()[:, None, None, None] * linked
    ext = torch.cat(
        [
            signal,
            sim[:, None, None] * linked,
            normalized[:, None, None, None].expand(-1, 4, 64, 1),
        ],
        -1,
    ).float()
    return signal, ext


def fit_external(a, x, dim, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    audit = a["learn_observed"]
    if audit.shape != (4096, 7):
        raise ValueError("Training batches")
    t = rng.integers(HOLD, size=len(audit))
    link = rng.integers(4, size=len(audit))
    bits = audit[:, :6] @ (2 ** np.arange(5, -1, -1))
    i = np.flatnonzero(a["family"] < 3)[t]
    choice = a["train"][t] ^ a["cases"][link, 1 - audit[:, 6]]
    target = torch.from_numpy(1 - choice).float()
    train = x[i, link, bits]
    width = (2 * dim - 1) // 7
    nets = [
        nn.Linear(5, 1),
        nn.Sequential(nn.Linear(5, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    opts = [torch.optim.Adam(m.parameters(), lr=0.01) for m in nets]
    losses = []
    for _ in range(8):
        group = []
        for ids in torch.randperm(len(train)).reshape(-1, 64):
            row = []
            for model, opt in zip(nets, opts, strict=True):
                opt.zero_grad()
                v = nn.functional.binary_cross_entropy_with_logits(
                    model(train[ids]).flatten(), target[ids]
                )
                if not v.isfinite():
                    raise ArithmeticError("External loss")
                v.backward()
                opt.step()
                row.append(v.item())
            group.append(row)
        losses.append(np.mean(group, 0))
    weights = {
        f"ext{i}_" + k: v.detach().numpy()
        for i, m in enumerate(nets)
        for k, v in m.state_dict().items()
    }
    with torch.no_grad():
        test = x[a["family"] >= 3]
        y = torch.stack([m(test).squeeze(-1) for m in nets])
    return {
        "external": y.numpy(),
        "loss": np.array(losses),
        "fit": np.column_stack([i, link, bits, choice]),
        **weights,
    }


@torch.no_grad()
def evaluate(a, read, z, d, held):
    # Average actions only at scoring time. Process all 64 histories in order.
    masks = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]])
    logits = []
    states = []
    ratio = gap = 0.0
    for n, i in enumerate(held):
        w = read([i])
        local = []
        for offset in range(0, 64, 8):
            idx = torch.arange(offset, offset + 8)
            bits = z[i][:, idx]
            inputs = old.write(
                w, bits[None, :, :, None] * masks[:, None, None, None, :], d
            )
            h, y = w.read(inputs)
            if (
                not torch.equal(inputs[3], w.x.expand_as(inputs[3]))
                or not y.isfinite().all()
            ):
                raise ValueError("No-write failure")
            gap = max(gap, float((y[3] - w.raw).abs().max()))
            ratio = max(ratio, float(((inputs - w.x).norm(dim=-1) / w.norm).max()))
            # A bad newest receipt selects the adjacent history, whose
            # hidden output is already part of the exhaustive clean replay.
            damaged = idx ^ 1
            restored = damaged ^ 1
            edit = old.write(
                w, z[i][:, damaged][None, :, :, None] * masks[:, None, None, None, :], d
            )[0]
            if not torch.equal(edit, inputs[0, :, torch.arange(8) ^ 1]):
                raise ValueError("Edited latest receipt")
            again = old.write(
                w,
                z[i][:, restored][None, :, :, None] * masks[:, None, None, None, :],
                d,
            )[0]
            if not torch.equal(again, inputs[0]):
                raise ValueError("Restored input")
            # Re-run the restored primary with the original batch shape.
            replay = inputs.clone()
            replay[0] = again
            rh, ry = w.read(replay)
            if not torch.equal(rh, h) or not torch.equal(ry, y):
                raise ValueError("Restoration drift")
            if offset == 0 and n % 4 == 0:
                states.append(h[0, :, 0, 0])
            local.append(y[:, :, :, 0])
        logits.append(torch.cat(local, 2))
        if n % 8 == 7:
            print("evaluated", n + 1, flush=True)
    if ratio > 0.10001 or gap > 0.001:
        raise ValueError("Write integrity")
    g = read(np.arange(72, 96))
    control = old.general.measure(
        g.raw.numpy(),
        g.read(g.x)[1].numpy(),
        g.read(old.write(g, z[held, 0, -1], d))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("General no-write failure")
    return {
        "logits": torch.stack(logits, 1).numpy(),
        "hidden": torch.stack(states).numpy(),
        **{"general_" + k: v for k, v in control.items()},
    }, {"gap": gap, "ratio": ratio}


def run(name, model, root, out):
    torch.set_num_threads(4)
    n = capture.MODELS[name]
    dest = out / f"rtm-autoresearch-{n + 3}-prefix-repair-stream-apply-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()

    def load(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    a = load(6271, "stream-data")
    v = load(n, "stream-" + name)
    b = load(6274, "stream-train")
    fit = load(n - 9, "credit-" + name)
    capmeta = json.loads(
        (root / f"rtm-autoresearch-{n}-prefix-repair-stream-{name}.json").read_text()
    )
    fitmeta = json.loads(
        (
            root / f"rtm-autoresearch-{n - 9}-prefix-repair-credit-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = old.capture.read.reader(name, model, out)
    if (
        rev != capmeta["revision"]
        or rev != fitmeta["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Unexpected model")
    versions = [p._version for p in net.parameters()]

    def read(index):
        ids = np.asarray(index)[:, None] * 2 + np.arange(2)
        return old.adapter.TwoWrites(
            net, name, {k: v[k][ids] for k in old.FIELDS}, capmeta
        )

    held = np.flatnonzero(a["family"] >= 3)
    controls = []
    rows = []
    for j, seed in enumerate((627103, 627104)):
        z, x = features(a, b, v, j)
        d = torch.from_numpy(fit["directions"][j])
        ext = fit_external(a, x, d.shape[1], seed)
        values, meta = evaluate(a, read, z, d, held)
        c = 3 if j == 0 else 60
        ids = [np.flatnonzero(a["family"][held] == f)[0] for f in (3, 4, 5)]
        test = old.live(
            net,
            tok,
            read(held),
            ids,
            a["current"][held],
            d,
            z[held, :, c],
            values["logits"][0, :, :, c],
        )
        meta.update(seed=seed, live=test, history=c)
        print("finished", name, meta, perf_counter() - start, flush=True)
        controls.append(meta)
        rows.append({**values, **ext})
    if versions != [p._version for p in net.parameters()] or any(
        p.grad is not None for p in net.parameters()
    ):
        raise ValueError("Model changed")
    io.save(
        dest,
        {
            "run": n + 3,
            "name": name,
            "registration": capture.REG,
            "sources": [PINS[i] for i in (6271, n, 6274, n - 9)],
            "revision": rev,
            "seconds": perf_counter() - start,
            "mapped": mapped,
            "details": controls,
            "layout": "Logits by seed, joint/episode/relation/off, held note, memory linkage, observation history, order, A/B. External by seed, learner, held note, linkage, history. Frozen directions from credit run, GRU evaluated for every six-bit input. Hidden recorded on stride four at history index zero.",
        },
        {"held": held, **{k: np.stack([z[k] for z in rows]) for k in rows[0]}},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
