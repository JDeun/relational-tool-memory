"""R6263/64. Learn a trust-conditioned residual write over the two memory links."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_notice_run as old
import torch
from torch import nn

io = old.io
REG = "911cc7f0dfa85bf33151557b2f6ed265785a6d5e"
SOURCE = "1c66b543bc11e655c67e8173a0f72840c1cc995e59932be02f7902291d94a5ac"
CAPTURE = {
    "qwen": "ffab521ad8b88d13094ebea04b3337aa038819921d26ca4af436648840ca03df",
    "gemma": "5aec1d8555daad1f0898b37059f9e3a6a92b438fb9262b89e7f0d9b6656b1969",
}
SEEDS = (626202, 626203)
balance = old.adapter.balance


def assemble(sign, raw, sim, family, receipts, predictions):
    delta = torch.from_numpy(receipts[..., 1] != receipts[..., 2]).long()
    if not (delta.sum(-1) == 1).all():
        raise ValueError("Ambiguous history")
    observed = (delta.argmax(-1) == torch.from_numpy(predictions[..., 0])).sum(-1)[
        family
    ]
    credit = (observed.double() + 1) / 8
    weights = torch.stack((credit, 1 - credit), -1)
    scaled = raw / raw[family < 3].square().mean().sqrt().clamp_min(1e-9)
    linked = sign[:, :, None] * weights[:, None]
    signals = scaled.tanh()[:, None, None, None] * linked
    outside = torch.cat(
        [
            signals,
            sim[:, None, None] * linked,
            scaled[:, None, None, None].expand(-1, 4, 7, 1),
        ],
        -1,
    )
    return signals, weights, outside.float()


def learn(seed, read, a, z, weights, ext, sign, train, dim):
    torch.manual_seed(seed)
    ids = np.flatnonzero(a["family"] < 3)
    index = np.array([(i, c, k) for i in ids for c in range(4) for k in train])
    label = (1 - 2 * torch.from_numpy(a["train"]))[:, None, None] * sign[ids]
    target = (
        (((label[:, :, None] + 1) * 0.5) * weights[ids][:, None, train])
        .sum(-1)
        .flatten()
    )
    d = nn.Parameter(0.1 * torch.randn(2, dim))
    width = (2 * dim - 1) // 7
    nets = [
        nn.Linear(5, 1),
        nn.Sequential(nn.Linear(5, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    opts = [
        torch.optim.Adam(p, lr=0.03) for p in ([d], *(m.parameters() for m in nets))
    ]
    generator = torch.Generator().manual_seed(seed)
    batches = torch.cat(
        [torch.randperm(len(index), generator=generator) for _ in range(4)]
    ).reshape(72, 16)
    records = []
    for batch in batches:
        i, c, k = index[batch.numpy()].T
        w = read(i)
        x = old.write(w, z[i, c, k], nn.functional.normalize(d, dim=1))
        inside = balance(w.read(x)[1]) - balance(w.raw)
        scores = [inside] + [m(ext[i, c, k]).flatten().double() for m in nets]
        row = []
        for opt, v in zip(opts, scores, strict=True):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(v, target[batch])
            if not loss.isfinite():
                raise ArithmeticError("Training loss")
            loss.backward()
            opt.step()
            row.append(loss.item())
        records.append(row)
    weights = {
        f"ext{i}_" + k: v.detach().numpy()
        for i, m in enumerate(nets)
        for k, v in m.state_dict().items()
    }
    with torch.no_grad():
        margin = torch.stack([m(ext).squeeze(-1) for m in nets])
    return nn.functional.normalize(d.detach(), dim=1), {
        "loss": np.array(records),
        "external": margin.numpy(),
        "targets": target.numpy(),
        **weights,
    }


@torch.no_grad()
def evaluate(read, z, restored, damage, hold, d):
    masks = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]])
    logits = []
    hidden = []
    ratio = gap = 0.0
    for i in range(0, 48, 8):
        ix = np.arange(i, i + 8)
        w = read(ix)
        block = z[ix][:, :, hold].permute(1, 2, 0, 3)
        x = old.write(w, block[None] * masks[:, None, None, None, :], d)
        h, y = w.read(x)
        gap = max(gap, float((y[3] - w.raw).abs().max()))
        ratio = max(ratio, float(((x - w.x).norm(dim=-1) / w.norm).max()))
        if not torch.equal(x[3], w.x.expand_as(x[3])) or not y.isfinite().all():
            raise ValueError("Invalid no-write")
        for signals, reverse in ((damage, True), (restored, False)):
            changed = signals[ix][:, :, hold].permute(1, 2, 0, 3)
            replay = old.write(w, changed[None] * masks[:, None, None, None, :], d)
            r, t = w.read(replay)
            for new, expected in zip((replay, r, t), (x, h, y), strict=True):
                if not torch.equal(new, expected.flip(2) if reverse else expected):
                    raise ValueError("Trust edit failed")
        logits.append(y.permute(0, 3, 1, 2, 4, 5))
        hidden.append(h[0, :, :, 0])
    if gap > 0.001 or ratio > 0.10001:
        raise ValueError("Replay limits", gap, ratio)
    general = read(np.arange(72, 96))
    check = old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(old.write(general, z[:24, 0, hold[-1]], d))[1].numpy(),
    )
    if check["flipCount"][1] or check["maxLogit"][1] > 0.001:
        raise ValueError("General control")
    return {
        "directions": d.numpy(),
        "logits": torch.cat(logits, 1).numpy(),
        "hidden": torch.stack(hidden).numpy(),
        **{"general_" + k: v for k, v in check.items()},
    }, {"offGap": gap, "ratio": ratio}


def run(name, model, root, out):
    torch.set_num_threads(4)
    started = perf_counter()
    n = old.MODELS[name]
    dest = out / f"rtm-autoresearch-{n + 8}-prefix-repair-credit-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(
        root / "rtm-autoresearch-6254-prefix-repair-notice-data.json", old.SOURCE
    )
    cap_path = root / f"rtm-autoresearch-{n}-prefix-repair-notice-{name}.json"
    cap = io.load(cap_path, CAPTURE[name])
    meta = json.loads(cap_path.read_text())
    b = io.load(root / "rtm-autoresearch-6262-prefix-repair-credit-data.json", SOURCE)
    net, tok, revision, mapped = old.capture.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or meta["revision"] != revision
    ):
        raise ValueError("Backbone mismatch")
    versions = [p._version for p in net.parameters()]

    def read(ids):
        ix = np.asarray(ids)[:, None] * 2 + np.arange(2)
        return old.adapter.TwoWrites(
            net, name, {k: cap["capture_" + k][ix] for k in old.FIELDS}, meta
        )

    w = read(np.arange(48))
    raw = balance(w.raw)
    sim, sign = old.signals(a, cap["capture_mlpInput"][:144].reshape(72, 2, -1))

    def process(forecasts):
        return assemble(sign, raw, sim, a["family"], b["receipts"], forecasts)

    predictions = b["predictions"].copy()
    z, weights, ext = process(predictions)
    predictions[:] = predictions[..., ::-1].copy()
    damage = process(predictions)[0]
    predictions[:] = b["predictions"]
    restored = process(predictions)[0]
    hold = b["hold"]
    samples = []
    details = []
    for j, seed in enumerate(SEEDS):
        d, model_values = learn(
            seed, read, a, z, weights, ext, sign, b["train"], w.x.shape[-1]
        )
        output, stats = evaluate(read, z, restored, damage, hold, d)
        ids = [np.flatnonzero(a["family"] == f)[0] for f in (3, 4, 5)]
        selected = hold[3 * j]
        stats.update(
            seed=seed,
            liveCount=int(selected),
            live=old.live(
                net,
                tok,
                w,
                ids,
                a["current"],
                d,
                z[:, :, selected],
                output["logits"][0, :, :, 3 * j],
            ),
        )
        samples.append({**model_values, **output})
        details.append(stats)
        print(name, stats, perf_counter() - started, flush=True)
    if versions != [p._version for p in net.parameters()] or any(
        p.grad is not None for p in net.parameters()
    ):
        raise ValueError("Frozen weights changed")
    io.save(
        dest,
        {
            "run": n + 8,
            "registration": REG,
            "name": name,
            "revision": revision,
            "mapped": mapped,
            "details": details,
            "seconds": perf_counter() - started,
            "sources": [old.SOURCE, CAPTURE[name], SOURCE],
            "layout": "Logits: seed, joint/episode/relation/off, notice, links, four held credit levels, order, A/B. Raw score from R6255 or R6256. Signals and external scores include all seven levels. Swapped historical guesses must reverse held credit order and restoration must reproduce every state.",
        },
        {
            "signals": z.numpy(),
            "features": ext.numpy(),
            "credit": weights.numpy(),
            **{k: np.stack([s[k] for s in samples]) for k in samples[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
