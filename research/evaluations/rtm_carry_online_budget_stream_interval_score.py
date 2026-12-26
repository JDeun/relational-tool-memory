"""R5385. Transfer a frozen order-interval decision with paired ablations."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_transfer as prev
import torch

from research.runtime.rtm_order_interval import OrderInterval

REG = "55eb012f906efab103403b2afffbe8c4a59b11d4"
LOCK = "ddb32dcaedff1be71a4cecda5803344d6312c49fd076a9968babec711029d26f"
OLD = "9eca9cdd2901577152d76fa6576c2ad655b8c0afc1cfb81173204a491bba616b"
f, prior, gate, bounds = prev.f, prev.prior, prev.gate, prev.bounds
NAMES = (
    "interval",
    "off",
    "common",
    "direct",
    "other",
    "sham",
    "bilinear",
    "inverted",
    *("old_" + n for n in prev.NAMES),
)
EXTRA = (
    "inside_vs_old",
    "outside_vs_old",
    "inside_vs_inverted",
    "outside_vs_inverted",
    "inside",
    "outside",
)


def reference(points, ctx, z, o, short, reverse):
    # Independent scalar formula, with a strict outside test and direct cell indexing.
    mean = z.mean(0)
    cell = ctx[0].numpy() + ((z - mean) * ctx[1].numpy() > 0)
    outside = (z > o).all(0) | (z < o).all(0)
    g = (outside if reverse else ~outside).astype(int)
    r = 1 - short.astype(int)
    a = points[g, r, 0]
    t = points[g, r, 1 + cell]
    return o + a * (mean - o) + t * (z - mean), ~outside


def scores(models, ctx, raw, odds, short, first, target, baseline):
    z = torch.from_numpy(raw)
    args = torch.from_numpy(odds), torch.from_numpy(short)
    error = 0.0
    gains = []
    for index, (j, col) in enumerate(
        ((0, 0), (0, 1), (1, 1), (2, 2), (3, 4), (0, 3), (0, 8), (0, 0), (0, 9))
    ):
        model = models[j]
        flip = index == 7
        p = model(ctx, z[:, col], *args, invert=flip).numpy()
        expected, inside = reference(
            model.point.numpy(), ctx, raw[:, col], odds, short, flip
        )
        if index == 0:
            mask = inside
        error = max(error, float(abs(p - expected).max()))
        assert ((p >= -1e-12) & (p <= 1 + 1e-12)).all()
        gains.append((first - target) ** 2 - (p - target) ** 2)
    gains[5] = (gains[5] + gains.pop()) / 2
    contributions = [
        (gains[0] - row) * m
        for row in (baseline[:, 0], gains[7])
        for m in (mask, ~mask)
    ]
    return np.concatenate(
        [
            np.stack(gains, 1),
            baseline,
            np.stack(
                [
                    *contributions,
                    *[np.broadcast_to(m, gains[0].shape) for m in (mask, ~mask)],
                ],
                1,
            ),
        ],
        1,
    ), error


class Study(prev.Study):
    def __init__(self, selected, *args):
        super().__init__(*args)
        self.interval = [
            OrderInterval(selected["models"][arm]["point"]) for arm in selected["arms"]
        ]

    def measure(self, obs, raw, previous, one, y):
        baseline = super().measure(obs, raw, previous, one, y)
        h, _, q = obs[0]
        ctx = prior.context(torch.from_numpy(obs[3]))
        g, err = scores(
            self.interval,
            ctx,
            raw,
            previous[:, 12],
            self.select[0],
            one[obs[0]],
            y[h, q],
            baseline,
        )
        self.request_error = max(self.request_error, err)
        return g


def unpack(x, old):
    a = x[..., : len(NAMES)]
    rest = x[..., len(NAMES) :]
    err = max(
        float(abs(a[..., 8:] - old).max()),
        float(abs(rest[..., :2].sum(-1) - (a[..., 0] - a[..., 8])).max()),
        float(abs(rest[..., 2:4].sum(-1) - (a[..., 0] - a[..., 7])).max()),
    )
    return a, rest, err


def report(path=f.ROOT / "rtm-autoresearch-5384-stream-interval-fit.json"):
    selected = bounds.read(path, LOCK)
    joint = bounds.read(
        f.ROOT / "rtm-autoresearch-5381-stream-regularized.json", prev.LOCK
    )
    learned = bounds.read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", prev.matched.LOCK
    )
    old = bounds.read(f.ROOT / "rtm-autoresearch-5382-stream-transfer.json", OLD)
    assert tuple(old["methods"]) == prev.NAMES and selected["groups"] == [
        "outside",
        "inside",
    ]
    assert (
        selected["arms"]
        == joint["arms"]
        == learned["arms"]
        == ["internal", "common", "direct", "other"]
    )
    study, ref, test, _ = gate.run_study(
        partial(Study, selected, joint, learned),
        f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json",
    )
    assert (
        old["test"] == test
        and old["train"]
        == learned["train"]
        == ref["train"]
        == joint["train"]
        == selected["train"]
    )
    assert old["hashes"] == study.reader.hashes
    error = study.request_error
    blocks, gains, parts, windows = {}, {}, {}, {}
    for key, v in study.blocks.items():
        g = study.windows[key] / study.population[key][:, None, None, None]
        blocks[key], parts[key], eb = unpack(v, np.array(old["blocks"][key]))
        gains[key], windows[key], eg = unpack(g, np.array(old["gains"][key]))
        error = max(error, eb, eg, float(abs(v.mean(0) - g[0]).max()))
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 560
    comparison, losses = {}, {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), float(means[8]), old["comparison"][arm][2]]
        losses[arm] = sum(
            (v[1:, :, j, :] < -1e-12).sum((0, 1)) for v in gains.values()
        ).tolist()
    summary["pass"] = (
        summary["pass"]
        and all(v[0] == 0 for v in losses.values())
        and all(v[0] > v[2] for v in comparison.values())
    )
    lists = prev.switch.past.allocation.lists
    return {
        "run": 5385,
        "registration": REG,
        "sources": [LOCK, prev.LOCK, OLD, prev.matched.LOCK, prev.switch.past.PACK],
        "test": test,
        "train": ref["train"],
        "hashes": study.reader.hashes,
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": prev.switch.base.RATES,
        "windows": gate.direct.WINDOWS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "blocks": lists(blocks),
        "gains": lists(gains),
        "extra": EXTRA,
        "blockParts": lists(parts),
        "windowParts": lists(windows),
        "comparison": comparison,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
