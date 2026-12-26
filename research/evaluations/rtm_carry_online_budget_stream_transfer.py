"""R5382. Score a frozen joint duration and order readout after a verified reply."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_ceiling as bounds
import rtm_carry_online_budget_stream_matched as matched
import torch

from research.runtime.rtm_duration_order import DurationOrder

REG = "54062f212af63c8a0c36089a6df83a1f0e2e6d8a"
LOCK = "b79fb66f49d2a02a8d865cab0a769a9bf1d81d2ffa8a02335b952ffed255376b"
OLD = "b4f98737c604f4628e0b814d352653158417c7645202a8e1712f560997985d34"
switch, gate, prior, f = matched.switch, matched.gate, matched.prior, matched.f
NAMES = (
    "joint",
    "off",
    "common",
    "direct",
    "other",
    "sham",
    "bilinear",
    "noOrder",
    "retain",
    *("prev_" + k for k in matched.NAMES),
)


def predict(models, ctx, raw, odds, use):
    z = torch.from_numpy(raw)
    args = torch.from_numpy(odds), torch.from_numpy(use)
    forecasts = [
        models[i](ctx, z[:, k], *args)
        for i, k in ((0, 0), (0, 1), (1, 1), (2, 2), (3, 4), (0, 3), (0, 8))
    ]
    avg = z[:, 0].mean(0, keepdim=True).expand_as(z[:, 0])
    forecasts.extend(
        [models[0](ctx, avg, *args), z[:, 0], models[0](ctx, z[:, 9], *args)]
    )
    return torch.stack(forecasts, 1).numpy()


class Study(matched.Study):
    def __init__(self, selected, learned, *args):
        super().__init__(learned, *args)
        self.selected = [
            DurationOrder(selected["models"][name]["point"])
            for name in selected["arms"]
        ]

    def measure(self, obs, raw, prev, one, y):
        base = super().measure(obs, raw, prev, one, y)
        h, _, q = obs[0]
        ctx = prior.context(torch.from_numpy(obs[3]))
        p = predict(self.selected, ctx, raw, prev[:, 12], self.select[0])
        assert ((p >= -1e-12) & (p <= 1 + 1e-12)).all()
        target = y[h, q]
        g = (one[obs[0]] - target) ** 2 - (p - target) ** 2
        g[:, 5] = (g[:, 5] + g[:, -1]) * 0.5
        return np.concatenate([g[:, :-1], base], axis=1)


def report(path=f.ROOT / "rtm-autoresearch-5381-stream-regularized.json"):
    selected = bounds.read(path, LOCK)
    learned = bounds.read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", matched.LOCK
    )
    old = bounds.read(f.ROOT / "rtm-autoresearch-5374-stream-matched.json", OLD)
    assert (
        selected["arms"] == learned["arms"] == ["internal", "common", "direct", "other"]
    )
    assert tuple(old["methods"]) == matched.NAMES
    study, ref, test, _ = gate.run_study(
        partial(Study, selected, learned),
        f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json",
    )
    assert (
        old["test"] == test
        and old["train"] == learned["train"] == ref["train"] == selected["train"]
    )
    assert old["hashes"] == study.reader.hashes
    # Open the archived outcome coefficients only after all forecasts and scores exist.
    audit = bounds.read(
        f.ROOT / "rtm-autoresearch-5377-stream-pooled.json", bounds.LOCK
    )
    assert audit["test"] == test
    error = study.request_error
    blocks, gains = study.blocks, {}
    for key, v in blocks.items():
        g = study.windows[key] / study.population[key][:, None, None, None]
        gains[key] = g
        error = max(error, float(abs(v.mean(0) - g[0]).max()))
        for x, name in ((g, "gains"), (v, "blocks")):
            error = max(error, float(abs(x[..., 9:] - np.array(old[name][key])).max()))
        for l, arm in enumerate(audit["termArms"]):
            point = np.asarray(selected["models"][arm]["point"])
            col = 0 if arm == "internal" else NAMES.index(arm)
            terms = np.asarray(audit["terms"][key])[:, :, :, l]
            check = terms.reshape(*terms.shape[:3], 148) @ bounds.features(point)[1:]
            error = max(
                error,
                float(
                    abs(g[..., NAMES.index("prev_odds")] + check - g[..., col]).max()
                ),
            )
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 432
    comparison, losses = {}, {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), float(means[-1]), old["comparison"][arm][2]]
        losses[arm] = sum(
            (v[1:, :, j, :] < -1e-12).sum((0, 1)) for v in gains.values()
        ).tolist()
    summary["pass"] = (
        summary["pass"]
        and all(v[0] == 0 for v in losses.values())
        and all(v[0] > v[2] for v in comparison.values())
    )
    lists = switch.past.allocation.lists
    return {
        "run": 5382,
        "registration": REG,
        "sources": [LOCK, matched.LOCK, OLD, bounds.LOCK, switch.past.PACK],
        "test": test,
        "train": ref["train"],
        "hashes": study.reader.hashes,
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": switch.base.RATES,
        "windows": gate.direct.WINDOWS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "blocks": lists(blocks),
        "gains": lists(gains),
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
