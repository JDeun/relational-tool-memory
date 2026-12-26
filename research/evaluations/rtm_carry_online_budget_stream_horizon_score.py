"""R5390. Cross frozen verification allocations with fixed paired forecasts."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_horizon as routes
import rtm_carry_online_budget_stream_interval_score as src
import torch

REG = "d2ebd1a1060304c0f5b74ba62b7c25b066cf02af"
PACK = "8caf0df17d95447cd544d80f965347e24b6bc8d6b471a6482f3ecd74fe95ec7a"
OLD = "ec97f1418c5bbc7dd4d5e67c0c9faa19f70da428e0c2cfc3b493560909c8b8b2"
f, prior, gate, bounds, prev, LOCK = (
    src.f,
    src.prior,
    src.gate,
    src.bounds,
    src.prev,
    src.LOCK,
)
READOUTS = (
    "interval",
    "off",
    "common",
    "direct",
    "other",
    "sham",
    "bilinear",
    "old_prev_matched",
    "old_prev_off",
    "old_prev_direct",
    "old_prev_other",
    "old_prev_odds",
)
INDEX = [src.NAMES.index(k) for k in READOUTS]
NAMES = tuple(a + "/" + b for a in routes.METHODS for b in READOUTS) + ("first",)


def cross(g, w):
    if (
        g.ndim != 3
        or g.shape[1] != len(READOUTS)
        or w.shape != (len(routes.METHODS), g.shape[2])
        or not ((w >= 0) & (w <= 1)).all()
    ):
        raise ValueError("Inconsistent allocations")
    return (g[:, None] * w[None, :, None, :]).reshape(g.shape[0], -1, g.shape[-1])


class Study(src.Study):
    def __init__(self, *args):
        super().__init__(*args)
        assert f.pred.sha(routes.DEST) == PACK
        with np.load(routes.DEST) as z:
            assert tuple(z["methods"]) == routes.METHODS and z["run"] == 5389
            self.weights = z["testWeights"]
            np.testing.assert_array_equal(self.weights[:, :, 1], self.pack[:, :, 0])

    def __call__(self, i, name, j, seed, obs, *args):
        h, b, _ = obs[0]
        self.current = self.weights[i, f.SCHEDULES.index(name)][:, h, b]
        super().__call__(i, name, j, seed, obs, *args)

    def measure(self, obs, raw, previous, one, y):
        scores = super().measure(obs, raw, previous, one, y)
        return cross(scores[:, INDEX], self.current)

    def weight(self, mean, w, enabled):
        # Each path was weighted before summing over possible replies.
        return mean


def audit(x, old):
    s = len(READOUTS)
    np.testing.assert_allclose(x[..., s : 2 * s], old[..., INDEX], atol=1e-12, rtol=0)
    first = old[
        ..., src.NAMES.index("old_prev_first") : src.NAMES.index("old_prev_first") + 1
    ]
    assert abs(first).max() < 1e-12
    return np.concatenate([x, first], axis=-1), float(
        abs(x[..., s : 2 * s] - old[..., INDEX]).max()
    )


def report(path=f.ROOT / "rtm-autoresearch-5384-stream-interval-fit.json"):
    selected = bounds.read(path, LOCK)
    joint = bounds.read(
        f.ROOT / "rtm-autoresearch-5381-stream-regularized.json", prev.LOCK
    )
    learned = bounds.read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", prev.matched.LOCK
    )
    old = bounds.read(f.ROOT / "rtm-autoresearch-5385-stream-interval-score.json", OLD)
    assert tuple(old["methods"]) == src.NAMES and selected["groups"] == [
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
    blocks, gains = {}, {}
    for key, v in study.blocks.items():
        g = study.windows[key] / study.population[key][:, None, None, None]
        blocks[key], eb = audit(v, np.array(old["blocks"][key]))
        gains[key], eg = audit(g, np.array(old["gains"][key]))
        error = max(error, eb, eg, float(abs(v.mean(0) - g[0]).max()))
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 960
    comparison, losses = {}, {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), float(means[12]), old["comparison"][arm][2]]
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
        "run": 5390,
        "registration": REG,
        "sources": [
            PACK,
            LOCK,
            prev.LOCK,
            OLD,
            prev.matched.LOCK,
            prev.switch.past.PACK,
        ],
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
