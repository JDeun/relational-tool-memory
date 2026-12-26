"""R5388. Apply only previous selected checks to the range-conditioned forecast."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_feedback_paths as paths
import rtm_carry_online_budget_stream_interval_score as interval
import torch

from research.runtime.rtm_order_interval import OrderInterval

REG = "26e205db488c9b2fa1b1e2b78d1282a8a784db22"
LOCK = "aed2945fc26540460c39530c6fde3d59b333efaa6508498f80e94c90a5f233a1"
PREV = "ec97f1418c5bbc7dd4d5e67c0c9faa19f70da428e0c2cfc3b493560909c8b8b2"
prev = interval.prev
prior, gate, f = prev.prior, prev.gate, prev.f
ARMS = ("interval", "off", "common", "direct", "other", "bilinear")
ALTS = ("reset", "persistent", "last", "observation", "rotated", "reverse")
NAMES = ("reply", *ARMS[1:], *ALTS, *("old_" + k for k in interval.NAMES))
AUDIT = [interval.NAMES.index(k) for k in (*ARMS, "old_prev_odds")]
INDICES = [paths.NAMES.index(k) for k in ALTS]


def decompose(pred, odds, one, y):
    base = (one - y) ** 2
    g = base - (pred - y) ** 2
    ref = base - (odds - y) ** 2
    return np.concatenate(
        [g, ref[:, None], (pred - odds[:, None]) ** 2, g - ref[:, None]], 1
    )


def project(mean, w, a, c):
    if mean.shape != (19, len(w)) or a.shape != c.shape or a.shape != (9, len(w)):
        raise ValueError("Inconsistent moment dimensions")
    full, ref, d, delta = mean[:6], mean[6], mean[7:13], mean[13:]
    fixed = ref * w
    joint = fixed + a[0] * delta + (a[0] - c[0]) * d
    alternatives = fixed + a[INDICES] * delta[0] + (a[INDICES] - c[INDICES]) * d[0]
    for method, target in (("long", fixed), ("short", full * w)):
        i = paths.NAMES.index(method)
        reconstructed = fixed + a[i] * delta + (a[i] - c[i]) * d
        np.testing.assert_allclose(
            reconstructed, np.broadcast_to(target, full.shape), atol=1e-12, rtol=0
        )
    return np.vstack([joint, alternatives, full * w, fixed])


class Study(prev.switch.Study):
    def __init__(self, selected, *args):
        super().__init__(*args)
        self.models_interval = [
            OrderInterval(selected["models"][name]["point"])
            for name in selected["arms"]
        ]
        assert f.pred.sha(paths.DEST) == LOCK
        with np.load(paths.DEST) as z:
            assert tuple(z["methods"]) == paths.NAMES and z["run"] == 5387
            np.testing.assert_array_equal(z["testWeight"], self.pack[:, :, 0])
            self.moments = np.stack([z["testFirst"], z["testSecond"]])

    def __call__(self, i, name, j, seed, obs, *args):
        h, b, _ = obs[0]
        self.current = self.moments[:, i, f.SCHEDULES.index(name)][:, :, h, b]
        super().__call__(i, name, j, seed, obs, *args)

    def measure(self, obs, raw, prev_pred, one, y):
        h, _, q = obs[0]
        ctx = prior.context(torch.from_numpy(obs[3]))
        odds = prev_pred[:, 12]
        args = torch.from_numpy(odds), torch.from_numpy(self.select[0])
        z = torch.from_numpy(raw)
        pred = np.stack(
            [
                self.models_interval[j](ctx, z[:, k], *args).numpy()
                for j, k in ((0, 0), (0, 1), (1, 1), (2, 2), (3, 4), (0, 8))
            ],
            axis=1,
        )
        return decompose(pred, odds, one[obs[0]], y[h, q])

    def projection(self, key, u, j, valid, mass, w, window):
        self.target = self.current[:, :, valid]

    def weight(self, mean, w, enabled):
        return project(mean, w, *self.target)


def append(values, old):
    err = float(abs(values[..., 12:] - old[..., AUDIT]).max())
    return np.concatenate([values[..., :12], old], -1), err


def report():
    selected = prev.bounds.read(
        f.ROOT / "rtm-autoresearch-5384-stream-interval-fit.json", interval.LOCK
    )
    old = prev.bounds.read(
        f.ROOT / "rtm-autoresearch-5385-stream-interval-score.json", PREV
    )
    assert tuple(old["methods"]) == interval.NAMES and selected["arms"] == [
        "internal",
        "common",
        "direct",
        "other",
    ]
    study, ref, test, _ = gate.run_study(
        partial(Study, selected), f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"
    )
    assert (
        old["test"] == test
        and old["train"] == ref["train"] == selected["train"]
        and old["hashes"] == study.reader.hashes
    )
    blocks, gains = {}, {}
    error = 0.0
    for key, v in study.blocks.items():
        g = study.windows[key] / study.population[key][:, None, None, None]
        blocks[key], eb = append(v, np.asarray(old["blocks"][key]))
        gains[key], eg = append(g, np.asarray(old["gains"][key]))
        error = max(error, eb, eg, float(abs(v.mean(0) - g[0]).max()))
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 752
    comparison, losses = {}, {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), float(means[6]), old["comparison"][arm][2]]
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
        "run": 5388,
        "registration": REG,
        "sources": [LOCK, PREV, interval.LOCK, prev.switch.past.PACK],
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
