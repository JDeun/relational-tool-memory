"""R5367. Score partial trust and retain label-independent curvature per regime."""

import json

import numpy as np
import rtm_carry_online_budget_stream_switch as switch
import rtm_carry_online_budget_stream_timing as timing
import torch

REG = "9d3553323bf405bae31f8d6f47fce2d6cecf5241"
CERT = "2e247cfcea22075cc51587c2b613176e9cb0d881a0f5a8f4c035c211e3e7557a"
gate, f, prior = switch.gate, switch.f, switch.prior
NAMES = (
    "blend",
    *switch.NAMES[1:7],
    "first",
    "odds",
    "prior",
    "F",
    "switch",
    "reverse",
    "randomized",
)
FIXED = (0.0, 0.75)
SHARED = [switch.NAMES.index(name) for name in NAMES[7:13]]


def curvature(p, o, use):
    if p.shape != o.shape or use.dtype != bool or use.shape != p.shape[-1:]:
        raise ValueError("Misaligned regime")
    d = (p - o) ** 2
    return np.stack([d * use, d * ~use], 1)


def evaluate(old, d, rates):
    x, y = rates
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Invalid trust rate")
    odds = old[..., 11]
    return (
        odds
        + x * (old[..., 0] - odds)
        + y * (old[..., 8] - odds)
        + x * (1 - x) * d[..., 0]
        + y * (1 - y) * d[..., 1]
    )


def measure(pred, use, actual):
    # The two sham directions must be averaged only after scoring.
    variants = pred[:, [0, 1, 2, 3, 4, 5, 6, -1]]
    first, odds, full, fixed = (pred[:, i] for i in SHARED[:4])
    np.testing.assert_array_equal(variants[:, 0], full)
    d = curvature(full, odds, use)
    a = np.where(use, *FIXED)
    blended = odds[:, None] + a * (variants - odds[:, None])
    if not ((blended >= -1e-12) & (blended <= 1 + 1e-12)).all():
        raise ValueError("Invalid blend")

    def gain(prob):
        return (first - actual) ** 2 - (prob - actual) ** 2

    g = (first[:, None] - actual) ** 2 - (blended - actual) ** 2
    g[:, 5] = (g[:, 5] + g[:, -1]) / 2
    p, o = gain(full), gain(odds)
    random = o + a * (p - o)
    avg = gain((full + odds) * 0.5)
    error = max(
        float(abs(g[:, 0] - random - a * (1 - a) * d.sum(1)).max()),
        float(abs(avg - 0.5 * (p + o) - 0.25 * d.sum(1)).max()),
    )
    assert error < 1e-12
    controls = np.stack(
        [
            gain(first),
            o,
            p,
            gain(fixed),
            np.where(use, p, o),
            np.where(use, o, p),
            random,
        ],
        1,
    )
    return np.concatenate([g[:, :7], controls, d], 1), error


class Study(switch.Study):
    request_error = 0.0

    def measure(self, obs, raw, prev, one, y):
        h, _, q = obs[0]
        use = self.select[0]
        pred = switch.predict(
            self.gates, obs, raw, prev, (np.ones_like(use), *self.select[1:])
        )
        np.testing.assert_array_equal(
            pred[:, SHARED[0]], np.broadcast_to(one[obs[0]], pred[:, SHARED[0]].shape)
        )
        gain, err = measure(pred, use, y[h, q])
        self.request_error = max(self.request_error, err)
        return gain

    def weight(self, mean, w, enabled):
        return mean * w


def unpack(z, old):
    values, d = z[..., :14], z[..., 14:]
    assert d.shape[-1] == 2 and (d >= 0).all() and np.isfinite(z).all()
    err = float(abs(values[..., 7:13] - old[..., SHARED]).max())
    for x, y, col in [(0, 0, 11), (1, 0, 0), (0, 1, 8), (1, 1, 10)]:
        err = max(err, float(abs(evaluate(old, d, (x, y)) - old[..., col]).max()))
    err = max(err, float(abs(evaluate(old, d, FIXED) - values[..., 0]).max()))
    return values, d, err


def report(path=f.ROOT / "rtm-autoresearch-5364-stream-switch.json"):
    assert f.pred.sha(path) == timing.LOCK
    proof = f.ROOT / "rtm-autoresearch-5366-stream-frontier.json"
    assert f.pred.sha(proof) == CERT
    study, ref, test, _ = gate.run_study(
        Study, f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"
    )
    old = json.loads(path.read_text())
    bounds = json.loads(proof.read_text())["results"]
    assert (
        old["hashes"] == study.reader.hashes
        and old["test"] == test
        and tuple(old["methods"]) == switch.NAMES
    )
    error = study.request_error
    blocks, gains, curves, windows = {}, {}, {}, {}
    for key, v in study.blocks.items():
        g = study.windows[key] / study.population[key][:, None, None, None]
        blocks[key], curves[key], eb = unpack(v, np.array(old["blocks"][key]))
        gains[key], windows[key], eg = unpack(g, np.array(old["gains"][key]))
        error = max(error, eb, eg, float(abs(v.mean(0) - g[0]).max()))
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert (
        len(NAMES) == 14
        and sum(len(g) for r in summary["results"].values() for g in r.values()) == 208
    )
    comparison = {}
    losses = {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), bounds[arm]["value"], bounds[arm]["target"]]
        losses[arm] = int(sum((v[1:, :, j, 0] < -1e-12).sum() for v in gains.values()))
    summary["pass"] = (
        summary["pass"]
        and not any(losses.values())
        and all(v[0] > v[2] for v in comparison.values())
    )
    lists = switch.past.allocation.lists
    return {
        "run": 5367,
        "registration": REG,
        "sources": [timing.LOCK, CERT, switch.past.PACK],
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
        "fixed": FIXED,
        "regimes": ["short", "other"],
        "blockCurves": lists(curves),
        "windowCurves": lists(windows),
        "blocks": lists(blocks),
        "gains": lists(gains),
        "comparison": comparison,
        "losses": losses,
        "error": error,
        "requestError": study.request_error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
