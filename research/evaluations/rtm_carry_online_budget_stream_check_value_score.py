"""R5394. Score decision-time learned check rankings on both frozen backbones."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_check_value as learned_routes
import torch

REG = "8890141c91d1a2f92c3dd0b90ff384baf41bca37"
PACK = "6e4b70a0718702d11ac3896625585639ecb4b54a3255a707a1d506067e9d2e77"
score = learned_routes.score
src, READOUTS, INDEX = score.src, score.READOUTS, score.INDEX
f, prior, gate, bounds, prev, LOCK = (
    src.f,
    src.prior,
    src.gate,
    src.bounds,
    src.prev,
    src.LOCK,
)
OLD = "578cb62cc7fcd6b4df7e6862f581fb8e855dd1cce2a5d230d7963c2620f80b1c"
NAMES = tuple(a + "/" + b for a in learned_routes.NAMES for b in READOUTS) + ("first",)


def cross(g, w):
    if w.ndim != 2 or w.shape[0] != 6 or not ((w >= 0) & (w <= 1)).all():
        raise ValueError("Expected five learned choices and disagreement")
    return np.concatenate([score.cross(g, w[:5]), g * w[5]], axis=1)


class Study(score.Study):
    def __init__(self, *args):
        super().__init__(*args)
        assert f.pred.sha(learned_routes.DEST) == PACK
        with np.load(learned_routes.DEST) as z:
            assert tuple(z["methods"]) == learned_routes.NAMES and z["run"] == 5393
            trained = z["testWeights"]
        np.testing.assert_array_equal(trained[:, :, 5], self.weights[:, :, 1])
        self.weights = trained

    def measure(self, obs, raw, previous, one, y):
        g = src.Study.measure(self, obs, raw, previous, one, y)
        return cross(g[:, INDEX], self.current)


def audit(x, old):
    s = len(READOUTS)
    err = float(abs(x[..., -s:] - old[..., s : 2 * s]).max())
    assert err < 1e-12 and abs(old[..., -1]).max() < 1e-12
    return np.concatenate([x, old[..., -1:]], axis=-1), err


def report(path=f.ROOT / "rtm-autoresearch-5384-stream-interval-fit.json"):
    selected = bounds.read(path, LOCK)
    joint = bounds.read(
        f.ROOT / "rtm-autoresearch-5381-stream-regularized.json", prev.LOCK
    )
    learned = bounds.read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", prev.matched.LOCK
    )
    old = bounds.read(f.ROOT / "rtm-autoresearch-5390-stream-horizon-score.json", OLD)
    assert tuple(old["methods"]) == score.NAMES and selected["groups"] == [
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
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 1152
    comparison, losses = {}, {}
    for j, arm in enumerate(ref["arms"]):
        means = np.stack(list(blocks.values()))[:, :, :, j].mean((0, 1, 2))
        comparison[arm] = [float(means[0]), float(means[60]), old["comparison"][arm][2]]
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
        "run": 5394,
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
