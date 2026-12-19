"""R5398. Change only the post-check readout, using the pre-check pair."""

import json
from functools import partial

import numpy as np
import rtm_carry_online_budget_stream_check_value_ignore as ignore
import torch

REG = "590b5c2825eda952d02c6264c42b4e4673e36035"
CHECK = "c4e00e3676b0610cabc56b84465ab0a6fe1d8b60cd60efbea8eab590900a8664"
old_score, fit = ignore.parent.test, ignore.fit
OLD, PACK = ignore.parent.LOCK, old_score.PACK
src, READOUTS, INDEX = old_score.src, old_score.READOUTS, old_score.INDEX
f, prior, gate, bounds, prev, LOCK = (
    src.f,
    src.prior,
    src.gate,
    src.bounds,
    src.prev,
    src.LOCK,
)
A = [0, 1, 3, 4]
B = [7, 8, 9, 10]
NAMES = (
    tuple(prefix + READOUTS[i] for prefix in ("low/", "high/") for i in A)
    + READOUTS
    + ("first",)
)


def split(d, chosen, cut):
    if (
        d.shape != chosen.shape
        or d.shape[-1] % 2
        or not (
            0 < cut < 1 and ((d >= 0) & (d <= 1) & (chosen >= 0) & (chosen <= 1)).all()
        )
    ):
        raise ValueError("Expected aligned probabilities")
    np.testing.assert_array_equal(chosen[..., ::2] + chosen[..., 1::2], 1)
    both = (d[..., ::2] < cut) & (d[..., 1::2] < cut)
    keep = chosen * np.repeat(both, 2, axis=-1)
    return np.stack([keep, chosen - keep], axis=1)


def allocations():
    assert f.pred.sha(fit.DEST) == PACK
    with np.load(fit.DEST) as z:
        w = z["coefficients"]
        model = ignore.parent.CheckValue(w)
    threshold = -w[4, 1] / w[4, 5]
    out = []
    for i in range(4):
        values, h, b = fit.batch(False, i)
        raw = model(*values).numpy()
        chosen = fit.routes.fb.pairs.allocation(raw[..., 4])
        parts = split(raw[..., 5], chosen, threshold)
        ix = (9 * h + b).ravel()
        out.append(
            [
                [
                    np.bincount(ix, y.ravel(), minlength=256 * 9).reshape(256, 9) / 128
                    for y in x
                ]
                for x in parts
            ]
        )
    return np.stack(out)


class Study(old_score.Study):
    def __init__(self, *args):
        super().__init__(*args)
        parts = allocations()
        np.testing.assert_array_equal(parts.sum(2), self.weights[:, :, 4])
        self.weights = parts

    def measure(self, obs, raw, previous, one, y):
        g = src.Study.measure(self, obs, raw, previous, one, y)[:, INDEX]
        return np.concatenate([g * w for w in self.current], axis=1)


def combine(z):
    low, high = np.split(z, 2, axis=-1)
    return np.concatenate(
        [
            low[..., A] + high[..., B],
            high[..., A] + low[..., B],
            low + high,
            np.zeros_like(low[..., :1]),
        ],
        axis=-1,
    )


def audit(x, old):
    v = combine(x)
    err = float(abs(v[..., 8:20] - old[..., 48:60]).max())
    assert err < 1e-12
    return v, err


def report(path=f.ROOT / "rtm-autoresearch-5384-stream-interval-fit.json"):
    selected = bounds.read(path, LOCK)
    joint = bounds.read(
        f.ROOT / "rtm-autoresearch-5381-stream-regularized.json", prev.LOCK
    )
    learned = bounds.read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", prev.matched.LOCK
    )
    old = bounds.read(
        f.ROOT / "rtm-autoresearch-5394-stream-check-value-score.json", OLD
    )
    assert tuple(old["methods"]) == old_score.NAMES and selected["groups"] == [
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
    earlier = bounds.read(
        f.ROOT / "rtm-autoresearch-5397-stream-check-value-ignore.json", CHECK
    )
    blocks, gains, details = {}, {}, {}
    for key, v in study.blocks.items():
        g = study.windows[key] / study.population[key][:, None, None, None]
        blocks[key], eb = audit(v, np.array(old["blocks"][key]))
        gains[key], eg = audit(g, np.array(old["gains"][key]))
        details[key] = g
        low = np.array(earlier["blocks"][key])
        error = max(
            error,
            float(abs(v[..., 0] - (low[..., 1] - low[..., 0])).max()),
            eb,
            eg,
            float(abs(v.mean(0) - g[0]).max()),
        )
    assert error < 1e-12, error
    summary = prior.summarize(blocks, NAMES)
    assert sum(len(g) for r in summary["results"].values() for g in r.values()) == 320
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
        "run": 5398,
        "registration": REG,
        "sources": [
            CHECK,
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
        "groupBlocks": lists(study.blocks),
        "groupGains": lists(details),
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
