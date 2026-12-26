"""R2584–2587. Bound separate scaling of trust increases and decreases, hindsight only."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_residual_score as run
import torch

score = run.score
REF = "5bc5be386a478ff30bd8fe7665f5ffea4980c7d48e9b6f94573593cace9ab9fd"
LOCK = "5dfe834222339b80cef52eacf2bdfe5b51e658977b8cac83aec8751784719aee"
TARGET = ("all", "returnedRule")


def scales(a, b):
    assert (b >= 0).all()
    return np.clip(np.divide(a, 2 * b, out=(a > 0).astype(float), where=b > 0), 0, 1)


def bound(a, b, offset, tied):
    assert a.shape == b.shape == (4, 2) and offset.shape == (4,)
    axes = run.fit.study.prior.objectives()
    assert axes.shape == (599, 4)
    np.testing.assert_allclose(axes.sum(-1), 1.0, atol=1e-14, rtol=0)
    if tied:
        a, b = a.sum(1, keepdims=True), b.sum(1, keepdims=True)
    candidates = scales(axes @ a, axes @ b)
    gains = offset + candidates @ a.T - (candidates**2) @ b.T
    support = (gains * axes).sum(1)
    i = int(support.argmin())
    j = int(gains.min(1).argmax())
    lower = float(gains[j].min())
    upper = float(support[i])
    assert lower <= upper + 1e-12
    opt = scales(a, b)
    single = offset + (opt * (a - b * opt)).sum(1)
    assert upper <= single.min() + 1e-12
    return {
        "upper": upper,
        "lower": lower,
        "axes": axes[i].tolist(),
        "excluded": bool(upper < -1e-12),
        "witness": candidates[j].tolist(),
        "gains": gains[j].tolist(),
        "single": single.tolist(),
    }


def terms(p, y, up, down, mask, w):
    assert not (up * down).any() and mask.sum() > 0

    def mean(x):
        return float(np.einsum("hpt,p->ht", x, w)[mask].mean())

    a = np.array([2 * mean((y - p) * d) for d in (up, down)])
    b = np.array([mean(d * d) for d in (up, down)])
    for pair in ((0, 0), (1, 0), (0, 1), (1, 1), (0.25, 0.75)):
        r = np.array(pair)
        actual = mean((y - p) ** 2 - (y - (p + r[0] * up + r[1] * down)) ** 2)
        assert abs(r @ (a - b * r) - actual) < 1e-12
    return a, b


def report(replay):
    path = run.train.PATH.with_name("rtm-autoresearch-2583-residual.json")
    assert run.stable.model.sha(path) == REF
    ref = json.loads(path.read_text())
    assert ref["train"] == LOCK
    raw, _, _, _ = run.joint.verify(run.gate.cf.SOURCE)
    ctx = run.joint.old.score.test.prepare(replay)
    coef, heads = run.residual.load(LOCK)
    validation = score.trial.review.previous
    y = validation.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    early = ctx[4]["internal"]
    rows = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        x, _, active, b, f = run.prev.inputs(replay, ctx, stop)
        idx = (*np.indices(stop.shape), stop)
        features = run.prev.fit.features(x, f - b, True)
        direct = np.tanh(raw["direct"][idx])
        v = np.tanh(raw["internal"][idx])
        a = np.clip(1 + run.fold(features, direct, coef), 0, 1)
        h = heads["internal"]
        c = np.clip(
            a
            + run.fold(features, direct, h["folded"])
            + run.fold(features, v, h["theta"]),
            0,
            1,
        )
        up = (f - b) * np.maximum(c - a, 0)
        down = (f - b) * np.minimum(c - a, 0)
        p = b + (f - b) * a
        np.testing.assert_array_equal(p[~active], b[~active])
        np.testing.assert_array_equal((up + down)[~active], 0)
        errors, masks = validation.risks(np.stack([p, p + up + down]))
        for k, r in zip(("direct", "internal"), errors, strict=True):
            assert abs(r.mean() - ref["profiles"][name]["brier"][k]) < 1e-12
        for phase in TARGET:
            mask = masks[phase].reshape(384, 64)
            lin, sq = terms(p, y, up, down, mask, run.train.W)
            comparisons = {
                k: ref["rows"][f"{name}/{k}/{phase}"]["mean"] for k in run.MAIN
            }
            best = min(comparisons, key=comparisons.get)
            offset = comparisons[best] - comparisons["direct"]
            gain = lin - sq
            assert abs(gain.sum() - comparisons["direct"]) < 1e-12
            rows[f"{name}/{phase}"] = {
                "a": lin.tolist(),
                "b": sq.tolist(),
                "gain": gain.tolist(),
                "best": best,
                "offset": offset,
            }
    a, b, delta = (
        np.array([r[k] for r in rows.values()]) for k in ("a", "b", "offset")
    )
    results = {}
    for k, d in (("direct", np.zeros(4)), ("best", delta)):
        free = bound(a, b, d, False)
        tied = bound(a, b, d, True)
        assert tied["upper"] <= free["upper"] + 1e-12
        results[k] = {"free": free, "tied": tied}
    return {
        "run": 2587,
        "source": REF,
        "order": list(rows),
        "rows": rows,
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        doc = report(score.trial.prior.replay())
    print(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False))
