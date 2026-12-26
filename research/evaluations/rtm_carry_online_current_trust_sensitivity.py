"""R2478–2480. Joint bootstrap and deletion diagnostics on development histories."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_revise_score as score
import torch

train = score.train
old = score.old
LOCK = "f0e44760e3955908953c4129f32042d7bcda8e06e89d99bcf07d3b3fd4740dfd"


def predictions(replay, ctx, stop, weights):
    b, q = replay[:2]
    h, p = np.indices(stop.shape)
    idx = h, p, stop
    with np.load(train.data.PATH) as d, np.load(train.parent.fit.PATH) as r:
        j = d["test_j"][idx]
        wrong = (ctx[2] >> j) & 1
        prior = r["alpha"][train.READ.index("internal")][idx]
        raw = {k: np.tanh(a[idx]) for k, a in zip(train.READ, r["scores"], strict=True)}
    lag = np.arange(64) - ctx[1][h, stop][..., None] - 2
    f = np.where(lag >= 0, q[j + 1, h, p], b)
    out = {"full": f, "prior": b + prior[..., None] * (f - b)}
    terms = [
        1.0,
        stop[..., None] / 3.0,
        wrong[..., None],
        np.maximum(lag, 0) / 64.0,
        abs(f - b),
        abs(2 * b - 1),
        abs(2 * f - 1),
        ((b < 0.5) & (f > 0.5)) | ((b > 0.5) & (f < 0.5)),
    ]
    for key in (score.CANDIDATE, *score.MAIN):
        if key in out:
            continue
        tag, k = key.split("_")
        u, v = np.reshape(weights[key], (2, -1))
        assert len(u) == (8 if tag == "live" else 3)
        alpha = 1 + sum(
            t * (a + c * raw[k][..., None])
            for t, a, c in zip(terms[: len(u)], u, v, strict=True)
        )
        out[key] = b + (f - b) * alpha.clip(0.0, 1.0)
    loss, masks = score.trial.review.previous.risks(np.stack(list(out.values())))
    return dict(zip(out, loss, strict=True)), masks


def contrast(delta, mask, draws):
    numerator = (delta * mask).sum(-1).ravel()
    sizes = mask.sum(-1).ravel()
    assert np.all(sizes.sum() > sizes)
    point = numerator.sum() / sizes.sum()
    den = draws @ sizes
    assert (den > 0).all()
    boot = (draws @ numerator) / den
    omit = (numerator.sum() - numerator) / (sizes.sum() - sizes)
    top = int(numerator.argmax())
    return {
        "mean": float(point),
        "minLeaveOneOut": float(omit.min()),
        "maxContributor": top,
        "withoutMax": float(omit[top]),
        "n": int(sizes.sum()),
    }, boot


def simultaneous(points, bootstrap):
    scale = bootstrap.std(0, ddof=1)
    if (scale <= 0).any():
        return None, None
    maximum = ((bootstrap - points) / scale).max(1)
    critical = float(np.quantile(maximum, 0.95))
    return critical, points - critical * scale


def report(replay):
    path = train.PATH.with_name("rtm-autoresearch-2477-revise.json")
    for f, sha in [
        (path, LOCK),
        (train.PATH, score.FIT),
        (train.parent.fit.PATH, train.PAIRS),
        (train.data.PATH, old.SOURCE),
    ]:
        assert train.model.sha(f) == sha
    ref = json.loads(path.read_text())
    ctx = old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    weights = json.loads(train.PATH.read_text())["weights"]
    rows = {}
    samples = []
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        loss, masks = predictions(replay, ctx, stop, weights)
        for key in score.MAIN:
            for phase in score.TARGET:
                r, draw = contrast(
                    loss[key] - loss[score.CANDIDATE], masks[phase], ctx[-1]
                )
                g = ref["profiles"][name]["gains"][key][phase]
                assert r["n"] == g["n"]
                np.testing.assert_allclose(r["mean"], g["mean"], rtol=0, atol=1e-13)
                np.testing.assert_allclose(
                    np.quantile(draw, [0.025, 0.975]), g["bounds"], rtol=0, atol=1e-13
                )
                rows[f"{name}/{key}/{phase}"] = r
                samples.append(draw)
    assert len(rows) == 32 and len(ctx[-1]) == 20000
    critical, lower = simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {"run": 2480, "source": LOCK, "critical": critical, "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
