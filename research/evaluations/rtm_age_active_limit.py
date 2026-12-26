"""R1058. Bound gain from fixed mixtures or a monotone choice between active predictors."""

import json

import numpy as np
import rtm_age_active_weight as prior
import rtm_monotone_limit as iso
import torch

b, root = prior.b, prior.root
SOURCE = "8ced820efd83195766c7e5121461005869215c46f5ce627d1bbf79348b7cea17"


def solve(errors):
    # Minimise the convex quadratic on the simplex using pairwise mass transfers.
    n = len(errors)
    gram = errors @ errors.T / errors.shape[1]
    w = np.eye(n)[np.argmin(gram.diagonal())]
    for step in range(10000):
        grad = 2 * gram @ w
        i, j = grad.argmin(), np.where(w > 0, grad, -np.inf).argmax()
        if w @ grad - grad[i] <= 1e-12:
            break
        denom = 2 * (gram[i, i] + gram[j, j] - 2 * gram[i, j])
        assert denom > 0 and i != j
        amount = min(w[j], (grad[j] - grad[i]) / denom)
        w[i] += amount
        w[j] -= amount
    assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
    pred = w @ errors
    loss = float(np.mean(pred**2))
    grad = 2 * errors @ pred / len(pred)
    gap = float(w @ grad - grad.min())
    assert abs(loss - w @ gram @ w) < 1e-12 and -1e-12 <= gap < 1e-8
    return w, loss, max(gap, 0), step


def check():
    iso.check()
    rng = np.random.default_rng(105801)
    for _ in range(128):
        a, c = rng.normal(size=(2, 16))
        d = c - a
        opt = np.clip(-(a @ d) / (d @ d), 0, 1)
        _, loss, gap, _ = solve(np.stack([a, c, c]))
        assert abs(((a + d * opt) ** 2).mean() - loss) < 1e-12 and gap < 1e-12
    _, loss, gap, _ = solve(np.eye(11))
    assert abs(loss - 1 / 121) < 1e-12 and gap < 1e-12


def oracle(d, t, axis):
    a = (d * t).sum(axis, keepdims=True)
    b = (d * d).sum(axis, keepdims=True)
    z = np.divide(a, b, out=np.zeros_like(b), where=b > 0).clip(0, 1)
    return float(((t - d * z) ** 2).mean())


def bound(y, arms, active, scores):
    ref = min(scores.values())

    def emit(loss, gap=0.0):
        upper = float(ref - loss + gap + 1e-12)
        return {"loss": loss, "gap": gap, "gainUpper": upper, "below": upper < 0.0005}

    errors = np.stack([(x - y).ravel() for x in arms.values()])
    for k, loss in zip(arms, (errors**2).mean(1), strict=True):
        assert abs(loss - scores[k]) < 1e-12
    w, loss, gap, n = solve(errors)
    const = emit(loss, gap) | {
        "weights": dict(zip(arms, w.tolist(), strict=True)),
        "steps": n,
    }
    d = arms["phase_robust"] - arms["live_bilinear"]
    t = y - arms["live_bilinear"]
    episode = oracle(d, t, -1)
    free = oracle(d, t, ())
    assert free <= episode + 1e-12
    out = {"constant": const, "perEpisode": emit(episode), "perRequest": emit(free)}
    for k, sign in (("up", 1), ("down", -1)):
        q, slack = iso.solve(sign * active.ravel(), d.ravel(), t.ravel())
        loss = float(((t.ravel() - q * d.ravel()) ** 2).mean())
        assert (
            free <= loss + 1e-12
            and loss <= min(float((t**2).mean()), float(((d - t) ** 2).mean())) + 1e-12
        )
        out[k] = emit(loss, slack) | {"levels": len(np.unique(q))}
    return {"best": min(scores, key=scores.get), "brier": ref, "policies": out}


def report():
    check()
    archive = b.fresh.read(prior.PATH)
    old = b.fresh.read(prior.direct.PATH)
    assert prior.digest(archive) == SOURCE and prior.digest(old) == prior.earlier.FROZEN
    scores = json.loads((root / "rtm-autoresearch-1057-weight.json").read_bytes())
    assert scores["forecasts"] == SOURCE
    panels = {}
    for k, (_, y, _) in prior.earlier.score.controls().items():
        arms = {"age_both": np.asarray(old["base"]["tool"][k])}
        arms.update(
            {
                n: np.asarray(item["tool"][k])
                for n, item in (old["outputs"] | archive["outputs"]).items()
            }
        )
        assert len(arms) == 11
        panels[k] = bound(
            y, arms, np.array(old["base"]["active"][k]), scores["tool"][k]["brier"]
        )
    return {
        "run": 1058,
        "source": SOURCE,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
