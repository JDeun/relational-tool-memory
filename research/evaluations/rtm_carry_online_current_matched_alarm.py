"""R2284–2287. Match training stopping masses, not just the number of reviews."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_read as read
import rtm_carry_online_current_alarms as dev
import rtm_carry_online_current_distill as distill
import torch

trial = dev.trial
W = dev.W
FROZEN = "f70cbdb18a0fb35da3777d87616ef9c79403e82a82003641954d4017e04464ff"
TRAIN = "0209ed9a6be2d83e7a3fd58c9909c2035c10f1fca9abccb91e50e6fdd1e64172"
CONTROLS = ("direct", "mlp", "relationOff")


def boundary(scores, mass, target):
    if not (0 <= target <= mass.sum() + 1e-12):
        raise ValueError("invalid requested mass")
    if not target:
        return [None, 0.0]
    if abs(target - mass.sum()) < 1e-13:
        return [None, 1.0]
    mask = mass > 0
    values, idx = np.unique(-scores[mask], return_inverse=True)
    weight = np.bincount(idx.ravel(), weights=mass[mask])
    cumulative = np.cumsum(weight)
    j = np.searchsorted(cumulative, target)
    if abs(cumulative[j] - target) < 1e-13 and j + 1 < len(values):
        a, b = -values[j], -values[j + 1]
        mid = (a + b) / 2
        if b < mid < a:
            return [float(mid), 0.5]
        return [float(a), 1.0]
    frac = (target - (cumulative[j - 1] if j else 0)) / weight[j]
    assert -1e-10 <= frac <= 1 + 1e-10
    return [float(-values[j]), float(np.clip(frac, 0, 1))]


def conditional(x, rule):
    cut, p = rule
    if cut is None:
        return np.full(x.shape, p, float)
    return np.where(x == cut, p, (x > cut).astype(float))


def stops(x, rules):
    c = np.stack([conditional(x[..., j], r) for j, r in enumerate(rules)], axis=-1)
    left = np.concatenate(
        [np.ones_like(c[..., :1]), np.cumprod(1 - c, axis=-1)], axis=-1
    )
    return np.concatenate([c * left[..., :-1], left[..., -1:]], axis=-1)


def rates(p):
    return np.einsum("hpt,p->t", p, W) / len(p)


def fit(x, target):
    mass = np.broadcast_to(W[None], x.shape[:2]).copy() / len(x)
    out = []
    for j in range(3):
        rule = boundary(x[..., j], mass, target[j])
        out.append(rule)
        mass *= 1 - conditional(x[..., j], rule)
    np.testing.assert_allclose(rates(stops(x, out)), target, atol=1e-12, rtol=0)
    return out


def compute(x, k, w):
    if k == "mlp":
        return read.fit.scores(None, x, k, w).numpy()
    assert k == "direct"
    z = read.model.write(x.reshape(-1, 2, 8), w)
    prod = z[..., 0] * z[..., 1]
    d = prod[:, ::2] - prod[:, 1::2]
    return (d[:, 3] - d.mean(-1)).reshape(x.shape[:-2]).numpy()


def logits():
    assert (
        read.model.sha(distill.PATH) == TRAIN
        and read.model.sha(read.anchor.PATH) == FROZEN
    )
    (weights,) = read.weights()
    tr, te, _, cut = read.anchor.load(trial.data.REWARD)
    with np.load(distill.PATH) as f, np.load(read.anchor.PATH) as g:
        assert str(f["source"]) == str(g["source"]) == trial.data.REWARD
        assert str(f["weights"]) == str(g["weights"]) == distill.WEIGHTS
        assert tuple(g["names"]) == read.NAMES
        train = {"internal": f["scores"], "relationOff": np.zeros((128, 9, 8))}
        test = {n: g["scores"][read.NAMES.index(n)] for n in (*CONTROLS, "internal")}
        for k in ("direct", "mlp"):
            w = torch.from_numpy(weights[k])
            train[k] = compute(tr, k, w)
            np.testing.assert_allclose(compute(te, k, w), test[k], rtol=0, atol=1e-10)
        for d, x in ((train, tr), (test, te)):
            offset = np.log((x.numpy()[..., :3, 0, 5] + 1e-5) / (cut + 1e-5))
            for n in d:
                d[n] = offset + 2 * np.tanh(d[n][..., :3])
                if d is test:
                    j = g["choices"][read.NAMES.index(n)]
                    np.testing.assert_array_equal(
                        (stops(d[n], [[0, 1]] * 3)).argmax(-1), trial.choose(j, 4)
                    )
    return train, test


def risk_of_randomized_stop(p, risks):
    return np.einsum("hpo,ohpt,p->ht", p, risks, W).reshape(3, 128, 64)


def report(replay):
    steps, flips, _ = trial.verify(*replay)
    train, test = logits()
    original = {k: stops(x, [[0, 1]] * 3) for k, x in test.items()}
    target = rates(stops(train["internal"], [[0, 1]] * 3))
    rules = {k: fit(train[k], target) for k in CONTROLS}
    p = {k: stops(test[k], rules[k]) for k in CONTROLS}
    p["random"] = np.broadcast_to(target, original["internal"].shape)
    p.update({"before_" + k: original[k] for k in CONTROLS})
    internal = original["internal"]
    q = replay[1][1:5]
    review = trial.review
    raw, masks = review.previous.risks(q)
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    loss = (q - y) ** 2
    score = risk_of_randomized_stop(internal, loss)
    ref = q[internal.argmax(-1), np.arange(384)[:, None], np.arange(9)]
    np.testing.assert_allclose(
        score, review.previous.risks(ref[None])[0][0], atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        risk_of_randomized_stop(p["random"], loss),
        np.einsum("o,oijk->ijk", target, raw),
        atol=1e-13,
        rtol=0,
    )
    draws = review.paired.draws()
    rows = {}
    for name, a in p.items():
        np.testing.assert_allclose(a.sum(-1), 1, atol=1e-12, rtol=0)
        assert a.min() >= 0
        visible = np.stack(
            [
                np.where(np.arange(64) >= steps[:, j, None, None], a[..., j, None], 0)
                for j in range(4)
            ],
            axis=-1,
        )
        assert trial.prefix.audit(visible, steps, flips)[1] < 1e-10
        delta = risk_of_randomized_stop(a, loss) - score
        row = {
            k: trial.compare(delta, masks[k], draws) for k in ("all", "returnedRule")
        }
        row["rates"] = rates(a).tolist()
        row["variation"] = float(abs(rates(a) - rates(internal)).sum() / 2)
        row["changed"] = float(((1 - (a * internal).sum(-1)) @ W).mean())
        rows[name] = row
    smallest = min(
        rows[n][k]["bounds"][0]
        for n in (*CONTROLS, "random")
        for k in ("all", "returnedRule")
    )
    return {
        "run": 2287,
        "train": TRAIN,
        "scores": FROZEN,
        "source": trial.LOCK,
        "target": target.tolist(),
        "internal": rates(internal).tolist(),
        "rules": rules,
        "gains": rows,
        "pass": bool(smallest > 0 and rows["relationOff"]["changed"] >= 0.01),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
