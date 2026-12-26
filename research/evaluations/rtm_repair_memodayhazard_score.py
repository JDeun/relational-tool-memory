"""R8665. Answer the selected probes only, then compare outcomes on the same orders."""

import numpy as np
import rtm_repair_memodayhazard_data as data
from rtm_repair_memodayhazard_policy import ARMS
from rtm_repair_memodayhazard_service import generate, observe


def decode(public, observed):
    channel = np.where(observed < 0, public["history"][..., -1], observed)
    x = public["changes"]
    return np.where(channel[..., None] == 0, x, x[..., ::-1])


def choose(dates, score):
    return np.where(score >= 0, dates[..., 0], dates[..., 1])


def predict(public, decoded, model, raw, lock):
    p = public["prompt"]
    code = decoded[..., 0] * 2 + decoded[..., 1]
    dates = public["dates"]
    z = raw["score"][:, p, code]
    day = choose(dates, z)
    values = raw["values"].argmax(-1)
    internal = values[np.arange(3).reshape(3, 1, 1, 1, 1), p, day]
    scores = [raw["direct"][:, p, code[0]]]
    for weights in (lock["hidden"][model, 0], lock["text"][0]):
        table = weights @ np.array(data.prior.GRID).T
        scores.append(np.broadcast_to(table[p, code[0]], scores[0].shape))
    return np.concatenate((internal, choose(dates, np.stack(scores, 1))), axis=1)


def bounds(hits):
    # Average within each group before paired bootstrap. The same orders and
    # intervention noise are shared by all paths that query them.
    x = hits.mean(axis=(1, -1)).transpose(0, 2, 1, 3)
    gaps = x[:, :, :1] - x[:, :, 1:]
    draw = np.random.default_rng(866403).integers(512, size=(4096, 512))
    weights = np.stack([np.bincount(row, minlength=512) for row in draw]) / 512
    samples = gaps @ weights.T
    return np.quantile(samples, [0.025, 0.975], axis=-1).transpose(1, 2, 3, 0)


def score(hits, calls):
    rate = hits.mean((1, 4, 5)).transpose(0, 2, 1)
    ci = bounds(hits)
    delta = rate[:, :, :1] - rate[:, :, 1:]
    gain = (delta >= 0.02) & (ci[..., 0] > 0)
    save = (calls[0] * 10 <= calls[4] * 9) & (ci[:, :, 3, 0] > -0.01)
    return {
        "rate": rate,
        "delta": delta,
        "interval": ci,
        "historyBenefit": gain[:, :, :3].all(2),
        "saving": save,
        "unique": gain[:, :, 5:].all(2),
        "fixed": (hits[:, :, 0] & ~hits[:, :, 1]).sum((-1, -2)),
        "broken": (~hits[:, :, 0] & hits[:, :, 1]).sum((-1, -2)),
    }


def report():
    locked = data.read(8664)
    base, private = generate(data.SEED)
    for k, v in base.items():
        np.testing.assert_array_equal(locked[k], v)
    observed, calls = observe(locked["mask"], private)
    decoded = decode(locked, observed)
    policy = data.prior.read(8661)
    pred = np.stack(
        [
            predict(locked, decoded, i, data.prior.read(8659 + i), policy)
            for i in range(2)
        ]
    )
    rule = data.prior.permutation()[locked["prompt"]] % 4
    which = rule // 2
    state = private["status"]
    flag = np.take_along_axis(state, which[..., None], axis=-1)[..., 0]
    target = choose(locked["dates"], np.where(flag == rule % 2, 1, -1))
    # Descriptive diagnostic only: remove language errors by supplying the exact
    # public condition during scoring. It never influences the actual predictions.
    found = np.take_along_axis(decoded, which[None, ..., None], axis=-1)[..., 0]
    return {
        "run": 8665,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8659, 8660, 8661, 8664)],
        "arms": (*ARMS, "matched", "hidden1", "text1"),
        "layout": "Same visible history and outcomes on identical probes. Independent accounts. Supplemental correctFlag is an oracle-language diagnostic, not an estimator.",
    }, {
        "observed": observed,
        "calls": calls,
        "target": target,
        "pred": pred,
        "correctFlag": (found == flag).mean((-2, -1)),
        "errors": ((observed >= 0) & (observed != private["channel"])).sum((-2, -1)),
        **score(pred == target, calls),
    }


if __name__ == "__main__":
    data.io.save(data.file(8665, "score"), *report())
