"""R8883. Independent least squares, historical trust and transfer replay."""

from math import fsum, sqrt

import numpy as np
import rtm_repair_memodaybulletin_data as bulletin
import rtm_repair_memodaynotice_data as notice
import rtm_repair_memodayridgegate_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal
P = np.arange(64)


def compare(archive, derived):
    for key, value in derived.items():
        eq(archive[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                archive[key], value, rtol=1e-10, atol=1e-10, err_msg=key
            )
        else:
            eq(archive[key], value, err_msg=key)


def groups(obs):
    """Probes override prior disagreement and version flags in the grouping."""
    _check(obs["changed"], (64,), "changed", codes=2)
    _check(obs["calls"], (64,), "calls", codes=2)
    history = obs["histories"]
    _check(history, (64, 2, 3), "histories", codes=8)
    matches = history[..., :2] == history[..., 2:]
    eq(matches.sum(2), 1)
    agree = (matches[:, 0] & matches[:, 1]).any(1)
    stable = agree & (obs["changed"] == 0)
    return np.where(obs["calls"], 0, 1 + stable.astype(np.int64))


def trust(obs, choice, source):
    _check(choice, (64,), "choice", codes=2)
    _check(source, (64,), "source", codes=2)
    g = groups(obs)
    count = np.bincount(g, minlength=3)
    hits = np.bincount(g[choice == source], minlength=3)
    return {"count": count, "hits": hits, "weight": (hits + 1) / (count + 2)}


def panel(raw, method):
    """Keep policy, instruction and request axes until the instruction swap."""
    if method == 0:
        values = raw["directScores"]
    elif method == 1:
        values = np.repeat(raw["scores"][:, :1], 2, axis=1)
    else:
        start = 1 if method == 2 else 3
        values = raw["scores"][:, start : start + 2]
    _check(values, (64, 2, 4, 2, 2), "logits")
    return values.astype(np.float64).reshape(64, 2, 4, 4)


def _ridge(x, y):
    """Use a least squares system with separate penalty rows for each parameter."""
    penalty = sqrt(0.1 * len(x)) * np.eye(x.shape[1])
    a = np.vstack((x, penalty))
    b = np.concatenate((y, np.zeros(x.shape[1])))
    return np.linalg.lstsq(a, b, rcond=None)[0]


def fit(raw, reports):
    _check(reports, (64, 4, 2), "reports", codes=2)
    eq(reports.sum(1), 2)
    out = {
        k: np.empty((2, 4, d))
        for k, d in (("mean", 4), ("scale", 4), ("one", 4), ("dual", 8))
    }
    for k in range(4):
        features = panel(raw, k)
        for lang in (0, 1):
            rows = features[lang::2].reshape(-1, 4)
            y = (2.0 * reports[lang::2].transpose(0, 2, 1) - 1).ravel()
            for j, column in enumerate(rows.T):
                mean = fsum(column) / len(column)
                std = sqrt(fsum((v - mean) ** 2 for v in column) / len(column))
                out["mean"][lang, k, j] = mean
                out["scale"][lang, k, j] = std or 1.0
            norm = (rows - out["mean"][lang, k]) / out["scale"][lang, k]
            opposite = norm.reshape(-1, 2, 4, 4)[:, ::-1].reshape(-1, 4)
            out["one"][lang, k] = _ridge(norm, y)
            out["dual"][lang, k] = _ridge(np.column_stack((norm, opposite)), y)
    return out


def infer(raw, head, choice, w):
    """Evaluate the source and its alternative with the same dual readout."""
    values = np.empty((64, 4, 4, 4))
    for k in range(4):
        features = panel(raw, k)
        for i, b in enumerate(choice):
            lang = i % 2
            x = (features[i] - head["mean"][lang, k]) / head["scale"][lang, k]
            chosen, other = x[b], x[1 - b]
            dual = head["dual"][lang, k]
            a = np.column_stack((chosen, other)) @ dual
            c = np.column_stack((other, chosen)) @ dual
            values[i, 0, k] = chosen @ head["one"][lang, k]
            values[i, 1, k] = a
            values[i, 2, k] = a * w[i] + c * (1 - w[i])
            values[i, 3, k] = (a + c) * 0.5
    return values


def calibration(group, w, correct):
    n = np.bincount(group, minlength=3)
    right = np.bincount(group[correct], minlength=3)
    rate = np.full(3, -1.0)
    mean = np.full(3, -1.0)
    brier = np.full((3, 3), -1.0)
    losses = (
        np.column_stack((w, np.ones(64), np.full(64, 0.5))) - correct[:, None]
    ) ** 2
    for g in range(3):
        if n[g]:
            mask = group == g
            rate[g] = right[g] / n[g]
            mean[g] = fsum(w[mask]) / n[g]
            brier[g] = losses[mask].mean(0)
    return {
        "groupN": n,
        "correctSources": right,
        "sourceRate": rate,
        "meanWeight": mean,
        "brier": losses.mean(0),
        "brierByGroup": brier,
    }


def _paired(correct, fixed):
    single, trust = correct[0, 2], correct[2, 2]
    comparisons = [
        (single, fixed[2]),
        (trust, correct[1, 2]),
        (trust, correct[3, 2]),
        *((correct[v, 2], correct[v, k]) for v in (0, 2) for k in (0, 1, 3)),
    ]
    gains = np.stack(
        [(a.astype(np.int64) - b).reshape(32, 8).sum(1) for a, b in comparisons]
    )
    ids = np.random.default_rng(888001).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(row, minlength=32) for row in ids])
    rates = np.sort(gains @ counts.T, axis=1) / 256
    intervals = [[_percentile(row, q) for q in (0.025, 0.975)] for row in rates]
    return gains.sum(1) / 256, np.array(intervals)


def outcomes(pred, baseline, choice, group, truth):
    _check(pred, (64, 4, 4, 4), "pred", codes=2)
    _check(baseline, (64, 8, 2, 4), "fixed", codes=2)
    reports = truth["truth"]
    _check(reports, (64, 4, 2), "truth", codes=2)
    _check(truth["source"], (64,), "source", codes=2)
    eq(np.sort(reports @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    eq(truth["target"], reports[P, :, truth["source"]])
    response = pred.transpose(1, 2, 0, 3)
    right = response == truth["target"]
    follows = response == reports[P, :, choice]
    same = reports[..., 0] == reports[..., 1]
    eq(same.sum(1), 2)
    fixed = baseline[P, :4, choice].transpose(1, 0, 2) == truth["target"]
    hits = right.sum((2, 3))
    delta, ci = _paired(right, fixed)
    passed = hits[0, 2] * 100 >= 55 * 256 and delta[0] * 256 >= 8 and ci[0, 0] > 0
    trust_pass = (delta[1:3] * 256 >= 4).all() and (ci[1:3, 0] > 0).all()
    unique = ((delta[3:] * 256 >= 6) & (ci[3:, 0] > 0)).reshape(2, 3).all(1)
    return {
        "hits": hits,
        "fixedHits": fixed.sum((1, 2)),
        "fidelity": follows.sum((2, 3)),
        "yes": response.sum((2, 3)),
        "byAgreement": np.stack(
            [right[:, :, mask].sum(-1) for mask in (same, ~same)], -1
        ),
        "byLanguage": right.reshape(4, 4, 32, 2, 4).sum((2, 4)),
        "byGroup": np.stack(
            [right[:, :, group == g].sum((2, 3)) for g in range(3)], -1
        ),
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "trustPass": trust_pass,
        "unique": unique,
    }


def report():
    past = notice.labels()
    estimated = trust(notice.read(8853), notice.read(8854)["choice"], past["source"])
    heads = [fit(notice.read(8855 + i), past["truth"]) for i in range(2)]
    estimated.update({k: np.stack([h[k] for h in heads]) for k in heads[0]})
    compare(data.read(8880), estimated)

    choice = bulletin.read(8874)["choice"]
    _check(choice, (64,), "choice", codes=2)
    group = groups(bulletin.read(8873))
    w = estimated["weight"][group]
    lock = data.read(8881)
    values = np.stack(
        [infer(bulletin.read(8875 + i), heads[i], choice, w) for i in range(2)]
    )
    _check(lock["values"], (2, 64, 4, 4, 4), "values")
    compare(
        lock,
        {
            "group": group,
            "w": w,
            "values": values,
            "pred": (lock["values"] > 0).astype(np.int64),
        },
    )

    truth = bulletin.labels()
    baseline = bulletin.read(8877)["pred"]
    checks = calibration(group, w, choice == truth["source"])
    rows = [
        outcomes(lock["pred"][i], baseline[i], choice, group, truth) for i in range(2)
    ]
    checks.update({k: np.stack([row[k] for row in rows]) for k in rows[0]})
    compare(data.read(8882), checks)
    return {
        "run": 8883,
        "registration": data.REG,
        "sources": [
            data.PINS[n]
            for n in (*range(8853, 8857), *range(8873, 8878), 8880, 8881, 8882)
        ],
        "layout": "Augmented least squares check with training-only group weights. Strict zero decisions on verified archived values.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "signDrift": ((values > 0) != lock["pred"]).sum((1, 2, 3, 4)),
        **{k: checks[k] for k in ("passed", "trustPass", "unique")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8883, "verify"), *report())
