"""R8893. Check matched blank prompts and incremental serving estimates."""

from math import fsum

import numpy as np
import rtm_repair_memodayblankreport_data as data
import rtm_repair_memodaybulletin_data as prior
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _latency, _percentile

eq = np.testing.assert_array_equal
P = np.arange(64)
OLD_PATHS = [0, 0, 2, 3, 1]


def evidence(obs, order, original):
    if set(obs) != {"questions", "display"}:
        raise ValueError("Blank controls must contain only questions and display order")
    for k in obs:
        eq(obs[k], original[k], err_msg=k)
    _check(obs["display"], (64, 4), "display", codes=2)
    eq(obs["display"].sum(1), 2)
    rng = np.random.default_rng(888701)
    eq(order, np.stack([rng.permutation(6) for _ in range(8)]), err_msg="order")


def decode(raw, display, original):
    """Look up the empty report in the identical branch and text order."""
    scores = raw["scores"]
    _check(scores, (6, 64, 2, 2, 2), "scores")
    eq(scores[0, :, 0], scores[0, :, 1], err_msg="direct repeat")
    _check(original, (64, 8, 2, 4), "original margins")
    blank = np.empty((64, 4, 2, 4))
    for i in P:
        for j, flag in enumerate(display[i]):
            for bit in (0, 1):
                for method, arm in enumerate((0, 1, 2 + bit, 4 + bit)):
                    a, b, c, d = scores[arm, i, flag].ravel().tolist()
                    blank[i, method, bit, j] = (a - b) - (c - d)
    margins = original[:, :4] - blank
    _check(margins, (64, 4, 2, 4), "adjusted margins")
    return {"offset": blank, "margins": margins, "pred": (margins > 0).astype(np.int64)}


def check_work(raw, order):
    eq(raw["order"], order)
    for key in (
        "wallMs",
        "cpuMs",
        "peakExtra",
        "tokens",
        "forwards",
        "cacheBytes",
        "baseBytes",
    ):
        values = raw[key]
        eq(values.shape, (6, 64), err_msg=key)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {key}")
    eq(raw["forwards"][0], 1)
    eq(raw["forwards"][1:], 3)
    eq(raw["cacheBytes"][0], 0)
    if (
        (raw["wallMs"] <= 0).any()
        or (raw["tokens"] <= 0).any()
        or (raw["cacheBytes"][1:] <= 0).any()
    ):
        raise ValueError("Missing blank control work")
    for name in ("tokens", "cacheBytes"):
        eq(raw[name][1:], np.broadcast_to(raw[name][1], (5, 64)), err_msg=name)


def resources(raw, old, choice, selected, target):
    """Charge one selected baseline for the four existing requests per policy."""
    _check(old["timedPred"], (5, 64, 4), "prior decisions", codes=2)
    _check(old["wallMs"], (5, 64, 4), "prior times")
    if (old["wallMs"] <= 0).any():
        raise ValueError("Missing prior response time")
    chosen = np.stack(
        (np.zeros_like(choice), np.ones_like(choice), 2 + choice, 4 + choice)
    )
    wall = raw["wallMs"][chosen, P]
    added = np.array([fsum(row) for row in wall])
    original = np.array([fsum(row.ravel()) for row in old["wallMs"]])
    estimated = original + added[OLD_PATHS]
    old_correct = (old["timedPred"] == target).sum((1, 2))
    new_correct = (selected[1, OLD_PATHS] == target).sum((1, 2))
    counters = raw["mJ"]
    eq(counters.shape, (6, 8, 2))
    if counters.dtype.kind not in "iu":
        raise ValueError("Expected integer energy counters")
    energy = np.full(6, -1.0)
    for arm, samples in enumerate(counters.tolist()):
        if all(0 <= start < end for start, end in samples):
            energy[arm] = sum(end - start for start, end in samples) / 1000
    return {
        "wallMs": added,
        "cpuMs": np.array([fsum(row) for row in raw["cpuMs"][chosen, P]]),
        "tokens": raw["tokens"][chosen, P].sum(1),
        "forwards": raw["forwards"][chosen, P].sum(1),
        "peak": raw["peakExtra"][chosen, P].max(1),
        "cachePeak": raw["cacheBytes"][chosen, P].max(1),
        "basePeak": raw["baseBytes"][chosen, P].max(1),
        "wallQuantile": np.array([_latency(row) for row in wall]),
        "energyJ": energy,
        "timedHits": old_correct,
        "drift": (old["timedPred"] != selected[0, OLD_PATHS]).sum((1, 2)),
        "oldWallMs": original,
        "estimatedWallMs": estimated,
        "oldGoodput": 1000 * old_correct / original,
        "estimatedGoodput": 1000 * new_correct / estimated,
        "faster": new_correct * original > old_correct * estimated,
    }


def _paired(right):
    counts = right.reshape(2, 4, 32, 8).sum(-1)
    fixed, blank = counts
    net = np.vstack([blank[[0, 2]] - fixed[[0, 2]], blank[2] - blank[[0, 1, 3]]])
    draws = np.random.default_rng(888702).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    sample = np.sort(net @ weights.T, axis=1) / 256
    ci = np.asarray([[_percentile(row, q) for q in (0.025, 0.975)] for row in sample])
    return net.sum(1) / 256, ci


def audit(raw, old, choice, baseline, adjusted, truth):
    _check(choice, (64,), "choice", codes=2)
    _check(baseline, (64, 8, 2, 4), "fixed", codes=2)
    _check(adjusted, (64, 4, 2, 4), "blank", codes=2)
    reports, target = truth["truth"], truth["target"]
    eq(target, reports[P, :, truth["source"]])
    both = np.stack((baseline[:, :4], adjusted)).transpose(0, 2, 1, 3, 4)
    selected = np.stack([both[:, :, i, b] for i, b in enumerate(choice)], axis=2)
    right = selected == target
    follows = both == reports.transpose(0, 2, 1)[None, None]
    hits = right.sum((2, 3))
    delta, ci = _paired(right)
    passed = (
        (delta[:2] * 256 >= 8) & (hits[1, [0, 2]] * 100 >= 55 * 256) & (ci[:2, 0] > 0)
    )
    return {
        "hits": hits,
        "fidelity": (selected == reports[P, :, choice]).sum((2, 3)),
        "yes": selected.sum((2, 3)),
        "changed": (both[:, :, :, 0] != both[:, :, :, 1]).sum((2, 3)),
        "joint": follows.all(3).sum((2, 3)),
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": ((delta[2:] * 256 >= 6) & (ci[2:, 0] > 0)).all(),
        **resources(raw, old, choice, selected, target),
    }


def report():
    obs, extras, lock, score = map(data.read, (8887, 8888, 8891, 8892))
    original, choices, baseline = map(prior.read, (8873, 8874, 8877))
    evidence(obs, extras["order"], original)
    truth = prior.labels()
    rows = []
    for i in range(2):
        raw = data.read(8889 + i)
        check_work(raw, extras["order"])
        decoded = decode(raw, obs["display"], baseline["margins"][i])
        for key, value in decoded.items():
            eq(lock[key][i], value, strict=True, err_msg=key)
        rows.append(
            audit(
                raw,
                prior.read(8875 + i),
                choices["choice"],
                baseline["pred"][i],
                decoded["pred"],
                truth,
            )
        )
    verified = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    for key, expected in verified.items():
        eq(score[key].shape, expected.shape, err_msg=key)
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], expected, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(score[key], expected, err_msg=key)
    return {
        "run": 8893,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (*range(8873, 8878), *range(8887, 8893))],
        "layout": "Replay display-specific blank offsets, selected branch work, prior dispatch costs and estimated correct responses per second.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: verified[k] for k in ("passed", "unique", "faster")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8893, "verify"), *report())
