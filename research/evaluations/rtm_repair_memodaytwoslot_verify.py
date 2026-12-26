"""R8910. Rebuild paired task layouts, cache evidence and address controls."""

from itertools import permutations
from string import ascii_uppercase

import numpy as np
import rtm_repair_memodaytwoslot_data as data
import rtm_repair_memodayvalve_data as valve
from rtm_repair_memodaynotice_verify import _margin
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal
P = np.arange(64)
PAIR = np.arange(32)
TASK = P // 32
BITS = np.array([divmod(i, 2) for i in range(4)])


def evidence(obs, ep, truth):
    original = valve.read(8894)
    for key in ("questions", "reports", "display"):
        eq(obs[key], original[key], err_msg=key)
    prior = valve.read(8895)
    for key in ("choice", "median"):
        eq(ep[key], prior[key], strict=True, err_msg=key)
    _check(ep["choice"], (64,), "choice", codes=2)
    _check(ep["median"], (2, 2, 2, 8), "median")
    rng = np.random.default_rng(890401)
    pairs = np.asarray(list(permutations(ascii_uppercase[2:], 2)))
    eq(obs["symbols"], pairs[rng.permutation(552)[:32]], err_msg="symbols")
    for key in ("donorOrder", "taskOrder"):
        eq(obs[key], rng.permutation([0, 1] * 16), err_msg=key)
    _check(truth["truth"], (64, 4, 2), "reports", codes=2)
    _check(truth["source"], (64,), "source", codes=2)
    eq(np.sort(truth["truth"] @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    eq(truth["target"], truth["truth"][P, :, truth["source"]])


def routes(raw, code):
    layer = raw["layer"]
    eq(layer.shape, (32,))
    if layer.dtype.kind not in "iu" or layer.min() < 1 or np.unique(layer).size != 1:
        raise ValueError("Inconsistent attention layer")
    slots, cosine = raw["slots"], raw["cosine"]
    if slots.ndim != 4 or slots.shape[3] == 0:
        raise ValueError("Expected a vector per donor and task")
    _check(slots, (32, 20, 4, slots.shape[-1]), "slots")
    _check(cosine, (32, 20, 2, 2), "cosine")
    eq(slots[:, :4], slots[:, 12:16], err_msg="swapped address")
    for k in range(8, 12):
        eq(slots[:, k], slots[:, 16], err_msg="external neutral")
    for k, c in enumerate((code, code ^ 2, code), start=17):
        eq(slots[:, k], slots[PAIR, c], err_msg="repeated internal")

    v = slots.astype(np.float64)
    norm = np.maximum(np.linalg.norm(v, axis=-1), 1e-12)
    dot = np.einsum("...ik,...jk->...ij", v[:, :, 2:], v[:, :, :2])
    rebuilt = dot / (norm[:, :, 2:, None] * norm[:, :, None, :2])
    np.testing.assert_allclose(cosine, rebuilt, rtol=0, atol=2e-5, err_msg="cosine")
    route = (cosine[..., 1] > cosine[..., 0]).astype(np.int64)
    expected = route.copy()
    expected[:, 8:12] = BITS
    expected[:, 12:16] = route[:, 12:16, ::-1]
    eq(raw["actualRoute"], expected, err_msg="actualRoute")
    return route, np.max(np.abs(cosine - rebuilt))


def decode(raw, median, code):
    _check(raw["scores"], (64, 20, 4, 2, 2), "scores")
    _check(raw["mathScores"], (64, 20, 8), "mathScores")
    eq(raw["arithmetic"], (5 * ((P // 2) % 8) + 2 * (P // 16) + P % 2) % 8)
    route, error = routes(raw, code)
    m = _margin(raw["scores"])
    _check(m, (64, 20, 4), "margins")
    cuts = median[TASK, P % 2]
    margins = np.empty((64, 5, 4, 4))
    pred = np.empty_like(margins, dtype=np.int64)
    for method, cutoff in enumerate((2, 3, 1, 2, 1)):
        for state in range(4):
            arm = 4 * method + state if method < 4 else 16
            margins[:, method, state] = m[:, arm]
            pred[:, method, state] = m[:, arm] > cuts[:, cutoff, None]
    return {
        "pred": pred,
        "margins": margins,
        "common": (margins > cuts[:, 2, None, None, None]).astype(np.int64),
        "rebuild": (m[:, 17:] > cuts[:, 2, None, None]).astype(np.int64),
        "arithmetic": raw["mathScores"].argmax(-1),
        "route": route,
    }, error


def _paired(opposite, right):
    gains = np.column_stack(
        (
            opposite[:, 0] - opposite[:, 3],
            right[:, 0, None] - right[:, [5, 2, 1, 4]],
        )
    )
    # Each family includes a product and sport in both languages.
    unit = gains.reshape(2, 16, 2, 5).sum((0, 2))
    denominator = np.array([512, 256, 256, 256, 256])
    draws = np.random.default_rng(890405).integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(row, minlength=16) for row in draws])
    boot = np.sort((weights @ unit) / denominator, axis=0)
    intervals = [[_percentile(row, q) for q in (0.025, 0.975)] for row in boot.T]
    return unit.sum(0) / denominator, np.asarray(intervals)


def intervention_counts(pred, reports):
    """Measure task swaps separately from changes to the task being read."""
    opposite = np.zeros((64, 5), dtype=np.int64)
    joint = np.zeros(5, dtype=np.int64)
    conflict = np.zeros(5, dtype=np.int64)
    drift = np.zeros(5, dtype=np.int64)
    for i, task in enumerate(TASK):
        truth = reports[i].T
        agree = truth[0] == truth[1]
        for c in (1, 2):
            opposite[i] += (pred[i, :, c] == truth[BITS[c, task]]).sum(-1)
        own, other = (2, 1) if task == 0 else (1, 2)
        for bit in (0, 1):
            low, high = other * bit, other * bit + own
            correct = (pred[i, :, low] == truth[0]) & (pred[i, :, high] == truth[1])
            joint += correct.sum(1)
            conflict += correct[:, ~agree].sum(1)
            base = own * bit
            drift += (pred[i, :, base] != pred[i, :, base + other]).sum(1)
    return opposite, joint, conflict, drift


def audit(raw, ep, lock, direct, truth, model):
    choice = ep["choice"]
    paired = choice.reshape(2, 32)
    code = 2 * paired[0] + paired[1]
    decoded, error = decode(raw, ep["median"][model], code)
    for key, value in decoded.items():
        eq(lock[key], value, strict=True, err_msg=key)
    pred, route = decoded["pred"], decoded["route"]
    c = np.tile(code, 2)
    selected = pred[P, :, c]
    chosen = np.concatenate((selected, direct[P, choice, None, :]), axis=1)
    common = decoded["common"][P, :, c]
    target = truth["target"][:, None]
    reports = truth["truth"]
    instruction = reports[P, :, choice][:, None]
    right = (chosen == target).sum(2)
    opposite, joint, conflict, drift = intervention_counts(pred, reports)
    delta, ci = _paired(opposite, right)

    rebuilt = decoded["rebuild"]
    restored = (rebuilt[:, 0] == rebuilt[:, 2]).sum()
    math = np.asarray(
        [
            (decoded["arithmetic"][P, k] == raw["arithmetic"]).sum()
            for k in (16, c, 4 + c)
        ]
    )
    route_hits = np.array(
        [(route[:, start : start + 4] == BITS).sum() for start in (0, 4)]
    )
    advantage = opposite.sum(0)
    passed = (
        route_hits[0] >= 248
        and drift[0] <= 5
        and advantage[0] >= advantage[3] + 24
        and ci[0, 0] > 0
        and restored == 256
        and math[1] + 1 >= math[0]
    )
    return {
        "hits": right.sum(0),
        "fidelity": (chosen == instruction).sum((0, 2)),
        "commonHits": (common == target).sum((0, 2)),
        "commonFidelity": (common == instruction).sum((0, 2)),
        "opposite": advantage,
        "joint": joint,
        "conflictJoint": conflict,
        "otherChanged": drift,
        "routeHits": route_hits,
        "observedMatch": (rebuilt[:, 0] == selected[:, 0]).sum(),
        "flipMatch": (rebuilt[:, 1] == pred[P, 0, c ^ 2]).sum(),
        "restoredMatch": restored,
        "sportsChanged": (rebuilt[32:, 0] != rebuilt[32:, 1]).sum(),
        "arithmeticHits": math,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": ((delta[1:] * 256 >= 6) & (ci[1:, 0] > 0)).all(),
    }, error


def report():
    obs, ep, lock, score = map(data.read, (8904, 8905, 8908, 8909))
    truth = data.labels()
    evidence(obs, ep, truth)
    direct = valve.read(8898)["pred"][:, :, 0]
    _check(direct, (2, 64, 2, 4), "direct", codes=2)
    rows, errors = [], []
    for model in range(2):
        frozen = {
            k: lock[k][model]
            for k in ("pred", "margins", "common", "route", "arithmetic", "rebuild")
        }
        row, error = audit(
            data.read(8906 + model), ep, frozen, direct[model], truth, model
        )
        rows.append(row)
        errors.append(error)
    checks = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    for key, value in checks.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "run": 8910,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8894, 8895, 8898, *range(8904, 8910))],
        "layout": "Independently verified paired-source slots and cosine routes, forced and swapped controls, correction and family-level effects.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "maxCosError": np.array(errors),
        **{k: checks[k] for k in ("passed", "unique")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8910, "verify"), *report())
