"""R9177. Reconstruct the four demand policies and audit their paired costs."""

import numpy as np
import rtm_repair_memodaydemandcost_measure as d
from rtm_repair_memodaydemand_trace import _values
from rtm_repair_memodaywal_audit import _tables

eq = np.testing.assert_array_equal


def _validate(raw):
    paths = (64, 4, 64, 4)
    for key, shape in (
        ("order", (64, 32)),
        ("weight", (64, 32)),
        ("change", (64, 4, 64, 32)),
        ("choice", (64, 256, 4)),
        ("storage", (64, 4)),
        ("build", (64, 4)),
        ("sequence", paths),
        ("wall", paths),
        ("cpu", paths),
        ("counts", paths),
        ("sites", (*paths, 9)),
        ("bits", (*paths, 9)),
        ("decision", (*paths, 32)),
    ):
        kinds = "biu" if key in ("decision", "change") else "iu"
        if raw[key].shape != shape or raw[key].dtype.kind not in kinds:
            raise ValueError(f"Invalid {key} array")
    for clock in ("build", "wall", "cpu"):
        if np.any(raw[clock] <= 0):
            raise ValueError(f"Nonpositive {clock} duration")
    # Three prefix waves, four bytes per packed map, one extra byte
    # for the optional rank when a ninth observation is possible.
    prefix = 3 + 8 * 3 + 64 * 2
    storage = prefix + 256 * np.array([4, 9, 9, 9])
    eq(raw["storage"], np.broadcast_to(storage, (64, 4)))
    sequence = raw["sequence"].reshape(64, 4, 16, 4, 4)
    rng = np.random.default_rng(917504)
    orders = np.stack([rng.permutation(4) for _ in range(64 * 4 * 16)])
    index = (np.arange(4)[None, :] - np.arange(4)[:, None]) % 4
    eq(sequence, orders[:, index].reshape(sequence.shape))


def _world(i):
    """Derive the actual maps from the seed, without running the WAL service."""
    seed = 9175000 + i
    rng = np.random.default_rng(seed)
    pos = rng.permutation(32)
    rng.permutation(np.arange(1, 32))  # Historical cut order
    rng.integers(2, size=(31, 1))  # Historical orientations
    # Start from the endpoint farthest from physical site zero.
    order = np.argsort(pos if pos[0] >= 16 else -pos)
    levels = np.arange(1, 33)[:, None]
    line = pos >= levels
    single = line.copy()
    single[np.arange(32), rng.integers(32, size=32)] ^= True
    shuffled = rng.permutation(32) >= levels
    double = line.copy()
    pair = np.random.default_rng([seed, 2])
    for row in double:
        row[pair.choice(32, 2, replace=False)] ^= True
    cases = np.stack((line, single, shuffled, double))
    demand = np.ones(32, np.int64)
    demand[np.random.default_rng([917503, i]).permutation(32)[:4]] = 9
    return order, np.concatenate((cases, ~cases), axis=1), demand


def _choices(gain, posterior, seen, weight):
    risk = np.minimum(posterior, 1 - posterior)
    weighted = np.round(gain @ (weight / 2), 12)
    local = np.round(risk * weight / 2, 12)
    weighted[seen] = -np.inf
    local[seen] = -np.inf
    best = weighted.argmax(axis=1)
    optional = np.where(weighted.max(axis=1) > 0.5, best, -1)
    return np.column_stack((np.full(256, -1), best, local.argmax(axis=1), optional))


def _traces(raw, table, plan, values):
    # R9165 independently checks all gains and both posteriors of every
    # possible ninth probe. R9127 computes the prefix tree in low-bit order.
    seen = _values(table, plan, values)
    ranks = _tables()[0][0]
    bits = table["bits"]
    eq(bits @ (1 << np.arange(7, -1, -1)), np.arange(256))
    eq(ranks[bits @ (1 << np.arange(8))], table["ranks"])
    for i in range(64):
        order, change, weight = _world(i)
        eq(raw["order"][i], order)
        eq(raw["change"][i], change)
        eq(raw["weight"][i], weight)
        choices = _choices(values["gain"], table["posterior"], seen, weight[order])
        eq(raw["choice"][i], choices)
        # Replay each wave using only the previously revealed bits.
        word = np.zeros((4, 64), dtype=np.int64)
        for start, end in ((0, 3), (3, 6), (6, 8)):
            sites = order[ranks[word, start:end]]
            reply = np.take_along_axis(change, sites, axis=-1)
            word += reply @ (1 << np.arange(start, end))
        key = np.packbits((word[..., None] >> np.arange(8)) & 1, axis=-1)[..., 0]
        initial = order[ranks[word]]
        replies = np.take_along_axis(change, initial, axis=-1)
        eq(replies, bits[key])
        for arm in range(4):
            rank = choices[key, arm]
            active = rank >= 0
            site = np.full_like(rank, -1)
            site[active] = order[rank[active]]
            answer = np.full_like(rank, -1)
            answer[active] = change[(*np.nonzero(active), site[active])]
            if np.any(initial == site[..., None]):
                raise ValueError("Ninth probe repeated a site")
            idx = (i, slice(None), slice(None), arm)
            eq(raw["counts"][idx], 8 + active)
            for name, first, last in (
                ("sites", initial, site),
                ("bits", replies, answer),
            ):
                eq(raw[name][idx][..., :8], first)
                eq(raw[name][idx][..., 8], last)
            p = table["posterior"][key].copy()
            p[active] = plan["after"][key[active], rank[active], answer[active]]
            eq(raw["decision"][idx][..., order], np.round(p, 12) > 0.5)


def _actions(raw, ref, labels):
    signs = ref["direction"][0]
    pred = ref["pred"][0, [0, 4]]
    eq(signs[0], -signs[1])
    if (
        signs.shape != (2, 64)
        or labels.shape != (64, 4)
        or pred.shape != (2, 2, 64, 4)
        or not np.isin(signs, (-1, 1)).all()
        or not np.isin(labels, (0, 1)).all()
        or not np.isin(pred, (0, 1)).all()
    ):
        raise ValueError("Invalid tenant signs, labels or responses")
    demand = raw["weight"].astype(np.int64)
    real = raw["change"][..., None, :]
    chosen = raw["decision"]
    counts = np.zeros((64, 4, 4, 2), dtype=np.int64)
    for truth, inferred in np.ndindex(2, 2):
        target = ((signs[..., None] > 0) == labels) ^ bool(truth)
        response = pred[:, ::-1] if inferred else pred
        correct = (response == target).reshape(2, 2, 32, 8).sum(axis=(1, 3))
        maps = ((real == truth) & (chosen == inferred)).sum(axis=2)
        counts += (maps * demand[:, None, None]) @ correct.T
    return counts / (64 * 2)


def _percentile(ordered, q):
    lo, remainder = divmod((len(ordered) - 1) * q, 40)
    return ordered[lo] + (ordered[lo + 1] - ordered[lo]) * (remainder / 40)


def _summary(raw, hits):
    weight = raw["weight"].astype(np.int64)
    miss = raw["decision"] != raw["change"][..., None, :]
    errors = (miss * weight[:, None, None, None]).sum(axis=-1) / 2
    probes = raw["counts"].astype(np.int64)
    cost = errors + (probes - 8) / 2
    timers = np.stack([raw["wall"], raw["cpu"]], axis=-1)
    summaries = {}
    for name, span in (("primary", slice(3)), ("twoExceptions", slice(3, 4))):
        means = [x[:, span].mean((0, 1, 2)) for x in (probes - 5, probes, errors, cost)]
        summaries[name] = np.column_stack(
            (*means, hits[:, span].mean((0, 1)), timers[:, span].mean((0, 1, 2)) / 1000)
        )
    ordered = np.sort(timers[:, :3].reshape(-1, 4, 2), axis=0)
    summaries["p50"] = _percentile(ordered, 20) / 1000
    summaries["p95"] = _percentile(ordered, 38) / 1000
    totals = np.concatenate(((probes - 5)[..., None], timers), axis=-1)
    return summaries, cost[:, :3].mean((1, 2)), totals[:, :3].sum((1, 2))


def _contrasts(cost, totals):
    diff = cost[..., :2] - cost[..., 3, None]
    saving = 1 - totals[..., 3, :] / totals[..., 1, :]
    return np.concatenate((diff, saving), axis=-1)


def check(raw, ref, labels, s):
    _validate(raw)
    _traces(raw, d.ninth.table.read(9128), d.ninth.read(9134), d.demand.read(9162))
    expected, cost, totals = _summary(raw, _actions(raw, ref, labels))
    point = _contrasts(cost.mean(0), totals.sum(0))
    draws = np.random.default_rng(917605).integers(64, size=(4096, 64))
    weights = np.stack([np.bincount(row, minlength=64) for row in draws])
    sampled = (weights @ totals.reshape(64, 12)).reshape(-1, 4, 3)
    ordered = np.sort(_contrasts(weights @ cost / 64, sampled), axis=0)
    ci = np.column_stack([_percentile(ordered, q) for q in (1, 39)])
    expected.update(point=point, ci=ci)
    for key, value in expected.items():
        if s[key].shape != value.shape or s[key].dtype.kind != "f":
            raise ValueError(f"Invalid {key} table")
        np.testing.assert_allclose(
            s[key], value, atol=1e-10, rtol=1e-12, equal_nan=False, err_msg=key
        )
    p95, primary = expected["p95"], expected["primary"]
    passed = (
        np.all(point >= 0.05)
        and np.all(ci[[0, 1, 3, 4], 0] > 0)
        and p95[3, 0] <= 1.05 * p95[1, 0]
        and np.all(primary[1, 4:6] - primary[3, 4:6] <= 1)
    )
    if s["passed"].shape != () or s["passed"].dtype.kind != "b":
        raise ValueError("Expected one boolean decision")
    eq(s["passed"], passed)
    return {"reproduced": np.asarray(True), "passed": np.asarray(passed)}


def report():
    return {
        "run": 9177,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9128, 9134, 9155, 9159, 9162, 9175, 9176)],
        "layout": "Reconstructed maps, demand, all rank choices, observation traces, decisions, signed branch responses, timing summaries and paired intervals.",
    }, check(d.read(9175), d.source.read(9159), d.source.labels(), d.read(9176))


if __name__ == "__main__":
    d.io.save(d.file(9177, "verify"), *report())
