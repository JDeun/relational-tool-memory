"""R9191. Replay all five routes and audit six-bit bundling and cost gates."""

import numpy as np
import rtm_repair_memodaybundle_data as d
from rtm_repair_memodaydemand_trace import _values
from rtm_repair_memodaydemandcost_verify import _percentile
from rtm_repair_memodaylosscap_verify import _choices as capped
from rtm_repair_memodaywal_audit import _tables

eq = np.testing.assert_array_equal


def _validate(data, raw):
    for key in ("order", "weight"):
        eq(raw[key], data[key])
    for key in ("skip", "bound"):
        a = raw[key]
        if a.shape != (64, 2) or a.dtype.kind != "f" or not np.all((0 <= a) & (a <= 1)):
            raise ValueError(f"Invalid {key} table")
    paths = (64, 4, 64, 5)
    for key, shape in (
        ("order", (64, 32)),
        ("weight", (64, 32)),
        ("change", (64, 4, 64, 32)),
        ("choice", (64, 256, 5)),
        ("bundle", (64, 64, 5)),
        ("storage", (64, 5)),
        ("build", (64, 5)),
        ("sequence", paths),
        ("wall", paths),
        ("cpu", paths),
        ("counts", paths),
        ("calls", paths),
        ("sites", (*paths, 9)),
        ("bits", (*paths, 9)),
        ("decision", (*paths, 32)),
    ):
        kinds = "biu" if key in ("decision", "change") else "iu"
        if raw[key].shape != shape or raw[key].dtype.kind not in kinds:
            raise ValueError(f"Invalid {key} array")
    if any(np.any(raw[k] <= 0) for k in ("wall", "cpu", "build")):
        raise ValueError("Expected positive nanosecond durations")
    # Three waves plus one byte per six-reply prefix. Pack the final 32 bits
    # once at stop, or twice with a candidate rank for an optional ninth site.
    storage = 3 + 8 * 3 + 64 * 2 + 64 + 256 * np.array([4, 9, 9, 9, 9])
    eq(raw["storage"], np.broadcast_to(storage, (64, 5)))
    rng = np.random.default_rng(918904)
    base = np.stack([rng.permutation(5) for _ in range(64 * 52)]).reshape(64, 52, 5)
    row = np.arange(256)[:, None]
    rotations = base[:, row // 5, (np.arange(5) - row) % 5]
    eq(raw["sequence"].reshape(64, 256, 5), rotations)


def _world(i, history):
    """Derive the actual maps from the seed, without running the WAL service."""
    seed = 9189000 + i
    rng = np.random.default_rng(seed)
    pos = rng.permutation(32)
    cuts = rng.permutation(np.arange(1, 32))
    orientation = rng.integers(2, size=(31, 1))
    eq(history, (pos >= cuts[:, None]) ^ orientation)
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
    demand[np.random.default_rng([918903, i]).permutation(32)[:4]] = 9
    return order, np.concatenate((cases, ~cases), axis=1), demand


def _common(choices):
    """A third wave cannot depend on the last two replies."""
    four = choices.reshape(64, 4)
    first = four[:, 0]
    eligible = (first >= 0) & (four == first[:, None]).all(axis=1)
    return np.where(eligible, first, -1)


def _policies(gain, probability, seen, weight):
    old, bound, skip = capped(gain, probability, seen, weight)
    best = old[:, 1]
    shared = _common(best)
    can_skip = np.repeat(shared < 0, 4)
    # Remove already bundled rows before grouping. A tie among the remaining
    # transcripts must be charged in full or the entire group must be kept.
    value = (gain @ (weight / 2))[np.arange(256), best]
    rounded = np.round(value, 12)
    loss = 16 * probability * np.maximum(value, 0)
    drop = np.zeros(256, bool)
    for level in np.unique(rounded[can_skip]):
        proposal = can_skip & (rounded <= level)
        if level > 0.5 or loss[proposal].sum() > 1:
            break
        drop = proposal
    target = np.where(drop, -1, best)
    choices = np.column_stack((old[:, 0], best, best, old[:, 3], target))
    bundle = np.full((64, 5), -1)
    for arm in (2, 3, 4):
        bundle[:, arm] = _common(choices[:, arm])
    eq(bundle[:, 4], shared)
    return choices, bundle, [bound, loss[drop].sum()], [skip, probability[drop].sum()]


def _traces(raw, table, plan, values, history):
    seen = _values(table, plan, values)
    probability = table["likelihood"].mean(axis=1)
    ranks = _tables()[0][0]
    bits = table["bits"]
    eq(bits @ (1 << np.arange(7, -1, -1)), np.arange(256))
    eq(ranks[bits @ (1 << np.arange(8))], table["ranks"])
    for i in range(64):
        order, change, weight = _world(i, history[i])
        eq(raw["order"][i], order)
        eq(raw["change"][i], change)
        eq(raw["weight"][i], weight)
        choices, bundles, bound, skip = _policies(
            values["gain"], probability, seen, weight[order]
        )
        eq(raw["choice"][i], choices)
        eq(raw["bundle"][i], bundles)
        np.testing.assert_allclose(
            [raw["bound"][i], raw["skip"][i]], [bound, skip], atol=1e-12, rtol=0
        )
        # Each prefix selects its next batch before reading that batch's bits.
        word = np.zeros((4, 64), dtype=np.int64)
        for start, end in ((0, 3), (3, 6), (6, 8)):
            if start == 6:
                prefix = (
                    np.packbits((word[..., None] >> np.arange(6)) & 1, axis=-1)[..., 0]
                    >> 2
                )
                extra = bundles[prefix]
            initial = order[ranks[word, start:end]]
            reply = np.take_along_axis(change, initial, axis=-1)
            word += reply @ (1 << np.arange(start, end))
        key = np.packbits((word[..., None] >> np.arange(8)) & 1, axis=-1)[..., 0]
        eq(key // 4, prefix)
        initial = order[ranks[word]]
        replies = np.take_along_axis(change, initial, axis=-1)
        eq(replies, bits[key])
        for arm in range(5):
            rank = choices[key, arm]
            bundled = extra[..., arm] >= 0
            eq(rank[bundled], extra[..., arm][bundled])
            idx = (i, slice(None), slice(None), arm)
            eq(raw["calls"][idx], 3 + ((rank >= 0) & ~bundled))
            active = rank >= 0
            site = np.full_like(rank, -1)
            site[active] = order[rank[active]]
            answer = np.full_like(rank, -1)
            answer[active] = change[(*np.nonzero(active), site[active])]
            if np.any(initial == site[..., None]):
                raise ValueError("Ninth probe repeated a site")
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


def _actions(raw, ref, labels, direct):
    signs = ref["direction"][0]
    pred = ref["pred"][0, [0, direct]]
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
    counts = np.zeros((64, 4, 5, 2), dtype=np.int64)
    for truth, inferred in np.ndindex(2, 2):
        target = ((signs[..., None] > 0) == labels) ^ bool(truth)
        response = pred[:, ::-1] if inferred else pred
        correct = (response == target).reshape(2, 2, 32, 8).sum(axis=(1, 3))
        maps = ((real == truth) & (chosen == inferred)).sum(axis=2)
        counts += (maps * demand[:, None, None]) @ correct.T
    return counts / (64 * 2)


def _summary(raw, hits):
    weight = raw["weight"].astype(np.int64)
    miss = raw["decision"] != raw["change"][..., None, :]
    errors = (miss * weight[:, None, None, None]).sum(axis=-1) / 2
    probes = raw["counts"].astype(np.int64)
    cost = errors + (probes - 8) / 2
    timers = np.stack([raw["wall"], raw["cpu"]], axis=-1)
    summaries = {}
    for name, span in (("primary", slice(3)), ("twoExceptions", slice(3, 4))):
        means = [
            x[:, span].mean((0, 1, 2)) for x in (raw["calls"], probes, errors, cost)
        ]
        summaries[name] = np.column_stack(
            (*means, hits[:, span].mean((0, 1)), timers[:, span].mean((0, 1, 2)) / 1000)
        )
    ordered = np.sort(timers[:, :3].reshape(-1, 5, 2), axis=0)
    summaries["p50"] = _percentile(ordered, 20) / 1000
    summaries["p95"] = _percentile(ordered, 38) / 1000
    totals = np.concatenate((raw["calls"][..., None], timers), axis=-1)
    return summaries, cost[:, :3].mean((1, 2)), totals[:, :3].sum((1, 2))


def _contrasts(cost, totals):
    bundle = 1 - totals[..., 2, :] / totals[..., 1, :]
    target = 1 - totals[..., 4, :] / totals[..., 2, :]
    delta = cost[..., [0, 2]] - cost[..., 4, None]
    return np.concatenate((bundle, target, delta), axis=-1)


def check(data, raw, ref, labels, fresh, fresh_labels, s):
    _validate(data, raw)
    _traces(
        raw,
        d.ninth.table.read(9128),
        d.ninth.read(9134),
        d.demand.read(9162),
        data["history"],
    )
    # The two panels share observation masks, but use different relation signs
    # and report labels. Their respective direct readers are at indices 4 and 5.
    old_hits = _actions(raw, ref, labels, 4)
    new_hits = _actions(raw, fresh, fresh_labels, 5)
    expected, cost, totals = _summary(
        raw, np.concatenate((old_hits, new_hits), axis=-1)
    )
    point = _contrasts(cost.mean(0), totals.sum(0))
    draws = np.random.default_rng(919005).integers(64, size=(4096, 64))
    weights = np.stack([np.bincount(row, minlength=64) for row in draws])
    sampled = (weights @ totals.reshape(64, 15)).reshape(-1, 5, 3)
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
    for field in ("sites", "bits", "decision"):
        eq(raw[field][..., 1, :], raw[field][..., 2, :])
    passed = np.array(
        [
            np.all(point[:3] >= 0.05)
            and np.all(ci[1:3, 0] > 0)
            and p95[2, 0] <= 1.05 * p95[1, 0],
            np.all(point[3:] >= 0.05)
            and np.all(ci[4:, 0] > 0)
            and p95[4, 0] <= 1.05 * p95[2, 0]
            and np.all(primary[2, 4:8] - primary[4, 4:8] <= 1),
        ]
    )
    if s["passed"].shape != (2,) or s["passed"].dtype.kind != "b":
        raise ValueError("Expected boolean acceptance decisions")
    eq(s["passed"], passed)
    return {"reproduced": np.asarray(True), "passed": passed}


def report():
    return {
        "run": 9191,
        "registration": d.REG,
        "sources": [
            d.PINS[n]
            for n in (9128, 9134, 9155, 9159, 9162, 9178, 9182, 9188, 9189, 9190)
        ],
        "layout": "Rebuilt six-bit dispatch, grouped budgets, both panels, observations, SQL calls and timing comparisons under the paired layout resamples.",
    }, check(
        d.read(9188),
        d.read(9189),
        d.source.read(9159),
        d.source.labels(),
        d.fresh.read(9182),
        d.fresh.labels(),
        d.read(9190),
    )


if __name__ == "__main__":
    d.io.save(d.file(9191, "verify"), *report())
