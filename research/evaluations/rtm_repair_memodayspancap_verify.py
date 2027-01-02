"""R9216. Reconstruct outcome-dependent caps, reply paths and paired SQL costs."""

import numpy as np
import rtm_repair_memodayspancap_data as d
from rtm_repair_memodaybundle_verify import _common
from rtm_repair_memodaydemand_trace import _values
from rtm_repair_memodaydemandcost_verify import _percentile
from rtm_repair_memodaylater_verify import _paired
from rtm_repair_memodayspan_verify import _join, museum, studio
from rtm_repair_memodaywal_audit import _tables

eq = np.testing.assert_array_equal


def _validate(data, raw):
    for key in ("order", "weight"):
        eq(raw[key], data[key])
    if (
        data["history"].shape != (64, 31, 32)
        or data["limit"].shape != (2, 32)
        or data["limit"].dtype.kind not in "iu"
    ):
        raise ValueError("Invalid history or response limits")
    for name in ("bound", "skip"):
        x = raw[name]
        if x.shape != (64, 3) or x.dtype.kind != "f" or not np.all((0 <= x) & (x <= 1)):
            raise ValueError(f"Invalid {name} table")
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
    # Three waves of rank indices and one six-bit bundle table. A stop leaf
    # takes four bytes. Each remaining leaf stores a rank and two packed maps.
    storage = 3 + 8 * 3 + 64 * 2 + 64 + 256 * np.array([4, 9, 9, 9, 9])
    eq(raw["storage"], np.broadcast_to(storage, (64, 5)))
    rng = np.random.default_rng(921404)
    base = np.stack([rng.permutation(5) for _ in range(64 * 52)]).reshape(64, 52, 5)
    row = np.arange(256)[:, None]
    rotations = base[:, row // 5, (np.arange(5) - row) % 5]
    eq(raw["sequence"].reshape(64, 256, 5), rotations)


def _world(i, history):
    """Check the four map families independently of the SQLite server."""
    seed = 9214000 + i
    rng = np.random.default_rng(seed)
    pos = rng.permutation(32)
    cuts = rng.permutation(np.arange(1, 32))
    orientation = rng.integers(2, size=(31, 1))
    eq(history, (pos >= cuts[:, None]) ^ orientation)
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
    weight = np.ones(32, np.int64)
    weight[np.random.default_rng([921403, i]).permutation(32)[:4]] = 9
    return order, np.concatenate((cases, ~cases), axis=1), weight


def _choices(gain, seen, probability, weights, limits):
    """Choose an unseen site once. Charge whole groups of eligible prefixes."""
    improvement = gain @ weights
    best = np.where(seen, -np.inf, np.round(improvement, 12)).argmax(1)
    idx = (np.arange(256), best)
    if np.any(seen[idx]):
        raise ValueError("Selected an observed site")
    common = _common(best)
    eligible = np.repeat(common < 0, 4) & (improvement[idx] <= 0.5)
    choice = np.full((256, 5), -1, int)
    choice[:, 1] = best
    bounds, omissions = [], []
    # Three limits use the same eligibility rule and the same best probe.
    # Score in inferred rank order, not in the original physical-site order.
    for arm, cap in enumerate((np.full(32, 16), *limits), 2):
        loss = gain[idx] @ (weights * cap)
        level = np.round(loss, 12)
        payment = probability * np.maximum(loss, 0)
        omit = np.zeros(256, bool)
        for threshold in np.unique(level[eligible]):
            proposal = eligible & (level <= threshold)
            if payment[proposal].sum() > 1:
                break
            omit = proposal
        choice[:, arm] = np.where(omit, -1, best)
        bounds.append(payment[omit].sum())
        omissions.append(probability[omit].sum())
    bundle = np.stack([_common(col) for col in choice.T], axis=1)
    eq(bundle[:, 1:], np.broadcast_to(common[:, None], (64, 4)))
    return choice, bundle, bounds, omissions


def _traces(data, raw, table, plan, values):
    seen = _values(table, plan, values)
    likelihood = table["likelihood"].mean(1)
    if np.any(likelihood < 0) or np.min(values["gain"]) < -1e-12:
        raise ValueError("Gains and masses must be nonnegative")
    np.testing.assert_allclose(likelihood.sum(), 1, rtol=0, atol=1e-12)
    ranks = _tables()[0][0]
    bits = table["bits"]
    eq(bits @ (1 << np.arange(7, -1, -1)), np.arange(256))
    eq(ranks[bits @ (1 << np.arange(8))], table["ranks"])
    for i in range(64):
        order, change, weight = _world(i, data["history"][i])
        eq(raw["order"][i], order)
        eq(raw["change"][i], change)
        eq(raw["weight"][i], weight)
        choice, bundle, bound, skip = _choices(
            values["gain"], seen, likelihood, weight[order] / 2, data["limit"][:, order]
        )
        eq(raw["choice"][i], choice)
        eq(raw["bundle"][i], bundle)
        np.testing.assert_allclose(
            [raw["bound"][i], raw["skip"][i]],
            [bound, skip],
            atol=1e-12,
            rtol=0,
            equal_nan=False,
        )
        # Recover the first eight replies one wave at a time. The third
        # call can contain a ninth site only if known after the sixth reply.
        word = np.zeros((4, 64), int)
        for start, end in ((0, 3), (3, 6), (6, 8)):
            if start == 6:
                prefix = ((word[..., None] >> np.arange(6)) & 1) @ (
                    1 << np.arange(5, -1, -1)
                )
                early = bundle[prefix]
            address = order[ranks[word, start:end]]
            answer = np.take_along_axis(change, address, axis=-1)
            word += answer @ (1 << np.arange(start, end))
        first = order[ranks[word]]
        replies = np.take_along_axis(change, first, axis=-1)
        key = replies @ (1 << np.arange(7, -1, -1))
        eq(key // 4, prefix)
        eq(replies, bits[key])
        for arm in range(5):
            idx = (i, slice(None), slice(None), arm)
            rank = choice[key, arm]
            active = rank >= 0
            bundled = early[..., arm] >= 0
            eq(rank[bundled], early[..., arm][bundled])
            eq(raw["calls"][idx], 3 + (active & ~bundled))
            eq(raw["counts"][idx], 8 + active)
            site = np.full_like(rank, -1)
            site[active] = order[rank[active]]
            answer = np.full_like(rank, -1)
            answer[active] = change[(*np.nonzero(active), site[active])]
            if np.any(site[..., None] == first):
                raise ValueError("Ninth probe repeated an observed site")
            eq(raw["sites"][idx][..., :8], first)
            eq(raw["bits"][idx][..., :8], replies)
            eq(raw["sites"][idx][..., 8], site)
            eq(raw["bits"][idx][..., 8], answer)
            p = table["posterior"][key].copy()
            p[active] = plan["after"][key[active], rank[active], answer[active]]
            eq(raw["decision"][idx][..., order], np.round(p, 12) > 0.5)


def _actions(raw, pred, signs, labels):
    """Account for agreeing reports by permuting the targets and responses."""
    original = np.where(signs[..., None] > 0, labels[..., 0], labels[..., 1])
    counts = np.zeros((64, 4, 5, 2), dtype=np.int64)
    for actual, inferred in np.ndindex(2, 2):
        target = original[::-1] if actual else original
        response = pred[:, ::-1] if inferred else pred
        hits = (response == target).reshape(2, 2, 32, 8).sum((1, 3))
        changes = raw["change"][..., None, :] == actual
        decisions = raw["decision"] == inferred
        maps = (changes & decisions).sum(2)
        counts += (maps * raw["weight"][:, None, None, :]) @ hits.T
    return counts / (64 * 2)


def _effect(means):
    out = []
    for arm, reader in ((3, 4), (4, 5)):
        candidate = means[..., arm, :]
        always = means[..., 1, :]
        out.append(
            np.stack(
                [
                    1 - candidate[..., 0] / always[..., 0],
                    1 - candidate[..., 2] / always[..., 2],
                    1 - candidate[..., 3] / always[..., 3],
                    1 - candidate[..., 0] / means[..., 2, 0],
                    always[..., reader] - candidate[..., reader],
                    1 - candidate[..., 1] / always[..., 1],
                ],
                axis=-1,
            )
        )
    return np.stack(out, axis=-2)


def _summary(raw, hits):
    observations = np.stack(
        [raw[k] for k in ("calls", "counts", "wall", "cpu")], axis=-1
    )
    avg = observations.mean(2)
    avg[..., 2:] /= 1000
    combined = np.concatenate((avg, hits), axis=-1)
    main = combined[:, :3].mean(1)
    means = main.mean(0)
    ordered = np.sort(raw["wall"][:, :3].reshape(-1, 5), axis=0)
    p95 = _percentile(ordered, 38) / 1000
    draws = np.random.default_rng(921505).integers(64, size=(4096, 64))
    weights = np.stack([np.bincount(row, minlength=64) for row in draws])
    sampled = (weights @ main.reshape(64, 30) / 64).reshape(-1, 5, 6)
    sorted_effect = np.sort(_effect(sampled), axis=0)
    ci = np.stack([_percentile(sorted_effect, q) for q in (1, 39)], axis=-1)
    return {
        "primary": means,
        "exceptions": combined[:, 3].mean(0),
        "p95": p95,
        "effect": _effect(means),
        "ci": ci,
        "historyLoss": _effect(main)[..., 4],
    }


def check(data, raw, bank, ref, labels, score):
    _validate(data, raw)
    prompts = np.asarray(museum + studio).reshape(64, 5)
    eq(bank["questions"], prompts[:, 0])
    expected_labels = _paired(
        920601, prompts[:, 1:], np.tile([1, 0, 1, 0], (64, 1)), bank["reports"]
    )
    eq(labels, expected_labels)
    signs = _join(bank)
    eq(ref["direction"], signs)
    eq(ref["pred"], ref["scores"] > 0)
    pred = ref["pred"][0, [0, 4]]
    differing = (pred[:, 0] != pred[:, 1]).reshape(2, 32, 8)
    eq(data["limit"], 2 * differing.sum(-1))
    _traces(
        data,
        raw,
        d.b.ninth.table.read(9128),
        d.b.ninth.read(9134),
        d.b.demand.read(9162),
    )
    expected = _summary(raw, _actions(raw, pred, signs[0], labels))
    for key, value in expected.items():
        if score[key].shape != value.shape or score[key].dtype.kind != "f":
            raise ValueError(f"Invalid {key} summary")
        np.testing.assert_allclose(
            score[key], value, atol=1e-10, rtol=1e-12, equal_nan=False, err_msg=key
        )
    effect, ci, p95 = expected["effect"], expected["ci"], expected["p95"]
    passed = (
        np.all(effect[:, :3] >= 0.05, axis=1)
        & np.all(ci[:, 1:3, 0] > 0, axis=1)
        & (p95[3:] <= 1.05 * p95[1])
        & (effect[:, 4] <= 1)
    )
    if score["passed"].shape != (2,) or score["passed"].dtype.kind != "b":
        raise ValueError("Expected boolean adoption decisions")
    eq(score["passed"], passed)
    return {
        "reproduced": np.asarray(True),
        "passed": passed,
        "historyLoss": expected["historyLoss"],
    }


def report():
    stages = (9128, 9134, 9162, 9206, 9210, 9213, 9214, 9215)
    return {
        "run": 9216,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in stages],
        "layout": "Checked seeded worlds, signed response limits, whole-group omission budgets, all SQLite choices and decisions, history losses, intervals and adoption gates.",
    }, check(
        d.read(9213),
        d.read(9214),
        d.span.read(9206),
        d.span.read(9210),
        d.span.pairing()[1],
        d.read(9215),
    )


if __name__ == "__main__":
    d.io.save(d.file(9216, "verify"), *report())
