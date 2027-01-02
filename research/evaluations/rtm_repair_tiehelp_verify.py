"""R7107. Rebuild four text readers, held-out reliability and gated comparisons."""

import numpy as np
import rtm_repair_tagbank_direct as direct
import rtm_repair_tiehelp_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(7107, "verify")


def sign(x):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise ValueError("Invalid comparison")
    return (x > 1e-12).astype(int) - (x < -1e-12).astype(int)


def literals(prompts):
    """Retain displayed code points, including old Unicode escape notation."""
    pairs = []
    if prompts.ndim != 2 or prompts.shape[1] != 2:
        raise ValueError("Expected paired displays")
    for line in prompts.ravel():
        lines = line.splitlines()
        if len(lines) < 3 or lines[2].count("`") != 4:
            raise ValueError("Missing visible input or output")
        pairs.append(lines[2].split("`")[1::2])
    if pairs[::2] != pairs[1::2] or not all(all(p) for p in pairs):
        raise ValueError("Blank or conflicting displays")
    return np.asarray(pairs[::2])


def text_scores(prefix, data):
    index = data["index"]
    n = 128 if prefix == "new" else 256
    if prefix == "new":
        past, live = data["historyExample"], data["example"]
    else:
        past, live = literals(data["history"]), literals(data["prompt"])
    canonical = np.array(list(np.ndindex(8, 2, 2, 2)))
    if (
        not np.array_equal(data["historyIndex"], canonical)
        or not np.array_equal(data["receipt"], 1 - 2 * canonical[:, 2])
        or past.shape != (64, 2)
        or live.shape != (n, 2)
        or index.shape != (n, 3 if prefix == "new" else 4)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], np.arange(8)).all()
        or not np.isin(index[:, 1:3], (0, 1)).all()
    ):
        raise ValueError("Invalid historical or live assignments")
    slots = 2 * index[:, 0] + index[:, 1]
    features = [direct._features(x, y) for x, y in live]
    results = np.empty((4, n))
    weights = np.zeros((16, 4), dtype=int)
    for block in range(16):
        rows = past[4 * block : 4 * block + 4]
        if not np.array_equal(rows[:2, 0], rows[2:, 0]) or rows[0, 0] == rows[1, 0]:
            raise ValueError("Expected two paired inputs")
        history = [direct._features(x, y) for x, y in rows]
        for j in range(4):
            a, b, c, d = (row[j] for row in history)
            project = direct._compare([a, b], [c, d])
            for i in np.flatnonzero(slots == block):
                results[j, i] = project(features[i][j])
            # Each fold excludes both responses to the same historical input.
            fit0, fit1 = direct._compare([a], [c]), direct._compare([b], [d])
            held = sign([fit0(b), fit0(d), fit1(a), fit1(c)])
            weights[block, j] = max(0, held @ np.array([1, -1, 1, -1]))
    return results, weights


def decisions(prefix, index, fixed, text, weights):
    new = prefix == "new"
    n = 128 if new else 256
    if (
        fixed["choice"].shape != ((2, 6, 11, n) if new else (2, 4, 15, n))
        or not np.isin(fixed["choice"], (-1, 0, 1)).all()
        or (new and not np.isin(fixed["shared"], (-1, 0, 1)).all())
    ):
        raise ValueError("Invalid frozen reader decisions")
    clean = fixed["choice"][:, 0]
    votes = sign(text)
    gap = votes.sum(0)
    keep = sign(gap)
    gate = np.stack([gap == 0, np.abs(gap) <= 1])
    weight = weights[2 * index[:, 0] + index[:, 1]].T
    common = np.vstack([votes, sign(text.sum(0)), sign((votes * weight).sum(0))])
    rows = []
    for b in range(2):
        before = (
            [clean[b, 2], clean[b, 0], fixed["shared"][b]]
            if new
            else clean[b, [9, 3, 8]]
        )
        tail = [1, 8, 9] if new else [1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 14]
        rows.append(np.vstack([keep, before, common, clean[b, tail]]))
    return gate, np.where(gate[:, None, None], np.stack(rows), keep)


def outcomes(index, choice):
    truth = 1 - 2 * index[:, 2].astype(int)
    hit = (1 + choice * truth) / 2

    def gaps(keep):
        avg = hit[..., keep].mean(-1)
        best = np.delete(avg, [1, 3], axis=-1).max(-1)
        return avg[..., 1, None] - np.stack([avg[..., 0], avg[..., 2], best], -1)

    return {
        "Hit": hit,
        "Delta": gaps(np.ones(len(index), bool)),
        "Leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
    }


def difference(record, name, expected):
    actual = record.get(name)
    if (
        not isinstance(actual, np.ndarray)
        or actual.shape != expected.shape
        or actual.dtype.kind not in "fiu"
        or not np.isfinite(actual).all()
    ):
        raise ValueError(f"Invalid {name}")
    return np.abs(actual - expected)


def verify(new, new_fixed, old, old_fixed, policy, score):
    errors, restored = {}, []
    checked = 0
    for prefix, data, fixed in (("new", new, new_fixed), ("old", old, old_fixed)):
        text, weight = text_scores(prefix, data)
        gate, choice = decisions(prefix, data["index"], fixed, text, weight)
        errors[prefix + "TextError"] = difference(policy, prefix + "Text", text).max(-1)
        for key, value in (("Weight", weight), ("Gate", gate), ("Choice", choice)):
            if not np.array_equal(policy.get(prefix + key), value):
                raise ValueError(f"Incorrect {prefix}{key}")
        if (
            policy[prefix + "Gate"].dtype.kind != "b"
            or policy[prefix + "Weight"].dtype.kind not in "iu"
            or not np.array_equal(policy.get(prefix + "Passed"), fixed["passed"])
        ):
            raise ValueError(
                "Expected Boolean gates, integer weights and restoration flags"
            )
        for key, value in outcomes(data["index"], choice).items():
            diff = difference(score, prefix + key, value)
            errors[prefix + key + "Error"] = diff.max(-1) if key == "Hit" else diff
        checked += choice.size
        if fixed["passed"].shape != (2,) or fixed["passed"].dtype.kind != "b":
            raise ValueError("Missing restoration checks")
        restored.append(fixed["passed"])
    maximum = max(x.max() for x in errors.values())
    if maximum > 1e-12:
        raise ValueError("Incorrect text comparisons or gated outcomes")
    return {
        **errors,
        "checked": np.asarray(checked),
        "maxError": np.asarray(maximum),
        "restored": np.stack(restored),
        "passed": np.asarray(np.all(restored)),
    }


def report():
    new = io.load(src.new.DEST, PINS[7096])
    new_fixed = io.load(src.new.file(7099, "policy"), PINS[7099])
    old = io.load(src.old.DEST, PINS[7081])
    old_fixed = io.load(src.old.file(7084, "policy"), PINS[7084])
    policy = io.load(src.DEST, PINS[7105])
    score = io.load(src.file(7106, "score"), PINS[7106])
    return {
        "run": 7107,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7081, 7084, 7096, 7099, 7105, 7106)],
        "layout": "Rebuild text scores and held-out weights from visible strings with frozen feature and comparison functions. Replay both gates, reader assignments, ticket scores and gaps with each group omitted. Restoration flags are ordered new then old.",
    }, verify(new, new_fixed, old, old_fixed, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
