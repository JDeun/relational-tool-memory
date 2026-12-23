"""R9306. Reconstruct selected reports from experience and recount both replays."""

from statistics import median

import numpy as np
import rtm_repair_memodaycounterpart_data as m

eq = np.testing.assert_array_equal


def reconstruct(bank, policy):
    eq(m.ARMS, ("shared", "off", "direct", "post", "concat", "postConcat"))
    readers = [0, 1, 6, 7, 8, 9]
    eq(m.READERS, readers)
    index = bank["index"]
    eq(index, index[::4].repeat(4, axis=0))
    values = policy["scores"][0, readers]
    eq(policy["pred"][0, readers], values > 0)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite clean scores")
    rows = []
    for slot in range(64):
        groups = [[] for _ in range(4)]
        question_bit = 2 if slot % 4 < 2 else 1
        sides = []
        for tenant in range(2):
            first, second = bank["left"][tenant, slot]
            action = dict(bank["right"][0, tenant, slot])
            if set(action) != {first, second} or set(action.values()) != {0, 1}:
                raise ValueError("Missing or ambiguous clean relation")
            sign = int(action[second]) - int(action[first])
            eq(policy["direction"][0, tenant, slot], sign)
            sides.append(int(sign < 0))
        eq(sorted(sides), [0, 1])
        for edge, pair in enumerate(index[slot]):
            for tenant, side in enumerate(sides):
                chosen, other = int(pair[side]), int(pair[1 - side])
                if chosen not in range(4) or other not in range(4):
                    raise ValueError("Invalid report ID")
                groups[chosen].append((edge, tenant, other))
        for chosen, group in enumerate(groups):
            if len(group) != 2 or {chosen ^ row[2] for row in group} != {1, 2}:
                raise ValueError("Expected the two distinct neighbors of each report")
            # IDs 0, 1, 2 and 3 correspond to YY, YN, NY and NN.
            truth = int((chosen & question_bit) == 0)
            observations = []
            for edge, tenant, other in group:
                queried = (chosen ^ other) == question_bit
                observations.append(
                    (edge, tenant, other, queried, values[:, tenant, slot, edge])
                )
            rows.append((truth, observations))
    return rows


def recount(rows, same, weights):
    count = np.zeros(16, int)
    changed = np.zeros((16, 6), int)
    hits = np.zeros((6, 2), int)
    gain = np.zeros_like(hits)
    loss = np.zeros_like(hits)
    gaps = [[] for _ in range(6)]
    minimum = np.zeros(6, int)
    for i, (truth, obs) in enumerate(rows):
        if same and obs[0][1] != obs[1][1]:
            continue
        count[i // 16] += 1
        for arm in range(6):
            a, b = (float(item[4][arm]) for item in obs)
            gaps[arm].append(abs(a - b))
            answers = (int(a > 0), int(b > 0))
            changed[i // 16, arm] += answers[0] != answers[1]
            # Try both possible outputs of a deterministic report-only key.
            minimum[arm] += min(answers.count(1), answers.count(0))
            for src in range(2):
                old = int(answers[src] == truth)
                current = int(answers[1 - src] == truth)
                hits[arm, int(not obs[src][3])] += old
                gain[arm, src] += max(old - current, 0)
                loss[arm, src] += max(current - old, 0)

    n = count.sum()
    flips = changed.sum(0)
    maximum = np.array([max(a, default=0.0) for a in gaps])
    diff = changed[:, 0] - changed[:, 2]
    size = weights @ count
    good = size > 0
    rates = np.sort((weights[good] @ diff) / size[good])
    bounds = np.zeros(2)
    for j, numerator in enumerate((1, 39)):
        if len(rates):
            k, r = divmod((len(rates) - 1) * numerator, 40)
            bounds[j] = (
                (40 - r) * rates[k] + r * rates[min(k + 1, len(rates) - 1)]
            ) / 40
    return {
        "n": n,
        "flips": flips,
        "minimum": minimum,
        "maxDiff": maximum,
        "medianDiff": np.array([median(a) if a else 0.0 for a in gaps]),
        "hits": hits,
        "loss": loss,
        "gain": gain,
        "candidate": (n != 0) & (minimum == 0) & (maximum <= 0.0001),
        "rateDiff": diff.sum() / n if n else 0.0,
        "validDraws": len(rates),
        "ci": bounds,
    }


def check(bank, policy, data, result):
    rows = reconstruct(bank, policy)
    eq(data["truth"], np.array([t for t, _ in rows]).reshape(64, 4))
    for k, name in enumerate(("edge", "tenant", "other", "conflict", "scores")):
        v = np.array([[item[k] for item in obs] for _, obs in rows])
        if name == "scores":
            eq(data[name], v.reshape(64, 4, 2, 6).transpose(3, 0, 1, 2))
        else:
            eq(data[name], v.reshape(64, 4, 2))
    draws = np.random.default_rng(930401).integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(row, minlength=16) for row in draws])
    full, subset = (recount(rows, same, weights) for same in (False, True))
    if set(result) != set(full):
        raise ValueError("Unexpected counterpart statistics")
    for key in full:
        expected = np.stack((full[key], subset[key]))
        actual = result[key]
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise ValueError(f"Invalid summary field {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=1e-12, equal_nan=False
            )
        else:
            eq(actual, expected)
    return {
        "reproduced": np.asarray(True),
        "minimum": result["minimum"],
        "candidate": result["candidate"],
        "ci": result["ci"],
    }


def report():
    return {
        "run": 9306,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9271, 9304, 9305)],
        "arms": m.ARMS,
        "layout": "Joined both original records, replayed each institution in edge order, enumerated constant decisions, and verified context-weighted intervals.",
    }, check(m.focus.read(9267), m.focus.read(9271), m.read(9304), m.read(9305))


if __name__ == "__main__":
    m.io.save(m.file(9306, "verify"), *report())
