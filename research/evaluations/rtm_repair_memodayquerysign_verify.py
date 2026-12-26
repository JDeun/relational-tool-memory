"""R9161. Independent query-sign readouts, experience joins and paired tests."""

import numpy as np
import rtm_repair_memodayquerysign_data as data
import rtm_repair_memodayquerysign_normal as normal
from rtm_repair_memodayquerysign_first import ROWS as first
from rtm_repair_memodayquerysign_second import ROWS as second

eq = np.testing.assert_array_equal


def _labels(bank):
    rows = np.asarray(first + second).reshape(64, 8)
    if np.unique(rows).size != rows.size or np.any(np.char.strip(rows) == ""):
        raise ValueError("Expected 512 distinct held-out strings")
    rng = np.random.default_rng(915501)
    positions = np.stack([rng.permutation(4) for _ in rows])
    eq(bank["memory"], rows[:, 0])
    eq(bank["questions"], rows[:, 1])
    eq(bank["reports"], rows[np.arange(64)[:, None], positions + 2])
    eq(bank["refs"], rows[:, 6:])
    return np.isin(positions, (0, 2))


def _relations(bank):
    left, right = bank["left"], bank["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Malformed two-hop memory tables")
    rng = np.random.default_rng(915502)
    codes = rng.choice(10**6, size=(32, 2), replace=False)
    rule = rng.integers(2, size=32)
    swap = rng.integers(2, size=(2, 32))
    damaged = set()
    for start in (0, 16):
        damaged.update(start + rng.choice(16, size=8, replace=False))
    signs = np.empty((3, 2, 64), int)
    for stage, tenant, slot in np.ndindex(signs.shape):
        i = slot // 2
        links = right[stage, tenant, slot]
        a, b = left[tenant, slot]
        eq([a, b], codes[i])
        first_row = swap[tenant, i]
        eq(links[:, 0], codes[i, [first_row, 1 - first_row]])
        # Resolve both historical inputs through the address-indexed second hop.
        actions = dict(links)
        flip = rule[i] ^ tenant ^ int(stage == 1 and i in damaged)
        eq([actions[a], actions[b]], [flip, 1 - flip])
        signs[stage, tenant, slot] = int(actions[b]) - int(actions[a])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    return signs


def _capture(values):
    for name, shape in (("errors", (32, 4)), ("check", (2,))):
        x = values[name]
        if x.shape != shape or not np.all(np.abs(x) <= 1e-5):
            raise ValueError(f"Query intervention check failed for {name}")


def _read(x, heads, name):
    loc, sd, w, bias = (heads[f"{name}_{k}"] for k in ("loc", "sd", "w", "bias"))
    scores = np.empty((64, 4))
    for lang in (0, 1):
        z = (x[lang::2].astype(float) - loc[lang]) / sd[lang]
        scores[lang::2] = z @ w[lang] + bias[lang]
    return scores


def _predictions(heads, raw, signs, policy):
    eq(raw["direction"], signs)
    eq(policy["direction"], signs)
    shape = (64, 4, heads["internal_w"].shape[1])
    for name in ("x", "a", "y", "minus"):
        if raw[name].shape != shape or not np.isfinite(raw[name]).all():
            raise ValueError(f"Invalid held-out states for {name}")
    x, a, y, minus = (raw[k] for k in ("x", "a", "y", "minus"))
    # The post-block control subtracts twice the original attention output.
    # It never reads the measured state with the negated query.
    late = y.astype(float) - 2.0 * a.astype(float)
    positive = _read(y, heads, "internal")
    negative = _read(minus, heads, "internal")
    s = signs[..., None]
    expected = np.stack(
        [
            np.where(s > 0, positive, negative),
            np.broadcast_to(positive, (3, 2, 64, 4)),
            np.where(s > 0, _read(y, heads, "bypass"), _read(late, heads, "bypass")),
            np.where(s > 0, positive, _read(late, heads, "internal")),
            s * _read(x, heads, "x"),
            s * _read(a, heads, "a"),
            s * _read(y, heads, "y"),
            s * _read(np.concatenate((x, y), axis=-1), heads, "joint"),
            s * (positive - negative) / 2,
        ],
        axis=1,
    )
    scores = policy["scores"]
    if scores.shape != expected.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores on all nine paths")
    np.testing.assert_allclose(scores, expected, atol=1e-9, rtol=0)
    eq(policy["pred"], scores > 0)
    eq(policy["pred"], expected > 0)


def _intervals(pair):
    # Count every policy with both tenants, both languages and all four reports.
    counts = pair.reshape(3, 9, 32, 8).sum(axis=-1)
    rng = np.random.default_rng(916005)
    draws = rng.integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    samples = np.sort((counts[:, :1] - counts) @ weights.T, axis=-1)
    endpoints = []
    for q in (1, 39):
        i, r = divmod(q * (len(weights) - 1), 40)
        endpoints.append(((40 - r) * samples[..., i] + r * samples[..., i + 1]) / 40)
    return np.stack(endpoints, axis=-1)


def validate(bank, train, heads, raw, policy, score):
    normal.check(bank, train, heads)
    _capture(train)
    _capture(raw)
    if train["prior"].shape != (2,) or not np.all(np.abs(train["prior"]) <= 1e-4):
        raise ValueError("Training capture differs from the prior forward pass")
    labels = _labels(bank)
    signs = _relations(bank)
    _predictions(heads, raw, signs, policy)

    # Even corrupted memory is judged against the original pair of rules.
    target = (signs[0, :, :, None] > 0) == labels
    answers = policy["pred"]
    pair = (answers == target).sum(axis=2)
    hits = pair.sum(axis=(-1, -2))
    both = (pair == 2).sum(axis=(-1, -2))
    same = (answers[:, :, 0] == answers[:, :, 1]).sum(axis=(-1, -2))
    eq(hits, 2 * both + same)
    ci = _intervals(pair)
    different = np.count_nonzero(answers[0, 8] != answers[0, 5])
    for key, expected in (
        ("hits", hits),
        ("both", both),
        ("same", same),
        ("ci", ci),
        ("different", different),
    ):
        if np.shape(score[key]) != np.shape(expected):
            raise ValueError(f"Invalid {key} shape")
        eq(score[key], expected)

    general = raw["general"]
    stable = (
        general.shape == (24, 3)
        and np.isfinite(general).all()
        and np.all(general[:, 0] == 0)
        and np.array_equal(general[:, 1], general[:, 2])
    )
    restored = all(
        np.array_equal(policy[k][0], policy[k][2]) for k in ("scores", "direction")
    )
    margin = hits[0, 0] - hits[0]
    useful = (
        stable
        and restored
        and margin[1] >= 80
        and margin[6] >= -4
        and both[0, 0] >= 192
    )
    unique = (
        stable and restored and np.all(margin[1:8] >= 8) and np.all(ci[0, 1:8, 0] > 0)
    )
    flags = {
        "general": stable,
        "restored": restored,
        "useful": useful,
        "unique": unique,
    }
    for key, expected in flags.items():
        value = np.asarray(score[key])
        if value.shape != () or value.dtype.kind != "b":
            raise ValueError(f"Expected scalar boolean for {key}")
        eq(value, expected)
    return {
        "reproduced": np.array(True),
        "different": np.asarray(different),
        **{key: np.asarray(flag) for key, flag in flags.items()},
    }


def report():
    sources = (9155, 9156, 9157, 9158, 9159, 9160)
    return {
        "run": 9161,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in sources],
        "layout": "Independent checks of the six readers, two-hop evidence, "
        "nine score paths, paired intervals and general input preservation. "
        "Different counts clean disagreements between signed contrast and attention.",
    }, validate(*(data.read(n) for n in sources))


if __name__ == "__main__":
    data.io.save(data.file(9161, "verify"), *report())
