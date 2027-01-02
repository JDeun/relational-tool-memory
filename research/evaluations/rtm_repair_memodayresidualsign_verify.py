"""R9184. Audit the centered residual intervention against both external controls."""

import numpy as np
import rtm_repair_memodayquerysign_data as old
import rtm_repair_memodayresidualsign_data as d
from rtm_repair_memodayquerysign_normal import _certify
from rtm_repair_memodayresidualsign_first import ROWS as first
from rtm_repair_memodayresidualsign_second import ROWS as second

eq = np.testing.assert_array_equal


def _provenance(bank, train, heads):
    previous = old.read(9155)
    for name in ("train_questions", "train_reports", "labels"):
        eq(bank[name], previous[name])
    texts = np.asarray(first + second).ravel()
    if any(set(texts) & set(a.flat) for a in previous.values() if a.dtype.kind == "U"):
        raise ValueError("A held-out sentence already occurred in R9155")
    captured = old.read(9156)
    for name in ("x", "a", "y", "minus"):
        eq(train[name], captured[name])
    frozen = old.read(9157)
    for name in ("internal", "x", "y", "joint"):
        for field in ("loc", "sd", "w", "bias"):
            key = f"{name}_{field}"
            eq(heads[key], frozen[key])


def _labels(bank):
    rows = np.asarray(first + second).reshape(64, 8)
    if np.unique(rows).size != 512 or np.any(np.char.strip(rows) == ""):
        raise ValueError("Expected distinct questions, reports and references")
    rng = np.random.default_rng(917801)
    shuffle = np.stack([rng.permutation(4) for _ in rows])
    eq(bank["memory"], rows[:, 0])
    eq(bank["questions"], rows[:, 1])
    eq(bank["refs"], rows[:, 6:])
    eq(bank["reports"], rows[np.arange(64)[:, None], shuffle + 2])
    return np.isin(shuffle, (0, 2))


def _join(bank):
    """Follow the two recorded addresses and check each against the seeded rule."""
    left, right = bank["left"], bank["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid evidence rows")
    rng = np.random.default_rng(917802)
    codes = rng.choice(10**6, size=(32, 2), replace=False)
    rule = rng.integers(2, size=32)
    first_index = rng.integers(2, size=(2, 32))
    altered = np.zeros((3, 32), int)
    for start in (0, 16):
        altered[1, start + rng.choice(16, size=8, replace=False)] = 1
    signs = np.empty((3, 2, 64), int)
    for phase, tenant, slot in np.ndindex(signs.shape):
        policy = slot // 2
        lo, hi = left[tenant, slot]
        eq([lo, hi], codes[policy])
        links = right[phase, tenant, slot]
        flip = first_index[tenant, policy]
        eq(links[:, 0], codes[policy, [flip, 1 - flip]])
        actions = dict(links)
        expected = rule[policy] ^ tenant ^ altered[phase, policy]
        eq([actions[lo], actions[hi]], [expected, 1 - expected])
        signs[phase, tenant, slot] = int(actions[hi]) - int(actions[lo])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    return signs


def _capture(train, raw):
    for record in (train, raw):
        for key in ("x", "a", "y", "minus", "zero", "center", "origin"):
            value = record[key]
            shape = (2, 1024) if key == "origin" else (64, 4, 1024)
            if (
                value.shape != shape
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid residual capture for {key}")
    for value, shape in (
        (train["errors"], (32,)),
        (raw["errors"], (32, 5)),
        (raw["check"], (3,)),
    ):
        if value.shape != shape or not np.all((value >= 0) & (value <= 1e-4)):
            raise ValueError("Failed forward replay or intervention invariant")
    # The residual addition is in model precision. Only the averaging is double.
    states = (train["x"] + train["a"]).reshape(32, 2, 4, 1024)
    origin = states.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    eq(train["origin"], origin)
    eq(raw["origin"], origin)


def _heads(bank, train, heads):
    labels = bank["labels"]
    if labels.shape != (64, 4) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Invalid training labels")
    for lang in (0, 1):
        target = 2.0 * labels[lang::2].ravel() - 1.0
        signed = np.concatenate((target, -target))

        def rows(name, lang=lang):
            return train[name][lang::2].reshape(-1, 1024)

        x = rows("x")
        v = (x + rows("a")).astype(float)
        y = rows("y").astype(float)
        late = y - 2 * (v - train["origin"][lang])
        for name, neg in (
            ("internal", rows("minus")),
            ("center", rows("center")),
            ("zero", rows("zero")),
            ("late", late),
        ):
            _certify(heads, name, lang, np.vstack((y, neg)), signed, mass=0.5)
        for name, positive in (
            ("x", x),
            ("v", v),
            ("y", y),
            ("joint", np.hstack((x, y))),
        ):
            _certify(heads, name, lang, positive.astype(float), target, mass=1.0)


def _affine(heads, name):
    w = heads[name + "_w"] / heads[name + "_sd"]
    intercept = heads[name + "_bias"] - np.einsum("ld,ld->l", heads[name + "_loc"], w)
    return w, intercept


def _read(heads, name, states):
    w, b = _affine(heads, name)
    scores = np.empty((64, 4))
    for lang in (0, 1):
        scores[lang::2] = states[lang::2].astype(float) @ w[lang] + b[lang]
    return scores


def _predictions(heads, raw, signs, policy):
    eq(raw["direction"], signs)
    eq(policy["direction"], signs)
    for key, shape in (("fold", (2, 64, 4)), ("sum", (64, 4))):
        if raw[key].shape != shape or not np.isfinite(raw[key]).all():
            raise ValueError(f"Invalid external projection {key}")
    x, a, y = (raw[key] for key in ("x", "a", "y"))
    v = x + a
    lang = np.arange(64) % 2
    late = y.astype(float) - 2 * (v.astype(float) - raw["origin"][lang, None])
    s = signs[..., None]

    def select(positive, negative):
        return np.where(s > 0, positive, negative)

    def paired(name, negative):
        return select(_read(heads, name, y), _read(heads, name, negative))

    plus = _read(heads, "center", y)
    minus = _read(heads, "center", raw["center"])
    # F(-v) = D(t * u) - F(v). The bias belongs to the reader, not the sum.
    w, b = _affine(heads, "zero")
    positive_part = np.einsum("nkd,nd->nk", y.astype(float), w[lang])
    identity = b[lang, None] + select(positive_part, raw["sum"] - positive_part)
    expected = np.stack(
        [
            select(plus, minus),
            np.broadcast_to(plus, (3, 2, 64, 4)),
            paired("zero", raw["zero"]),
            paired("internal", raw["minus"]),
            paired("late", late),
            s * _read(heads, "x", x),
            s * _read(heads, "v", v),
            s * _read(heads, "y", y),
            s * _read(heads, "joint", np.concatenate((x, y), axis=-1)),
            s * (plus - minus) / 2,
            select(*raw["fold"]),
            identity,
        ],
        axis=1,
    )
    scores = policy["scores"]
    if scores.shape != expected.shape or not np.isfinite(scores).all():
        raise ValueError("Expected 12 complete score paths")
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-9)
    eq(policy["pred"], expected > 0)
    eq(policy["pred"], scores > 0)


def _intervals(pair):
    """Reconstruct the same policy draws for both action and joint-correct gains."""
    groups = pair.reshape(12, 32, 8)
    hits = groups.sum(axis=2)
    both = np.count_nonzero(groups == 2, axis=2)
    differences = np.vstack((hits[0] - hits, both[0] - both[3]))
    draws = np.random.default_rng(918305).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    ordered = np.sort(differences @ weights.T, axis=-1)
    bounds = []
    for numerator in (1, 39):
        i, r = divmod((len(weights) - 1) * numerator, 40)
        bounds.append(((40 - r) * ordered[:, i] + r * ordered[:, i + 1]) / 40)
    ci = np.stack(bounds, axis=1)
    return ci[:-1], ci[-1]


def validate(bank, train, heads, raw, policy, score):
    _capture(train, raw)
    _heads(bank, train, heads)
    labels = _labels(bank)
    signs = _join(bank)
    _predictions(heads, raw, signs, policy)
    target = (signs[0, :, :, None] > 0) == labels
    pred = policy["pred"]
    pair = (pred == target).sum(axis=2)
    same = np.count_nonzero(pred[:, :, 0] == pred[:, :, 1], axis=(-2, -1))
    both = np.count_nonzero(pair == 2, axis=(-2, -1))
    hits = pair.sum(axis=(-2, -1))
    eq(hits, 2 * both + same)
    ci, pair_ci = _intervals(pair[0])
    general, scores = raw["general"], policy["scores"]
    source, control = (0, 2), (10, 11)
    maximum = np.abs(scores[:, source] - scores[:, control]).max(axis=(0, 2, 3, 4))
    mismatch = np.count_nonzero(pred[:, source] != pred[:, control], axis=(0, 2, 3, 4))
    for key, expected in (
        ("hits", hits),
        ("both", both),
        ("same", same),
        ("ci", ci),
        ("pairCI", pair_ci),
        ("maxError", maximum),
        ("mismatch", mismatch),
    ):
        if score[key].shape != expected.shape:
            raise ValueError(f"Invalid {key} shape")
        np.testing.assert_allclose(score[key], expected, rtol=0, atol=1e-10)

    stable = (
        general.shape == (24, 3)
        and np.isfinite(general).all()
        and np.all(general[:, 0] == 0)
        and np.array_equal(general[:, 1], general[:, 2])
        and np.array_equal(scores[0], scores[2])
    )
    valid = stable and np.all(maximum <= 1e-4) and not mismatch.any()
    margin = hits[0, 0] - hits[0]
    required = [1, 4, 5, 6, 7, 8, 10]
    flags = {
        "stable": stable,
        "improved": valid and both[0, 0] >= both[0, 3] + 16 and pair_ci[0] > 0,
        "useful": valid and margin[1] >= 80 and margin[5] >= -4 and both[0, 0] >= 192,
        "unique": valid
        and np.all(margin[required] >= 8)
        and np.all(ci[required, 0] > 0),
    }
    for key, expected in flags.items():
        value = np.asarray(score[key])
        if value.shape != () or value.dtype.kind != "b":
            raise ValueError(f"Expected scalar boolean {key}")
        eq(value, expected)
    return {
        "reproduced": np.asarray(True),
        "maxError": maximum,
        "mismatch": mismatch,
        "ci": ci,
        "pairCI": pair_ci,
        **{key: np.asarray(value) for key, value in flags.items()},
    }


def report():
    stages = tuple(range(9178, 9184))
    values = [d.read(n) for n in stages]
    _provenance(*values[:3])
    return {
        "run": 9184,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9155, 9156, 9157, *stages)],
        "layout": "Pinned B states and readers, ridge normal equations, seeded joins, "
        "twelve signed score paths and paired policy intervals. External control "
        "differences cover all phases and tenants, centered folding then zero identity.",
    }, validate(*values)


if __name__ == "__main__":
    d.io.save(d.file(9184, "verify"), *report())
