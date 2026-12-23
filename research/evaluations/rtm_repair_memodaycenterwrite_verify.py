"""R9255. Audit value amplification, frozen controls and paired policy outcomes."""

import numpy as np
import rtm_repair_memodaycenterwrite_data as d
from rtm_repair_memodaycenterwrite_botany import ROWS as botany
from rtm_repair_memodaycenterwrite_pottery import ROWS as pottery
from rtm_repair_memodaydemandcost_verify import _percentile
from rtm_repair_memodaylater_verify import _paired, _read

eq = np.testing.assert_array_equal
ARMS = (
    "contrast",
    "off",
    "reverse",
    "concat",
    "post",
    "alone",
    "concat3",
    "post3",
    "center",
    "external",
)


def _labels(bank, earlier):
    text = np.asarray(pottery + botany)
    if (
        len(pottery) != 16
        or len(botany) != 16
        or text.shape != (32, 2, 5)
        or np.unique(text).size != 320
        or np.any(np.char.strip(text) == "")
    ):
        raise ValueError("Expected two distinct bilingual panels")
    strings = set(text.flat)
    for panel in earlier:
        if any(
            strings.intersection(a.flat) for a in panel.values() if a.dtype.kind == "U"
        ):
            raise ValueError("Previously used question or report")
    rows = text.reshape(64, 5)
    eq(bank["questions"], rows[:, 0])
    labels = _paired(
        925101, rows[:, 1:], np.tile([1, 0, 1, 0], (64, 1)), bank["reports"]
    )
    eq(labels, d.pairing()[1])
    return labels


def _join(bank):
    left, right = bank["left"], bank["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Unexpected evidence shape or dtype")
    rng = np.random.default_rng(925102)
    keys = rng.choice(10**6, size=(32, 2), replace=False)
    bit = rng.integers(2, size=32)
    first = rng.integers(2, size=(2, 32))
    flipped = np.zeros((3, 32), int)
    for offset in (0, 16):
        flipped[1, offset + rng.choice(16, size=8, replace=False)] = 1
    eq(left, np.tile(keys.repeat(2, axis=0), (2, 1, 1)))
    # Reconstruct actions by key, checking recorded edge order independently.
    signs = np.empty((3, 2, 64), int)
    for phase, tenant, slot in np.ndindex(signs.shape):
        rule = slot // 2
        a, b = left[tenant, slot]
        rows = right[phase, tenant, slot]
        eq(rows[:, 0], [b, a] if first[tenant, rule] else [a, b])
        lookup = dict(rows)
        answer = bit[rule] ^ tenant ^ flipped[phase, rule]
        eq((lookup[a], lookup[b]), (answer, 1 - answer))
        signs[phase, tenant, slot] = int(lookup[b]) - int(lookup[a])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    return signs


def _capture(raw, signs):
    eq(raw["direction"], signs)
    for key in ("a", "b", "x", "z17", "center", "h", "contrast"):
        size = (64, 4, 1024)
        if key in ("h", "contrast"):
            size = (2, *size)
        if raw[key].shape != size or raw[key].dtype != np.float32:
            raise ValueError(f"Bad captured state {key}")
    for key, size in (("errors", (32, 4)), ("general", (24, 3)), ("check", (2, 2))):
        if raw[key].shape != size or (raw[key] < 0).any():
            raise ValueError(f"Bad diagnostic {key}")
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Nonfinite state or diagnostic")

    def per_rule(residual):
        return np.abs(residual).reshape(32, -1).max(1)

    # Recompute the errors in the native float32 states before any readout.
    h = raw["h"]
    errors, general, check = raw["errors"], raw["general"], raw["check"]
    for i in range(2):
        amplified = 2 * h[i] - h[1 - i]
        eq(errors[:, i + 1], per_rule(amplified - raw["contrast"][i]))
    eq(errors[:, 3], per_rule((h[0] + h[1]) * 0.5 - raw["center"]))
    return (
        (errors <= 1e-4).all()
        and (check[:, 0] <= 1e-4).all()
        and (check[:, 1] == 0).all()
        and (general[:, 0] == 0).all()
        and np.array_equal(general[:, 1], general[:, 2])
    )


def _readouts(raw, signs, heads, policy):
    eq(d.ARMS, ARMS)
    eq(policy["direction"], signs)
    reports = np.stack([raw["a"], raw["b"]]).astype(float)
    amplified = 2 * reports - reports[::-1]

    def hidden(key):
        return np.stack([_read(heads, "alone", state) for state in raw[key]])

    def blind(key):
        y = _read(heads, "alone", raw[key])
        return np.stack((y, y))

    def direct(key, states):
        x = raw["x" if key == "concat" else "z17"]
        return np.stack(
            [_read(heads, key, np.concatenate((x, r), axis=-1)) for r in states]
        )

    contrast = hidden("contrast")
    alone = hidden("h")
    # Apply the same affine readout before forming the external difference.
    arms = np.stack(
        (
            contrast,
            blind("z17"),
            contrast[::-1],
            direct("concat", reports),
            direct("post", reports),
            alone,
            direct("concat", amplified),
            direct("post", amplified),
            blind("center"),
            2 * alone - alone[::-1],
        )
    )
    expected = np.where(
        signs[:, None, :, :, None] > 0, arms[None, :, 0, None], arms[None, :, 1, None]
    )
    scores, pred = policy["scores"], policy["pred"]
    if (
        scores.shape != expected.shape
        or pred.shape != expected.shape
        or scores.dtype != np.float64
        or pred.dtype != np.int8
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Unexpected reader scores or predictions")
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-9, equal_nan=False)
    eq(pred, expected > 0)
    eq(pred, scores > 0)
    eq(scores[:, 1, 0], scores[:, 1, 1])
    eq(scores[:, 8, 0], scores[:, 8, 1])
    eq(scores[:, 2], scores[:, 0, ::-1])
    return (
        np.array_equal(scores[0], scores[2])
        and np.max(np.abs(scores[:, 0] - scores[:, 9])) <= 1e-4
        and np.array_equal(pred[:, 0], pred[:, 9])
    )


def _metrics(pred, signs, labels):
    truth = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    conflict = labels[..., 0] != labels[..., 1]
    count = (pred == truth).sum(2)
    both = (count == 2) & conflict
    split = (pred[:, :, 0] != pred[:, :, 1]) & conflict
    hits = count.sum((-2, -1))
    agree = count[..., ~conflict].sum(-1)
    net = count[..., conflict].sum(-1)
    pairs = both.sum((-2, -1))
    different = split.sum((-2, -1))
    eq(net, 128 + 2 * pairs - different)
    eq(agree[:, 0], agree[:, 2])
    eq(net[:, 0] + net[:, 2], 256)

    # One draw includes both languages, both institutions and all four pairs.
    by = count[0].reshape(10, 32, 8).sum(2)
    pair_by = both[0].reshape(10, 32, 8).sum(2)
    deltas = np.vstack((by[0] - by, pair_by[0] - pair_by[5]))
    draws = np.random.default_rng(925401).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(ids, minlength=32) for ids in draws])
    ordered = np.sort(weights @ deltas.T, axis=0)
    bounds = np.column_stack([_percentile(ordered, q) for q in (1, 39)])
    return {
        "hits": hits,
        "agree": agree,
        "conflict": net,
        "both": pairs,
        "different": different,
        "ci": bounds[:-1],
        "pairCI": bounds[-1],
    }


def validate(earlier, heads, bank, raw, policy, score):
    labels = _labels(bank, earlier)
    signs = _join(bank)
    captured = _capture(raw, signs)
    consistent = _readouts(raw, signs, heads, policy)
    stable = captured and consistent
    expected = _metrics(policy["pred"], signs, labels)
    gain = expected["hits"][0, 0] - expected["hits"][0]
    low = expected["ci"][:, 0]
    both, agree = expected["both"][0], expected["agree"][0]
    useful = (
        stable
        and both[0] >= 80
        and expected["different"][0, 0] >= 64
        and gain[1] >= 24
        and gain[2] >= 8
        and (low[1:3] > 0).all()
        and agree[0] >= agree[1] - 4
    )
    controls = [3, 4, 6, 7]
    direct = stable and (gain[controls] >= 8).all() and (low[controls] > 0).all()
    improved = (
        stable
        and both[0] - both[5] >= 8
        and expected["pairCI"][0] > 0
        and agree[0] >= agree[5] - 4
        and gain[5] >= 0
    )
    flags = {
        "stable": stable,
        "useful": useful,
        "direct": direct,
        "improved": improved,
        "candidate": useful and direct and improved,
    }
    for key, value in (expected | flags).items():
        value = np.asarray(value)
        if score[key].shape != value.shape or score[key].dtype.kind != value.dtype.kind:
            raise ValueError(f"Unexpected score field {key}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=0, atol=1e-10, equal_nan=False
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "reproduced": np.asarray(True),
        "ci": expected["ci"],
        "pairCI": expected["pairCI"],
        **{k: np.asarray(v) for k, v in flags.items()},
    }


def report():
    stages = (9192, 9206, 9223, 9225, 9237, 9251, 9252, 9253, 9254)
    gate = d.prev.gate
    return {
        "run": 9255,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in stages],
        "layout": "Replayed fresh text pairs, source joins, float32 contrast and midpoint identities, independent affine readers, clean targets and both paired policy intervals.",
    }, validate(
        (
            gate.old.prev.read(9192),
            gate.old.read(9206),
            gate.read(9223),
            d.prev.read(9237),
        ),
        gate.read(9225),
        *(d.read(n) for n in stages[5:]),
    )


if __name__ == "__main__":
    d.io.save(d.file(9255, "verify"), *report())
