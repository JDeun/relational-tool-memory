"""R9229. Audit paired gate/value routing, matched report controls and gate effects."""

import numpy as np
import rtm_repair_memodaygate_data as d
from rtm_repair_memodaygate_inn import ROWS as inn
from rtm_repair_memodaygate_orchestra import ROWS as orchestra
from rtm_repair_memodaylater_verify import _paired, _read
from rtm_repair_memodayquerysign_normal import _certify

eq = np.testing.assert_array_equal
ARMS = (
    "gate",
    "off",
    "reverse",
    "erased",
    "concat",
    "post",
    "swap",
    "alone",
    "add",
    "pooled",
)


def _labels(old, prev, bank):
    text = np.asarray(orchestra + inn)
    if (
        len(orchestra) != 16
        or len(inn) != 16
        or text.shape != (32, 2, 5)
        or np.unique(text).size != 320
        or np.any(np.char.strip(text) == "")
    ):
        raise ValueError("Expected two fresh bilingual panels")
    for prior in (old, prev):
        if any(
            set(text.flat) & set(a.flat) for a in prior.values() if a.dtype.kind == "U"
        ):
            raise ValueError("Repeated question or report")
    rows = text.reshape(64, 5)
    eq(bank["questions"], rows[:, 0])
    bits = np.tile([1, 0, 1, 0], (64, 1))
    return _paired(922301, rows[:, 1:], bits, bank["reports"])


def _join(bank):
    left, right = bank["left"], bank["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Bad experience addresses")
    rng = np.random.default_rng(922302)
    keys = rng.choice(10**6, (32, 2), replace=False)
    bit = rng.integers(2, size=32)
    order = rng.integers(2, size=(2, 32))
    damaged = np.zeros((3, 32), int)
    for start in (0, 16):
        damaged[1, start + rng.choice(16, size=8, replace=False)] = 1
    signs = np.empty((3, 2, 64), int)
    for phase, tenant, slot in np.ndindex(signs.shape):
        i = slot // 2
        a, b = left[tenant, slot]
        eq([a, b], keys[i])
        rows = right[phase, tenant, slot]
        first = order[tenant, i]
        eq(rows[:, 0], keys[i, [first, 1 - first]])
        lookup = dict(rows)
        expected = bit[i] ^ tenant ^ damaged[phase, i]
        eq([lookup[a], lookup[b]], [expected, 1 - expected])
        signs[phase, tenant, slot] = int(lookup[b]) - int(lookup[a])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    return signs


def _capture(panel, signs):
    eq(panel["direction"], signs)
    for key in ("a", "b", "x", "z17", "h", "swap", "add"):
        shape = (64, 4, 1024)
        if key in ("h", "swap", "add"):
            shape = (2, *shape)
        if panel[key].shape != shape or panel[key].dtype != np.float32:
            raise ValueError(f"Unexpected gate capture {key}")
    pos = panel["positions"]
    errors = panel["errors"]
    if (
        pos.shape != (64, 4, 3)
        or pos.dtype.kind not in "iu"
        or np.any(pos < 0)
        or np.any(pos[..., 1:] <= pos[..., :-1])
        or panel["seconds"].shape != (32,)
        or np.any(panel["seconds"] <= 0)
        or errors.shape != (32, 3)
        or np.any(errors < 0)
        or not all(np.isfinite(a).all() for a in panel.values())
    ):
        raise ValueError("Bad span positions, timings or replay diagnostics")
    return np.all(errors <= 1e-4)


def _features(panel):
    """The opposite-write control changes h alone. Its supplied report is unchanged."""
    spans = tuple(panel[k].astype(float) for k in ("a", "b"))
    x, z = panel["x"], panel["z17"]
    h = panel["h"]

    def concat(states):
        return tuple(
            np.concatenate((state, r), axis=2)
            for state, r in zip(states, spans, strict=True)
        )

    yield "gate", concat(h)
    yield "concat", concat((x, x))
    yield "post", concat((z, z))
    yield "swap", concat(panel["swap"])
    yield "alone", h
    yield "add", panel["add"]
    yield "pooled", spans
    yield "off", concat((z, z))
    yield "reverse", concat(h[::-1])
    erased = np.concatenate((z, (spans[0] + spans[1]) / 2), axis=2)
    yield "erased", (erased, erased)


def _heads(train, heads, labels):
    if labels.shape != (64, 4, 2) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid training labels")
    eq(np.sort(labels.astype(int) @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    for key, states in _features(train):
        if key in ("off", "reverse", "erased"):
            continue
        for lang in (0, 1):
            x = np.vstack([a[lang::2].reshape(128, -1) for a in states]).astype(float)
            y = 2.0 * labels[lang::2].reshape(128, 2).T.ravel() - 1
            _certify(heads, key, lang, x, y, mass=0.5)


def _decisions(raw, signs, heads, policy):
    eq(policy["direction"], signs)
    eq(d.ARMS, ARMS)
    branches = {}
    for key, states in _features(raw):
        reader = "gate" if key in ("off", "reverse", "erased") else key
        branches[key] = np.stack([_read(heads, reader, col) for col in states])
    values = np.stack([branches[key] for key in ARMS])
    signed = np.where(
        signs[:, None, :, :, None] > 0,
        values[None, :, 0, None],
        values[None, :, 1, None],
    )
    np.testing.assert_allclose(
        policy["scores"], signed, atol=1e-9, rtol=0, equal_nan=False
    )
    eq(policy["pred"], policy["scores"] > 0)
    eq(policy["pred"], signed > 0)
    return signed > 0


def _bounds(correct):
    # One policy is all four pairs in both languages and both institutions.
    counts = correct[0].reshape(len(ARMS), 2, 32, 8).sum(axis=(1, 3))
    draw = np.random.default_rng(922801).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draw])
    delta = np.sort((counts[0] - counts) @ weights.T, axis=1)
    # Percentiles at ranks 102.375 and 3992.625.
    return np.column_stack(
        (
            (5 * delta[:, 102] + 3 * delta[:, 103]) / 8,
            (3 * delta[:, 3992] + 5 * delta[:, 3993]) / 8,
        )
    )


def validate(old, prev, trainbase, bank, train, heads, raw, policy, score):
    labels = _labels(old, prev, bank)
    signs = _join(bank)
    for key in ("a", "b", "x", "z17", "positions"):
        eq(train[key], trainbase[key])
    np.testing.assert_allclose(
        train["add"], trainbase["h"], atol=1e-4, rtol=0, equal_nan=False
    )
    train_ok = _capture(train, signs)
    test_ok = _capture(raw, signs)
    _heads(train, heads, old["labels"])
    pred = _decisions(raw, signs, heads, policy)
    check, general = raw["check"], raw["general"]
    if (
        check.shape != (2, 2)
        or general.shape != (24, 3)
        or np.any(check < 0)
        or np.any(general < 0)
    ):
        raise ValueError("Invalid whole-model or ordinary-input check")
    stable = (
        train_ok
        and test_ok
        and np.all(check[:, 0] <= 1e-4)
        and np.all(check[:, 1] == 0)
        and np.all(general[:, 0] == 0)
        and np.array_equal(general[:, 1], general[:, 2])
        and np.array_equal(policy["scores"][0], policy["scores"][2])
    )
    # The original tenant-to-source assignment defines truth during corruption too.
    truth = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    correct = pred == truth
    conflict = labels[..., 0] != labels[..., 1]
    pair = correct.sum(axis=2)
    hits = pair.sum(axis=(-1, -2))
    both = ((pair == 2) & conflict).sum(axis=(-1, -2))
    different = ((pred[:, :, 0] != pred[:, :, 1]) & conflict).sum(axis=(-1, -2))
    agree = pair[..., ~conflict].sum(-1)
    net = pair[..., conflict].sum(-1)
    eq(net, 2 * both + 128 - different)
    for key, count in (
        ("hits", hits),
        ("both", both),
        ("different", different),
        ("agree", agree),
        ("conflict", net),
    ):
        eq(score[key], count)
    ci = _bounds(correct)
    np.testing.assert_allclose(score["ci"], ci, atol=1e-10, rtol=0, equal_nan=False)
    gain = hits[0, 0] - hits[0]
    useful = (
        stable
        and both[0, 0] >= 80
        and different[0, 0] >= 64
        and gain[3] >= 24
        and ci[3, 0] > 0
        and agree[0, 0] >= agree[0, 3] - 4
    )
    causal = stable and np.all(gain[1:3] >= 8) and np.all(ci[1:3, 0] > 0)
    candidate = useful and causal and np.all(gain[4:] >= 8) and np.all(ci[4:, 0] > 0)
    flags = {
        "stable": stable,
        "useful": useful,
        "causal": causal,
        "candidate": candidate,
    }
    for key, flag in flags.items():
        if score[key].dtype.kind != "b" or score[key].shape != ():
            raise ValueError(f"Expected a scalar boolean {key}")
        eq(score[key], flag)
    return {
        "reproduced": np.asarray(True),
        "ci": ci,
        **{k: np.asarray(v) for k, v in flags.items()},
    }


def report():
    stages = tuple(range(9223, 9229))
    return {
        "run": 9229,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9192, 9206, 9207, *stages)],
        "layout": "Fresh paired rules, seeded experience joins, R9207 reuse, replay logs, fourteen ridge equations, ten readouts with matched report controls, paired intervals and adoption checks.",
    }, validate(
        d.old.prev.read(9192),
        d.old.read(9206),
        d.old.read(9207),
        *(d.read(n) for n in stages),
    )


if __name__ == "__main__":
    d.io.save(d.file(9229, "verify"), *report())
