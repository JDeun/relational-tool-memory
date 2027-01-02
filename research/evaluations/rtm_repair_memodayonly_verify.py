"""R9241. Held-out replay using the frozen R9225 heads and unchanged truth."""

import numpy as np
import rtm_repair_memodayonly_data as d
from rtm_repair_memodaydemandcost_verify import _percentile
from rtm_repair_memodaygate_verify import _capture, _features
from rtm_repair_memodaylater_verify import _paired, _read
from rtm_repair_memodayonly_games import ROWS as games
from rtm_repair_memodayonly_press import ROWS as press

eq = np.testing.assert_array_equal
ARMS = ("alone", "off", "reverse", "concat", "post", "gate", "swap", "add", "pooled")


def _labels(old, span, gate, bank):
    rows = np.asarray(press + games)
    if (
        len(press) != 16
        or len(games) != 16
        or rows.shape != (32, 2, 5)
        or np.unique(rows).size != 320
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Expected two distinct bilingual panels")
    strings = set(rows.flat)
    for panel in (old, span, gate):
        if any(
            strings.intersection(a.flat) for a in panel.values() if a.dtype.kind == "U"
        ):
            raise ValueError("Previously used question or report")
    rows = rows.reshape(64, 5)
    eq(bank["questions"], rows[:, 0])
    return _paired(923701, rows[:, 1:], np.tile([1, 0, 1, 0], (64, 1)), bank["reports"])


def _join(bank):
    """Compare both edges to the seed, then retrieve in address order."""
    left, right = bank["left"], bank["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Bad experience addresses")
    rng = np.random.default_rng(923702)
    keys = rng.choice(10**6, size=(32, 2), replace=False)
    rules = rng.integers(2, size=32)
    first = rng.integers(2, size=(2, 32))
    changed = np.zeros((3, 32), int)
    for start in (0, 16):
        changed[1, start + rng.choice(16, size=8, replace=False)] = 1
    eq(left, np.broadcast_to(keys.repeat(2, axis=0), left.shape))
    indices = first[..., None] ^ np.arange(2)
    addresses = keys[np.arange(32)[None, :, None], indices].repeat(2, axis=1)
    eq(right[..., 0], np.broadcast_to(addresses, right[..., 0].shape))
    outcomes = rules[None, None, :] ^ np.arange(2)[None, :, None] ^ changed[:, None, :]
    # Find each keyed action by following the left-hand address to its row.
    matched = right[..., None, :, 0] == left[None, ..., :, None]
    eq(matched.sum(-1), 1)
    actions = (matched * right[..., None, :, 1]).sum(-1, dtype=np.int64)
    eq(actions, outcomes.repeat(2, axis=2)[..., None] ^ np.arange(2))
    return actions[..., 1] - actions[..., 0]


def _decisions(raw, signs, heads, policy):
    eq(d.ARMS, ARMS)
    eq(policy["direction"], signs)
    arms = {}
    # Only the separately fitted controls receive their matching R9225 heads.
    # R9229 off/reverse supplied r to a wider head and cannot serve here.
    for key, states in _features(raw):
        if key in ("off", "reverse", "erased"):
            continue
        arms[key] = np.stack([_read(heads, key, v) for v in states])
    off = _read(heads, "alone", raw["z17"])
    arms["off"] = np.stack((off, off))
    arms["reverse"] = arms["alone"][::-1]
    choices = np.stack([arms[key] for key in ARMS])
    expected = np.where(
        signs[:, None, :, :, None] > 0,
        choices[None, :, 0, None],
        choices[None, :, 1, None],
    )
    eq(expected[:, 1, 0], expected[:, 1, 1])
    eq(expected[:, 2], expected[:, 0, ::-1])
    np.testing.assert_allclose(
        policy["scores"], expected, rtol=0, atol=1e-9, equal_nan=False
    )
    eq(policy["pred"], policy["scores"] > 0)
    eq(policy["pred"], expected > 0)
    return expected > 0


def _bounds(correct):
    counts = correct[0].reshape(len(ARMS), 2, 32, 8).sum(axis=(1, 3))
    draws = np.random.default_rng(924001).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    ordered = np.sort(weights @ (counts[0] - counts).T, axis=0)
    return np.column_stack([_percentile(ordered, q) for q in (1, 39)])


def validate(old, span, gate, heads, bank, raw, policy, score):
    labels = _labels(old, span, gate, bank)
    signs = _join(bank)
    test_ok = _capture(raw, signs)
    pred = _decisions(raw, signs, heads, policy)
    check, general = raw["check"], raw["general"]
    if (
        check.shape != (2, 2)
        or general.shape != (24, 3)
        or np.any(check < 0)
        or np.any(general < 0)
    ):
        raise ValueError("Invalid model entry or general-input diagnostics")
    stable = (
        test_ok
        and np.all(check[:, 0] <= 1e-4)
        and np.all(check[:, 1] == 0)
        and np.all(general[:, 0] == 0)
        and np.array_equal(general[:, 1], general[:, 2])
        and np.array_equal(policy["scores"][0], policy["scores"][2])
    )
    truth = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    conflict = labels[..., 0] != labels[..., 1]
    correct = pred == truth
    pair = correct.sum(axis=2)
    hits = pair.sum(axis=(-1, -2))
    both = ((pair == 2) & conflict).sum(axis=(-1, -2))
    different = ((pred[:, :, 0] != pred[:, :, 1]) & conflict).sum(axis=(-1, -2))
    agree = pair[..., ~conflict].sum(-1)
    net = pair[..., conflict].sum(-1)
    eq(net, 2 * both + 128 - different)
    eq(agree[:, 0], agree[:, 2])
    eq(net[:, 0] + net[:, 2], 256)
    for name, v in (
        ("hits", hits),
        ("both", both),
        ("different", different),
        ("agree", agree),
        ("conflict", net),
    ):
        eq(score[name], v)
    ci = _bounds(correct)
    np.testing.assert_allclose(score["ci"], ci, rtol=0, atol=1e-10, equal_nan=False)
    gain = hits[0, 0] - hits[0]
    useful = (
        stable
        and both[0, 0] >= 80
        and different[0, 0] >= 64
        and agree[0, 0] >= agree[0, 1] - 4
        and gain[1] >= 24
        and gain[2] >= 8
        and np.all(ci[1:3, 0] > 0)
    )
    direct = stable and np.all(gain[3:5] >= 8) and np.all(ci[3:5, 0] > 0)
    flags = {
        "stable": stable,
        "useful": useful,
        "direct": direct,
        "candidate": useful and direct,
    }
    for name, v in flags.items():
        if score[name].shape != () or score[name].dtype.kind != "b":
            raise ValueError(f"Expected boolean {name}")
        eq(score[name], v)
    return {
        "reproduced": np.asarray(True),
        "ci": ci,
        **{name: np.asarray(v) for name, v in flags.items()},
    }


def report():
    stages = (9192, 9206, 9223, 9225, 9237, 9238, 9239, 9240)
    return {
        "run": 9241,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in stages],
        "layout": "Novel paired domains, evidence joins, model replay logs, frozen R9225 head checks, opposite-source identities, fixed targets and policy bootstrap decisions.",
    }, validate(
        d.gate.old.prev.read(9192),
        d.gate.old.read(9206),
        d.gate.read(9223),
        d.gate.read(9225),
        *(d.read(n) for n in stages[4:]),
    )


if __name__ == "__main__":
    d.io.save(d.file(9241, "verify"), *report())
