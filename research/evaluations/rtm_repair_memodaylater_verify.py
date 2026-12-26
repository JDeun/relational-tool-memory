"""R9198. Audit source selection before the question and the two-tenant results."""

import numpy as np
import rtm_repair_memodaylater_data as d
from rtm_repair_memodaylater_first import ROWS as first
from rtm_repair_memodaylater_second import ROWS as second
from rtm_repair_memodayquerysign_normal import _certify

eq = np.testing.assert_array_equal


def _paired(seed, texts, truth, observed):
    rng = np.random.default_rng(seed)
    indices = []
    for row in truth:
        pos = rng.permutation(np.flatnonzero(row == 1))
        neg = rng.permutation(np.flatnonzero(row == 0))
        a, b = pos
        c, e = neg
        ring = np.array([(a, b), (b, c), (c, e), (e, a)])
        indices.append(ring[rng.permutation(4)])
    rows = np.arange(64)[:, None, None]
    eq(observed, texts[rows, indices])
    targets = truth[rows, indices].astype(int)
    eq(np.sort(targets @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    return targets


def _labels(bank):
    old = d.prev.read(9155)
    eq(bank["train_questions"], old["train_questions"])
    eq(
        bank["labels"],
        _paired(919201, old["train_reports"], old["labels"], bank["train_reports"]),
    )
    words = np.asarray(first + second).reshape(64, 8)
    if np.unique(words).size != 512 or np.any(np.char.strip(words) == ""):
        raise ValueError("Expected unique, nonempty question and report strings")
    for previous in (old, d.former.read(9178)):
        if any(
            set(words.flat) & set(v.flat)
            for v in previous.values()
            if v.dtype.kind == "U"
        ):
            raise ValueError("An evaluation sentence already appeared in a prior panel")
    eq(bank["questions"], words[:, 1])
    truth = np.tile([1, 0, 1, 0], (64, 1))
    return _paired(919202, words[:, 2:6], truth, bank["reports"])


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
    rng = np.random.default_rng(919203)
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


def _capture(panel, signs):
    eq(panel["direction"], signs)
    for name in ("a", "b", "z17", "z18", "z20", "h18", "h20"):
        state = panel[name]
        shape = (64, 4, 1024)
        if name.startswith("h"):
            shape = (2, *shape)
        if (
            state.shape != shape
            or state.dtype != np.float32
            or not np.isfinite(state).all()
        ):
            raise ValueError(f"Invalid state {name}")
    pos = panel["positions"]
    if (
        pos.shape != (64, 4, 4)
        or pos.dtype.kind not in "iu"
        or np.any(pos < 0)
        or np.any(pos[..., 1:] <= pos[..., :-1])
        or panel["seconds"].shape != (32,)
        or np.any(panel["seconds"] <= 0)
        or not all(np.isfinite(a).all() for a in panel.values())
    ):
        raise ValueError(
            "Invalid report, marker, answer positions or capture diagnostics"
        )
    for name, shape in (("errors", (32, 2, 3)), ("check", (2, 3))):
        if panel[name].shape != shape or np.any(panel[name] < 0):
            raise ValueError("Invalid write or replay errors")
    return max(panel["errors"].max(), panel["check"].max()) <= 1e-4


def _features(panel):
    a, b, z = (panel[name].astype(float) for name in ("a", "b", "z20"))
    delta = (a - b) / 2
    joint = np.concatenate((a, b, z), axis=-1)
    # Each row specifies both source features and whether the head is shared.
    yield "internal20", True, panel["h20"]
    yield "internal18", True, panel["h18"]
    for depth in (17, 18, 20):
        base = panel[f"z{depth}"]
        yield f"direct{depth}", False, (base, base)
    yield (
        "selected",
        True,
        (np.concatenate((z, a), axis=-1), np.concatenate((z, b), axis=-1)),
    )
    yield "joint", False, (joint, joint)
    yield "late", True, (z + delta, z - delta)


def _heads(heads, train, labels):
    for key, shared, branches in _features(train):
        for lang in range(2):
            y = (2.0 * labels[lang::2] - 1).reshape(-1, 2).T
            x = [v[lang::2].reshape(128, -1).astype(float) for v in branches]
            if shared:
                _certify(heads, key, lang, np.vstack(x), y.ravel(), mass=0.5)
            else:
                for k, name in enumerate(("A", "B")):
                    _certify(heads, key + name, lang, x[k], y[k], mass=1.0)


def _read(heads, key, states):
    # Fold the standardization into the affine coefficients.
    w = heads[key + "_w"] / heads[key + "_sd"]
    bias = heads[key + "_bias"] - (heads[key + "_loc"] * w).sum(-1)
    lang = np.arange(len(states)) % 2
    return np.einsum("ntd,nd->nt", states.astype(float), w[lang]) + bias[lang, None]


def _paths(raw, heads, policy, signs):
    eq(policy["direction"], signs)
    erased = _read(heads, "internal20", raw["z20"])
    arms = {"erased": np.stack((erased, erased))}
    for name, shared, states in _features(raw):
        arms[name] = np.stack(
            [
                _read(heads, name if shared else name + source, x)
                for x, source in zip(states, ("A", "B"), strict=True)
            ]
        )
    values = np.stack([arms[k] for k in d.ARMS])
    scores = np.where(
        signs[:, None, :, :, None] > 0,
        values[None, :, 0, None],
        values[None, :, 1, None],
    )
    np.testing.assert_allclose(
        policy["scores"], scores, rtol=0, atol=1e-9, equal_nan=False
    )
    eq(policy["pred"], scores > 0)
    eq(policy["pred"], policy["scores"] > 0)
    if raw["split"].shape != (4, 3, 1024):
        raise ValueError("Expected the A, B and erased states from four cache probes")
    split = _read(heads, "internal20", raw["split"])
    np.testing.assert_allclose(
        policy["splitScores"], split, rtol=0, atol=1e-9, equal_nan=False
    )
    eq(policy["splitScores"] > 0, split > 0)
    slots = np.array([0, 1, 32, 33])
    batched = np.column_stack((arms["internal20"][:, slots, 0].T, erased[slots, 0]))
    return np.array_equal(split > 0, batched > 0)


def _ci(correct):
    # Keep both languages and institutions together for each resampled policy.
    by_policy = correct[0].reshape(9, 2, 32, 8).sum((1, 3))
    draw = np.random.default_rng(919705).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(r, minlength=32) for r in draw])
    deltas = np.sort((by_policy[0] - by_policy) @ weights.T, axis=1)
    bounds = []
    for q in (1, 39):
        k, r = divmod(q * (len(draw) - 1), 40)
        bounds.append(((40 - r) * deltas[:, k] + r * deltas[:, k + 1]) / 40)
    return np.column_stack(bounds)


def validate(bank, train, heads, raw, policy, score):
    labels = _labels(bank)
    signs = _join(bank)
    train_ok = _capture(train, signs)
    test_ok = _capture(raw, signs)
    _heads(heads, train, bank["labels"])
    split_ok = _paths(raw, heads, policy, signs)
    general, cache = raw["general"], raw["cache"]
    if cache.shape != (4, 6) or np.any(cache < 0) or general.shape != (24, 3):
        raise ValueError("Invalid cache or general-probe log")
    stable = (
        train_ok
        and test_ok
        and split_ok
        and np.all(cache[:, 0] == 0)
        and np.all(cache[:, 1:4] > 0)
        and np.all(cache[:, 4:] <= 1e-4)
        and np.all(general[:, 0] == 0)
        and np.array_equal(general[:, 1], general[:, 2])
        and np.array_equal(policy["scores"][0], policy["scores"][2])
    )
    # The corrupted memory changes responses only. Truth retains the clean
    # institution-to-source assignment throughout all three phases.
    target = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    pred = policy["pred"]
    correct = pred == target
    conflict = labels[..., 0] != labels[..., 1]
    pair = correct.sum(axis=2)
    hits = pair.sum(axis=(-1, -2))
    both = ((pair == 2) & conflict).sum(axis=(-1, -2))
    different = ((pred[:, :, 0] != pred[:, :, 1]) & conflict).sum(axis=(-1, -2))
    agree = pair[..., ~conflict].sum(-1)
    net = pair[..., conflict].sum(-1)
    eq(net, 2 * both + 128 - different)
    ci = _ci(correct)
    for key, value in (
        ("hits", hits),
        ("both", both),
        ("agree", agree),
        ("conflict", net),
        ("different", different),
    ):
        eq(score[key], value)
    np.testing.assert_allclose(score["ci"], ci, rtol=0, atol=1e-10, equal_nan=False)
    gain = hits[0, 0] - hits[0]
    useful = (
        stable
        and both[0, 0] >= 80
        and different[0, 0] >= 64
        and gain[1] >= 24
        and ci[1, 0] > 0
        and agree[0, 0] >= agree[0, 1] - 4
    )
    unique = useful and np.all(gain[3:] >= 8) and np.all(ci[3:, 0] > 0)
    flags = {"stable": stable, "useful": useful, "unique": unique}
    for key, value in flags.items():
        if score[key].shape != () or score[key].dtype.kind != "b":
            raise ValueError(f"Expected scalar boolean {key}")
        eq(score[key], value)
    return {
        "reproduced": np.asarray(True),
        "ci": ci,
        **{k: np.asarray(v) for k, v in flags.items()},
    }


def report():
    stages = tuple(range(9192, 9198))
    return {
        "run": 9198,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9155, 9178, *stages)],
        "layout": "Paired reports from both seeds, experience joins, primal reader equations, all nine score paths, four split probes, cache swaps and restoration, paired intervals and adoption gates.",
    }, validate(*(d.read(n) for n in stages))


if __name__ == "__main__":
    d.io.save(d.file(9198, "verify"), *report())
