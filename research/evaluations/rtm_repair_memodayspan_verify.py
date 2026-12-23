"""R9212. Independently audit single-span selection and every registered comparison."""

import numpy as np
import rtm_repair_memodayspan_data as d
from rtm_repair_memodaylater_verify import _paired, _read
from rtm_repair_memodayquerysign_normal import _certify
from rtm_repair_memodayspan_museum import ROWS as museum
from rtm_repair_memodayspan_studio import ROWS as studio

eq = np.testing.assert_array_equal
ARMS = (
    "internal",
    "erased",
    "direct16",
    "direct17",
    "pooled",
    "concat",
    "input",
    "late",
)


def _labels(old, bank):
    text = np.asarray(museum + studio)
    if (
        len(museum) != 16
        or len(studio) != 16
        or text.shape != (32, 2, 5)
        or np.any(np.char.strip(text) == "")
        or np.unique(text).size != 320
    ):
        raise ValueError("Expected two new 16-policy bilingual panels")
    if any(set(text.flat) & set(v.flat) for v in old.values() if v.dtype.kind == "U"):
        raise ValueError("Previous panel contained an evaluation string")
    text = text.reshape(64, 5)
    eq(bank["questions"], text[:, 0])
    bits = np.tile([1, 0, 1, 0], (64, 1))
    return _paired(920601, text[:, 1:], bits, bank["reports"])


def _join(bank):
    """Reconstruct the seeded source addresses, then follow both evidence edges."""
    left, right = bank["left"], bank["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Incorrect experience layout")
    rng = np.random.default_rng(920602)
    keys = rng.choice(10**6, size=(32, 2), replace=False)
    rules = rng.integers(2, size=32)
    order = rng.integers(2, size=(2, 32))
    reversal = np.zeros((3, 32), int)
    for start in (0, 16):
        reversal[1, start + rng.choice(16, size=8, replace=False)] = 1
    signs = np.empty((3, 2, 64), int)
    for phase, tenant, slot in np.ndindex(signs.shape):
        policy = slot // 2
        lo, hi = left[tenant, slot]
        eq([lo, hi], keys[policy])
        rows = right[phase, tenant, slot]
        first = order[tenant, policy]
        eq(rows[:, 0], keys[policy, [first, 1 - first]])
        actions = dict(rows)
        expected = rules[policy] ^ tenant ^ reversal[phase, policy]
        eq([actions[lo], actions[hi]], [expected, 1 - expected])
        signs[phase, tenant, slot] = int(actions[hi]) - int(actions[lo])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    return signs


def _capture(panel, signs):
    eq(panel["direction"], signs)
    for name in ("a", "b", "x", "z16", "z17", "h"):
        shape = (64, 4, 1024)
        if name == "h":
            shape = (2, *shape)
        if panel[name].shape != shape or panel[name].dtype != np.float32:
            raise ValueError(f"Invalid capture {name}")
    pos = panel["positions"]
    if (
        pos.shape != (64, 4, 3)
        or pos.dtype.kind not in "iu"
        or np.any(pos < 0)
        or np.any(pos[..., 1:] <= pos[..., :-1])
        or panel["seconds"].shape != (32,)
        or np.any(panel["seconds"] <= 0)
        or not all(np.isfinite(v).all() for v in panel.values())
    ):
        raise ValueError("Invalid A, B or answer positions, timing or states")
    errors, check = panel["errors"], panel["check"]
    if (
        errors.shape != (32,)
        or check.shape != (2, 2)
        or np.any(errors < 0)
        or np.any(check < 0)
    ):
        raise ValueError("Missing replay diagnostics")
    return (
        errors.max() <= 1e-4 and check[:, 0].max() <= 1e-4 and np.all(check[:, 1] == 0)
    )


def _features(panel):
    """Reconstruct both choices without consulting the selected predictions."""
    x, z = (panel[name].astype(float) for name in ("x", "z17"))
    spans = tuple(panel[name].astype(float) for name in ("a", "b"))

    def norm(value):
        result = np.sqrt(np.einsum("...d,...d->...", value, value))
        if np.any(result <= 0):
            raise ValueError("Zero span or query norm")
        return result[..., None]

    scale = 2 * norm(x)
    shifts = [r / norm(r) * scale for r in spans]
    yield "internal", True, panel["h"]
    for depth in (16, 17):
        yield f"direct{depth}", False, (panel[f"z{depth}"],) * 2
    yield "pooled", True, spans
    yield "concat", True, [np.concatenate([x, r], axis=2) for r in spans]
    yield "input", True, [x + delta for delta in shifts]
    yield "late", True, [z + delta for delta in shifts]


def _heads(train, heads, labels):
    eq(np.sort(labels.astype(int) @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    for key, shared, states in _features(train):
        for lang in (0, 1):
            x = [v[lang::2].astype(float).reshape(128, -1) for v in states]
            y = (2.0 * labels[lang::2] - 1).reshape(128, 2).T
            if shared:
                _certify(heads, key, lang, np.vstack(x), y.ravel(), mass=0.5)
            else:
                for j, suffix in enumerate("AB"):
                    _certify(heads, key + suffix, lang, x[j], y[j], mass=1)


def _decisions(raw, signs, heads, policy):
    eq(policy["direction"], signs)
    off = _read(heads, "internal", raw["z17"])
    arms = {"erased": (off, off)}
    for key, shared, states in _features(raw):
        arms[key] = [
            _read(heads, key if shared else key + suffix, x)
            for suffix, x in zip("AB", states, strict=True)
        ]
    values = np.stack([arms[k] for k in ARMS])
    reference = np.where(
        signs[:, None, :, :, None] > 0,
        values[None, :, 0, None],
        values[None, :, 1, None],
    )
    np.testing.assert_allclose(
        policy["scores"], reference, atol=1e-9, rtol=0, equal_nan=False
    )
    eq(policy["pred"], policy["scores"] > 0)
    eq(policy["pred"], reference > 0)
    return reference > 0


def _bounds(correct):
    # Resample whole policies. For 4096 draws the endpoints are at ranks
    # 102.375 and 3992.625 under linear quantile interpolation.
    counts = correct[0].reshape(8, 2, 32, 8).sum(axis=(1, 3))
    draw = np.random.default_rng(921101).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(r, minlength=32) for r in draw])
    ordered = np.sort((counts[0] - counts) @ weights.T, axis=1)
    return np.column_stack(
        [
            (5 * ordered[:, 102] + 3 * ordered[:, 103]) / 8,
            (3 * ordered[:, 3992] + 5 * ordered[:, 3993]) / 8,
        ]
    )


def validate(old, bank, train, heads, raw, policy, score):
    labels = _labels(old, bank)
    signs = _join(bank)
    train_ok = _capture(train, signs)
    test_ok = _capture(raw, signs)
    _heads(train, heads, old["labels"])
    pred = _decisions(raw, signs, heads, policy)
    general = raw["general"]
    if general.shape != (24, 3) or np.any(general < 0):
        raise ValueError("Invalid no-memory probe log")
    stable = (
        train_ok
        and test_ok
        and np.all(general[:, 0] == 0)
        and np.array_equal(general[:, 1], general[:, 2])
        and np.array_equal(policy["scores"][0], policy["scores"][2])
    )
    # Both tenants retain their original targets during the intervention.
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
    for name, count in (
        ("hits", hits),
        ("both", both),
        ("different", different),
        ("agree", agree),
        ("conflict", net),
    ):
        eq(score[name], count)
    ci = _bounds(correct)
    np.testing.assert_allclose(score["ci"], ci, atol=1e-10, rtol=0, equal_nan=False)
    gain = hits[0, 0] - hits[0]
    useful = (
        stable
        and both[0, 0] >= 80
        and different[0, 0] >= 64
        and gain[1] >= 24
        and ci[1, 0] > 0
        and agree[0, 0] >= agree[0, 1] - 4
    )
    unique = useful and np.all(gain[2:] >= 8) and np.all(ci[2:, 0] > 0)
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
    stages = tuple(range(9206, 9212))
    return {
        "run": 9212,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9192, *stages)],
        "layout": "Fresh report pairings, evidence links, saved replay diagnostics, language-specific ridge equations, eight score paths, fixed truth during damage, policy intervals and adoption gates.",
    }, validate(d.prev.read(9192), *(d.read(n) for n in stages))


if __name__ == "__main__":
    d.io.save(d.file(9212, "verify"), *report())
