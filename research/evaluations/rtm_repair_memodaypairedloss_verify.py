"""R9148. Reconstruct fitted readers, memory joins, interventions and paired tests."""

import numpy as np
import rtm_repair_memodaypairedloss_data as data
import rtm_repair_memodaypairedloss_normal as normal
import rtm_repair_memodayreflect_data as old
from rtm_repair_memodaypairedloss_first import ROWS as first
from rtm_repair_memodaypairedloss_second import ROWS as second

eq = np.testing.assert_array_equal


def _bank(fit):
    bank = np.asarray(first + second).reshape(64, 8)
    if np.unique(bank).size != bank.size or np.any(np.char.strip(bank) == ""):
        raise ValueError("Expected distinct held-out texts")
    rng = np.random.default_rng(914401)
    which = np.stack([rng.permutation(4) for _ in bank])
    eq(fit["memory"], bank[:, 0])
    eq(fit["questions"], bank[:, 1])
    eq(fit["refs"], bank[:, 6:])
    eq(fit["reports"], bank[np.arange(64)[:, None], 2 + which])
    return np.isin(which, (0, 2))


def _directions(fit):
    if (
        fit["left"].shape != (2, 64, 2)
        or fit["right"].shape != (3, 2, 64, 2, 2)
        or any(fit[key].dtype.kind not in "iu" for key in ("left", "right"))
    ):
        raise ValueError("Malformed experience tables")
    rng = np.random.default_rng(914402)
    codes = rng.choice(10**6, size=(32, 2), replace=False)
    rule = rng.integers(2, size=32)
    swap = rng.integers(2, size=(2, 32))
    damaged = set()
    for start in (0, 16):
        damaged.update(start + rng.choice(16, size=8, replace=False))
    signs = np.empty((3, 2, 64), int)
    for stage, tenant, slot in np.ndindex(signs.shape):
        i = slot // 2
        left = fit["left"][tenant, slot]
        right = fit["right"][stage, tenant, slot]
        eq(left, codes[i])
        eq(right[:, 0], codes[i, [swap[tenant, i], 1 - swap[tenant, i]]])
        # Join on the stored code, independent of the two rows' physical order.
        pairs = dict(right)
        actions = [pairs[code] for code in left]
        flip = rule[i] ^ tenant ^ int(stage == 1 and i in damaged)
        eq(actions, [flip, 1 - flip])
        signs[stage, tenant, slot] = int(actions[1]) - int(actions[0])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    return signs


def _read(x, fit, name):
    loc, sd, w, b = (fit[f"{name}_{k}"] for k in ("loc", "sd", "w", "bias"))
    out = np.empty(x.shape[:2])
    for lang in (0, 1):
        z = (x[lang::2].astype(float) - loc[lang]) / sd[lang]
        out[lang::2] = z @ w[lang] + b[lang]
    return out


def _intervention(train, original, fit, raw, policy, signs):
    eq(raw["direction"], signs)
    eq(policy["direction"], signs)
    for field in ("loc", "sd", "w", "bias"):
        eq(fit["axis_" + field], train["axis_" + field])
    err = raw["error"]
    if (
        err.shape != (32, 2, 3)
        or not np.isfinite(err).all()
        or np.any(err < 0)
        or np.any(err[..., :2] > 1e-3)
        or err[..., 2].any()
        or raw["check"].any()
        or train["fullError"].any()
        or not np.all(np.abs(train["oldError"]) <= 1e-4)
    ):
        raise ValueError("Layer replay or reflection check failed")
    x, y = raw["x16"], raw["y17"]
    shape = (64, 4, fit["axis_w"].shape[1])
    for key in ("x16", "y17", "changed", "signed"):
        expected = shape if key in ("x16", "y17") else (2, *shape)
        if raw[key].shape != expected or not np.isfinite(raw[key]).all():
            raise ValueError(f"Invalid block states in {key}")
    primary = _read(x, fit, "axis")
    w = fit["axis_w"]
    axis = fit["axis_sd"] * w / np.sum(w**2, axis=1, keepdims=True)
    axis = axis[np.arange(64) % 2, None]
    delta = -2 * primary[..., None] * axis
    close = np.testing.assert_allclose
    for t in (0, 1):
        sign = signs[0, t, :, None]
        moved = raw["changed"][t]
        expected = np.where(sign[..., None] > 0, x, x + delta.astype(np.float32))
        close(moved, expected, atol=1e-6, rtol=1e-6)
        f = _read(moved, fit, "axis")
        close(f, sign * primary, atol=1e-3, rtol=0)
        reverse = (sign - 1)[..., None] * f[..., None] * axis
        close(moved + reverse.astype(np.float32), x, atol=1e-3, rtol=0)

    # The two tenants provide opposite signs for exactly the same input.
    pos = (signs[0, 0] < 0).astype(int)
    eq(raw["signed"][pos, np.arange(64)], y)
    minus = raw["signed"][1 - pos, np.arange(64)]
    post = y + delta
    positive = _read(y, fit, "internal")
    negative = _read(minus, fit, "internal")
    late_plus = _read(y, fit, "bypass")
    late_minus = _read(post, fit, "bypass")
    shared = _read(post, fit, "internal")
    first_block = _read(x, fit, "f16")
    last_block = _read(y, fit, "f17")
    combined = _read(np.concatenate([x, y], axis=-1), fit, "joint")
    old_plus = _read(y, original, "internal")
    old_minus = _read(minus, original, "internal")
    scores = policy["scores"]
    if scores.shape != (3, 10, 2, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid policy scores")
    eq(policy["pred"], scores > 0)
    for stage, tenant in np.ndindex(3, 2):
        s = signs[stage, tenant, :, None]
        expected = np.stack(
            [
                np.where(s > 0, positive, negative),
                positive,
                np.where(s > 0, late_plus, late_minus),
                np.where(s > 0, positive, shared),
                s * positive,
                s * primary,
                s * first_block,
                s * last_block,
                s * combined,
                np.where(s > 0, old_plus, old_minus),
            ]
        )
        close(scores[stage, :, tenant], expected, atol=1e-9, rtol=0)
        eq(policy["pred"][stage, :, tenant], expected > 0)


def _interval(values, weights):
    samples = np.sort(values @ weights.T, axis=-1)
    ends = []
    for q in (1, 39):
        i, r = divmod(q * (len(weights) - 1), 40)
        ends.append(((40 - r) * samples[..., i] + r * samples[..., i + 1]) / 40)
    return np.stack(ends, axis=-1)


def _statistics(labels, signs, policy, general, score):
    # Judge every phase against the original rules, including the damaged phase.
    target = (signs[0, :, :, None] > 0) == labels
    answers = policy["pred"]
    pair = (answers == target).sum(axis=2)
    hits = pair.sum(axis=(-1, -2))
    both = (pair == 2).sum(axis=(-1, -2))
    wrong = (pair == 0).sum(axis=(-1, -2))
    same = (answers[:, :, 0] == answers[:, :, 1]).sum(axis=(-1, -2))
    eq(same + both + wrong, 256)
    eq(hits, 2 * both + same)
    for name, values in (
        ("hits", hits),
        ("both", both),
        ("wrong", wrong),
        ("same", same),
    ):
        eq(score[name], values)

    # Each multiplicity applies to both languages, tenants, and all ten paths.
    draws = np.random.default_rng(914705).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    blocks = pair.reshape(3, 10, 32, 8)
    count = blocks.sum(-1)
    perfect = (blocks == 2).sum(-1)
    ci = _interval(count[:, :1] - count, weights)
    both_ci = _interval(perfect[:, 0] - perfect[:, 9], weights)
    eq(score["ci"], ci)
    eq(score["both_ci"], both_ci)
    stable = (
        general.shape == (24, 4)
        and np.isfinite(general).all()
        and not general[:, :2].any()
        and np.array_equal(general[:, 2], general[:, 3])
    )
    restored = np.array_equal(policy["scores"][0], policy["scores"][2])
    gain = hits[0, 0] - hits[0]
    useful = (
        stable and restored and gain[7] >= -4 and gain[1] >= 80 and both[0, 0] >= 192
    )
    unique = (
        stable and restored and np.all(gain[1:9] >= 8) and np.all(ci[0, 1:9, 0] > 0)
    )
    improved = (
        same[0, 9] - same[0, 0] >= 8
        and both[0, 0] - both[0, 9] >= 4
        and both_ci[0, 0] > 0
        and gain[9] >= -4
    )
    flags = {
        "general": stable,
        "restored": restored,
        "useful": useful,
        "unique": unique,
        "improved": improved,
    }
    for key, expected in flags.items():
        value = np.asarray(score[key])
        if value.shape != () or value.dtype.kind != "b":
            raise ValueError(f"Expected scalar boolean for {key}")
        eq(value, expected)
    return {key: np.asarray(value) for key, value in flags.items()}


def validate(obs, train, original, fit, raw, policy, score):
    normal.check(obs, train, original, fit)
    labels = _bank(fit)
    signs = _directions(fit)
    _intervention(train, original, fit, raw, policy, signs)
    flags = _statistics(labels, signs, policy, raw["general"], score)
    return flags | {"reproduced": np.array(True)}


def report():
    sources = (9117, 9118, 9119, 9144, 9145, 9146, 9147)
    return {
        "run": 9148,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in sources],
        "layout": "Independent checks of both training objectives, held-out texts, "
        "two-hop evidence, interventions, controls, general inputs and paired intervals.",
    }, validate(
        *(old.read(n) for n in sources[:3]), *(data.read(n) for n in sources[3:])
    )


if __name__ == "__main__":
    data.io.save(data.file(9148, "verify"), *report())
