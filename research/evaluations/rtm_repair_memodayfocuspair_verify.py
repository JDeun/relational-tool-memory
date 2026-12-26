"""R9273. Audit the two-question panel, source routing and paired context outcomes."""

import numpy as np
import rtm_repair_memodayfocuspair_data as d
from rtm_repair_memodaydemandcost_verify import _percentile
from rtm_repair_memodayfocuspair_panel import validate
from rtm_repair_memodaylater_verify import _read
from rtm_repair_memodayquerysign_normal import _certify

eq = np.testing.assert_array_equal
ARMS = (
    "shared",
    "off",
    "reverse",
    "residual",
    "value",
    "questionSwap",
    "direct",
    "post",
    "concat",
    "postConcat",
)


def _capture(raw, index, signs, width=1024):
    eq(raw["direction"], signs)
    for key in ("x", "z", "h", "off"):
        size = (64, 4, width) if key == "off" else (2, 64, 4, width)
        if raw[key].shape != size or raw[key].dtype != np.float32:
            raise ValueError(f"Unexpected state {key}")
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Nonfinite state or diagnostic")
    positions = raw["positions"]
    if (
        positions.shape != (64, 4)
        or positions.dtype != np.int64
        or (positions <= 0).any()
    ):
        raise ValueError("Invalid answer positions")

    # Each question and report occurs twice on the square. Paired edges
    # can change the shared gate but must reuse exactly the same x and z.
    ids = index.reshape(64, 8)
    eq(np.sort(ids, axis=1), np.tile(np.arange(4).repeat(2), (64, 1)))
    order = np.argsort(ids, axis=1)
    for key in ("x", "z"):
        unique = raw[key].transpose(1, 2, 0, 3).reshape(64, 8, width)
        row = np.arange(64)[:, None]
        eq(unique[row, order[:, ::2]], unique[row, order[:, 1::2]])

    errors, check = raw["errors"], raw["check"]
    if (
        errors.shape != (16, 2)
        or check.shape != (2, 2)
        or (errors < 0).any()
        or (check < 0).any()
    ):
        raise ValueError("Invalid replay or model-entry diagnostics")
    return (
        (errors <= 1e-4).all()
        and (check[:, 0] <= 1e-4).all()
        and (check[:, 1] == 0).all()
    )


def _features(raw):
    yield "shared", raw["h"].astype(float)
    for key, single, joint in (("x", "direct", "concat"), ("z", "post", "postConcat")):
        states = raw[key].astype(float)
        yield single, states
        shared = np.broadcast_to(states.mean(0), states.shape)
        yield joint, np.concatenate((states, shared), axis=-1)


def _heads(train, labels, heads):
    for key, states in _features(train):
        for lang in (0, 1):
            x = states[:, lang::2].reshape(256, -1)
            y = 2.0 * labels[lang::2].transpose(2, 0, 1).ravel() - 1
            _certify(heads, key, lang, x, y, mass=0.5)


def _decisions(raw, heads, signs, policy):
    eq(d.ARMS, ARMS)
    eq(policy["direction"], signs)

    def read(key, states):
        return np.stack([_read(heads, key, s) for s in states])

    values = {key: read(key, states) for key, states in _features(raw)}
    x = raw["x"].astype(float)
    mid = x.mean(0)
    off = raw["off"].astype(float)
    values["off"] = read("shared", (off, off))
    values["residual"] = read("shared", off + x - mid)
    values["value"] = read("shared", raw["h"].astype(float) - x + mid)
    values["reverse"] = values["shared"][::-1]
    values["questionSwap"] = values["shared"][:, np.arange(64) ^ 2]
    branches = np.stack([values[key] for key in ARMS])
    expected = np.where(
        signs[:, None, :, :, None] > 0,
        branches[None, :, 0, None],
        branches[None, :, 1, None],
    )
    scores, pred = policy["scores"], policy["pred"]
    if (
        scores.shape != expected.shape
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
        or pred.shape != expected.shape
        or pred.dtype != np.int8
    ):
        raise ValueError("Invalid reader scores or decisions")
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-9, equal_nan=False)
    eq(pred, expected > 0)
    eq(pred, scores > 0)
    eq(scores[:, 1, 0], scores[:, 1, 1])
    eq(scores[:, 2], scores[:, 0, ::-1])
    eq(scores[:, 5], scores[:, 0][:, :, np.arange(64) ^ 2])
    return expected > 0


def _metrics(pred, labels, signs, seed=927201):
    # Use clean targets even when the evidence has been corrupted.
    use_b = (signs[0] < 0).astype(int)
    truth = labels[np.arange(64)[None, :, None], np.arange(4), use_b[..., None]]
    conflict = truth[0] != truth[1]
    eq(conflict, ~conflict[np.arange(64) ^ 2])
    pair = (pred == truth).sum(2)
    hits = pair.sum((-2, -1))
    agree = pair[..., ~conflict].sum(-1)
    net = pair[..., conflict].sum(-1)
    both = ((pair == 2) & conflict).sum((-2, -1))
    different = ((pred[:, :, 0] != pred[:, :, 1]) & conflict).sum((-2, -1))
    # Every edge is a conflict for exactly one question. Count it once,
    # in that question's slot, when all four responses are correct.
    complete = (pair == 2) & (pair[:, :, np.arange(64) ^ 2] == 2)
    joint = complete[..., conflict].sum(-1)
    eq(joint, (pair.reshape(3, pred.shape[1], 16, 2, 2, 4) == 2).all(3).sum((2, 3, 4)))
    eq(net, 128 + 2 * both - different)
    eq(net[:, 0] + net[:, 2], 256)
    eq(agree[:, 0], agree[:, 2])
    counts = pair[0].reshape(pred.shape[1], 16, -1).sum(2)
    draws = np.random.default_rng(seed).integers(16, size=(4096, 16))
    freq = np.stack([np.bincount(row, minlength=16) for row in draws])
    ordered = np.sort(freq @ (counts[0] - counts).T, axis=0)
    ci = np.column_stack([_percentile(ordered, q) for q in (1, 39)])
    return {
        "hits": hits,
        "agree": agree,
        "conflict": net,
        "both": both,
        "different": different,
        "joint": joint,
        "ci": ci,
    }


def check(old, bank, train, heads, raw, policy, score, *, width=1024):
    train_labels, test_labels, signs = validate(old, bank)
    train_ok = _capture(train, bank["train_index"], signs, width)
    test_ok = _capture(raw, bank["index"], signs, width)
    _heads(train, train_labels, heads)
    pred = _decisions(raw, heads, signs, policy)
    general = raw["general"]
    if general.shape != (24, 3) or (general < 0).any():
        raise ValueError("Invalid general-probe diagnostics")
    stable = (
        train_ok
        and test_ok
        and (general[:, 0] == 0).all()
        and np.array_equal(general[:, 1], general[:, 2])
        and np.array_equal(policy["scores"][0], policy["scores"][2])
    )
    expected = _metrics(pred, test_labels, signs)
    gain = expected["hits"][0, 0] - expected["hits"][0]
    low = expected["ci"][:, 0]
    useful = (
        stable
        and expected["both"][0, 0] >= 80
        and expected["different"][0, 0] >= 64
        and expected["agree"][0, 0] >= expected["agree"][0, 1] - 4
        and gain[1] >= 24
        and gain[2] >= 8
        and (low[1:3] > 0).all()
    )
    direct = stable and (gain[6:] >= 8).all() and (low[6:] > 0).all()
    focused = stable and expected["joint"][0, 0] >= 64 and gain[5] >= 24 and low[5] > 0
    flags = {
        "stable": stable,
        "useful": useful,
        "direct": direct,
        "focused": focused,
        "candidate": useful and direct and focused,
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
        **{k: np.asarray(v) for k, v in flags.items()},
    }


def report():
    stages = (9192, *range(9267, 9273))
    return {
        "run": 9273,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in stages],
        "layout": "Rebuilt two-question evidence and labels, checked repeated input states, replay logs, ridge normal equations and every control. Verified joint outcomes and paired intervals over 16 contexts.",
    }, check(d.old.read(9192), *(d.read(k) for k in stages[1:]))


if __name__ == "__main__":
    d.io.save(d.file(9273, "verify"), *report())
