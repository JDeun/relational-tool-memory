"""R6913. Freeze single-display actions and verify physical corrections."""

import numpy as np
import rtm_repair_dispatch_policy as older
import rtm_repair_slotread_data as src
import rtm_repair_slotread_layer as layer

io, PINS = src.io, src.PINS
DEST = src.file(6913, "policy")


def vote(v):
    return (v > 1e-12).astype(np.int8) - (v < -1e-12).astype(np.int8)


def decode(h, params):
    center, scale, w = params
    x = (h.astype(float) - center) / scale
    d = np.array([-1.0, 1.0])
    a, b = np.split(w[:-1], 2)
    return (x @ a) + d * ((x @ b) + w[-1])


def canonical(score, size=48):
    if score.shape != (size, 2, 2) or not np.isfinite(score).all():
        raise ValueError("Need two displays and both conflict signs")
    both = np.stack([score[:, 0], score[:, 1, ::-1]])
    return np.concatenate([-np.ones((2, size, 1)), both, np.ones((2, size, 1))], axis=2)


def physical(data, run, inside):
    mem, good, wrong = layer.exercise(data["flip"])
    state = run["physicalState"]
    score = run["physicalScore"]
    if (
        score.shape != (3, 48)
        or state.shape != (3, 48, 2)
        or not np.isfinite(score).all()
    ):
        raise ValueError("Missing live correction")
    np.testing.assert_array_equal(mem.strong.numpy(), run["physicalStrong"])
    for i, edit in enumerate((good, wrong, good)):
        mem.replace(36, edit)
        np.testing.assert_array_equal(state[i], mem().numpy())
    idx = 2 * (state[..., 0] > 0) + (state[..., 1] > 0)
    table = inside[0, np.arange(48), idx]
    restored = np.max(abs(score[2] - score[0]))
    mismatch = np.sum(vote(score[2]) != vote(score[0]))
    ordinary = np.max(run["ordinaryError"])
    ordinary_diff = np.sum(run["ordinaryFirst"] != run["ordinaryLast"])
    if run["ordinaryError"].shape != (6,):
        raise ValueError("Incomplete bypass")
    # The live replay and table calls use different batch groupings.
    return np.array(
        [
            restored,
            mismatch,
            ordinary,
            ordinary_diff,
            np.max(abs(table - score)),
            np.sum(vote(score) != vote(table)),
            np.sum(vote(score[1]) != vote(score[0])),
            np.sum(idx[0] != idx[1]),
        ]
    )


def build(data, run):
    clean = np.repeat(run["direct"][:, :, None, :], 2, axis=2)
    for k in ("inside", "direct", "literal"):
        h = clean if k == "direct" else run[k]
        fit = layer.fit(h[:48], data["train"])
        par = tuple(run[k + n] for n in ("Center", "Scale", "Weight"))
        for p, q in zip(fit, par, strict=True):
            np.testing.assert_allclose(p, q, atol=1e-8, rtol=1e-8)
    scores = apply_frozen(data, run, run, 48, 48)
    return scores, physical(data, run, scores[0, :, 0])


def apply_frozen(data, run, weights, start, size):
    """Replay the current heads using one query and one display at a time."""
    scores = []
    clean = np.repeat(run["direct"][:, :, None, :], 2, axis=2)
    for k in ("inside", "direct", "literal"):
        h = clean if k == "direct" else run[k]
        par = tuple(weights[k + n] for n in ("Center", "Scale", "Weight"))
        value = decode(h[start:], par)
        np.testing.assert_allclose(value, run[k + "Score"], rtol=0, atol=1e-9)
        scores.append(canonical(run[k + "Score"], size))
        if k == "inside":
            saved = par
    # Physical write removed, same trained head. No evidence removes all
    # sign features, including the common-state shortcut.
    remove = canonical(decode(clean[start:], saved), size)
    center, scale, w = saved
    blind = ((run["direct"][start:].astype(float) - center) / scale) @ w[: len(center)]
    off = np.broadcast_to(blind.T[..., None], remove.shape)
    z = run["routeLogits"].astype(float)
    q = (z[..., 0] - z[..., 1]).T * np.array([1, -1])[:, None]
    route = np.stack([older.route(r) for r in q])
    lex = older.lexical(data["route"][:, 0])
    swap = scores[0][..., older.SWAP]
    raw = []
    for s in (0, 1):
        strong = np.broadcast_to(src.SIGNS[:, s], remove.shape)
        matched = np.where(abs(lex[:, None]) <= 1e-12, strong, older.route(lex))
        raw.append(
            np.stack(
                [*scores, remove, route, matched, strong, off, swap, np.zeros_like(off)]
            )
        )
    return np.stack(raw, axis=2)


def report():
    data = io.load(src.DEST, PINS[6910])
    panels = [
        build(data, io.load(src.file(n, m), PINS[n]))
        for n, m in enumerate(src.MODELS, 6911)
    ]
    scores, checks = (np.stack(x) for x in zip(*panels, strict=True))
    if not np.isfinite(scores).all() or scores.shape != (2, 10, 2, 2, 48, 4):
        raise ValueError("Invalid policy")
    passed = (checks[:, [0, 2]].max(-1) <= 0.002) & (checks[:, [1, 3]].sum(-1) == 0)
    return {
        "run": 6913,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6910, 6911, 6912)],
        "methods": src.METHODS,
        "layout": "Single display choice by model, method, order, strong side, ticket and state in canonical order. Oracle unfilled. Checks: restored score error, changed restored choices, ordinary error, ordinary differences, table replay error, table choice differences, changed choices on damage, changed states on damage.",
    }, {"score": scores, "choice": vote(scores), "checks": checks, "passed": passed}


if __name__ == "__main__":
    io.save(DEST, *report())
