"""R6916. Condition the final decision on both request and relation uncertainty."""

import numpy as np
import rtm_repair_dispatch_data as old
import rtm_repair_dispatch_policy as text
import rtm_repair_dispatch_score as grade
import rtm_repair_slotread_data as d
import rtm_repair_slotread_policy as last

io, PINS = d.io, d.PINS
REG = "48adb27d521b5b43894f9c1d233adbb8e92e42cf"
METHODS = ("inside", "direct", "literal", "lexical")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-slottrust-{label}.json"


DEST = file(6916, "policy")


def folded(hidden, side, pairs):
    """Hold out an entire training edge. Directions precede this calibration."""
    if hidden.shape[:3] != (48, 2, 2) or pairs.shape != (48, 2) or side.shape != (48,):
        raise ValueError("Unexpected calibration inputs")
    result = np.zeros((48, 2, 2))
    held = np.zeros(48, dtype=int)
    edges = np.unique(pairs, axis=0)
    if len(edges) != 6:
        raise ValueError("Expected a six-edge ring")
    for edge in edges:
        mask = (pairs == edge).all(1)
        if mask.sum() != 8:
            raise ValueError("Unbalanced holdout")
        h = hidden[~mask].reshape(160, -1).astype(float)
        center = h.mean(0)
        scale = np.linalg.norm(h - center) / np.sqrt(len(h))
        if not scale > 0:
            raise ValueError("Degenerate calibration")
        x = (h - center) / scale
        a = np.tile([-1.0, 1.0], 80)[:, None]
        z = np.column_stack((x, x * a, a))
        y = a[:, 0] * np.repeat(
            ((1.0 - 2.0 * side[~mask, None]) * [1.0, -1.0]).ravel(), 2
        )
        w = z.T @ np.linalg.solve(z @ z.T + 0.1 * np.eye(len(z)), y)
        result[mask] = last.decode(hidden[mask], (center, scale, w))
        held[mask] += 1
    np.testing.assert_array_equal(held, np.ones(48))
    return last.vote(last.canonical(result)[..., 1:3]) * np.array([-1, 1])


def reliability(votes, lex, side):
    # Votes and lexical match use +1 for the canonical first tool.
    if (
        votes.shape != (3, 2, 48, 2)
        or lex.shape != (48,)
        or not np.isin(votes, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid votes")
    want = (1 - 2 * side)[None, None, :, None]
    relation = votes * lex[None, None, :, None]
    # Lexical tie, agreement, disagreement. Each ticket has total weight one.
    selected = np.stack([(relation == k) & (votes != 0) for k in (0, 1, -1)], axis=1)
    total = selected.sum((2, 3, 4)) / 4
    right = (selected & (votes == want)[:, None]).sum((2, 3, 4)) / 4
    return total, right, (right + 1) / (total + 2)


def relation():
    masses = np.stack([grade.counts(20, k) for k in (-1, 0, 1)])
    return (masses[2] - masses[0]) / masses.sum(0)


def posterior(votes, lex, acc, lexacc):
    # Conditional probability of requesting canonical first, by conflict pair.
    x = lex[None, None, :, None]
    match = votes * x
    p = np.where(
        match == 0,
        acc[:, 0, None, None, None],
        np.where(match == 1, acc[:, 1, None, None, None], acc[:, 2, None, None, None]),
    )
    read = 0.5 + votes * (p - 0.5)
    lone = np.broadcast_to(0.5 + x * (lexacc - 0.5), (1, 2, len(lex), 2))
    return np.concatenate([read, lone])


def action(p, c, *, methods=4, size=48):
    """By method, variant, order, strong, recorded pair, actual flip, k, ticket."""
    if (
        p.shape != (methods, 2, size, 2)
        or c.shape != (21,)
        or not np.isfinite(p).all()
        or not ((0 <= p) & (p <= 1)).all()
        or not (abs(c) <= 1).all()
    ):
        raise ValueError("Invalid reliability")
    out = np.empty((methods, 2, 2, 2, 4, 2, 21, size), dtype=np.int8)
    for s, j, f in np.ndindex(2, 4, 2):
        u, v = d.SIGNS[j, [s, 1 - s]]
        observed = j ^ (f << s)
        a, b = d.SIGNS[observed]
        if a == b:
            out[:, :, :, s, j, f] = a
            continue
        weak = p[..., observed - 1]
        if s == 0:
            weak = 1 - weak
        for vno, r in enumerate((c, np.zeros_like(c))):
            gain = (1 - weak[..., None, :]) * (0.6 * u + 0.25 * v * r[:, None]) + weak[
                ..., None, :
            ] * (0.25 * v + 0.6 * u * r[:, None])
            out[:, vno, :, s, j, f] = np.where(abs(gain) <= 1e-12, u, np.sign(gain))
    return out


def report():
    data = io.load(d.DEST, PINS[6910])
    train = io.load(old.DEST, PINS[6898])
    past = io.load(last.DEST, PINS[6913])
    side = data["train"]
    lex = last.vote(text.lexical(train["route"][:48, 0]))
    target = 1 - 2 * side
    lexacc = ((lex == target).sum() + 1) / ((lex != 0).sum() + 2)
    fresh = last.vote(text.lexical(data["route"][:, 0]))
    c = relation()
    stats = []
    for n, name in enumerate(d.MODELS, 6911):
        raw = io.load(d.file(n, name), PINS[n])
        panels = (
            raw["inside"],
            np.repeat(raw["direct"][:, :, None, :], 2, axis=2),
            raw["literal"],
        )
        votes = np.stack([folded(h[:48], side, train["pair"][:48]) for h in panels])
        total, right, acc = reliability(votes, lex, side)
        x = past["choice"][n - 6911, :3]
        np.testing.assert_array_equal(x[:, :, 0], x[:, :, 1])
        pick = x[:, :, 0, :, 1:3] * np.array([-1, 1])
        p = posterior(pick, fresh, acc, lexacc)
        stats.append((votes, total, right, acc, p, action(p, c)))
    out = {
        k: np.stack(v)
        for k, v in zip(
            ("votes", "total", "right", "accuracy", "probability", "choice"),
            zip(*stats, strict=True),
            strict=True,
        )
    }
    return {
        "run": 6916,
        "registration": REG,
        "sources": [PINS[n] for n in (6898, 6910, 6911, 6912, 6913)],
        "methods": METHODS,
        "layout": "Post hoc on R6910 requests. Calibration counts by lexical tie, match, mismatch. Choices by model, method, variant (relation, zero), display, strong side, raw pair, actual override, fresh agreement count and request. Probability refers to canonical first for each corrected conflict. Identical corrected signs return their common value.",
    }, {**out, "lexAccuracy": np.asarray(lexacc), "correlation": c}


if __name__ == "__main__":
    io.save(DEST, *report())
