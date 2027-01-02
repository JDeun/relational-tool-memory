"""R7558. Does a repeat that agrees deserve a higher weight?"""

import numpy as np
import rtm_repair_memopriority_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
DEST = p.file(7558, "score")
LOCK = "8e81474ffa429e7147dea01301f251217c6028213a1e014a10fa282185b1bd48"
COMMIT = "eada3ed7fe8f93c0a47e43937c785b89d81de29f"

# Two possible rules, two observed values with probabilities in twentieths,
# a split decision on which input to repeat, new response, half credit on ties.
DEN = 2 * 20 * 20 * 2 * 20 * 2
POLICIES = (
    "agree",
    "equal",
    "recent",
    "changed",
    "untouched",
    "no repeat",
    "repeat alone",
)


def conditional(z, rate):
    joint, weighted, alone, past = (
        z[k] for k in ("joint", "weighted", "alone", "past")
    )
    l, r = np.rint(rate * 20).astype(int)
    total = np.zeros((2, 8, 32, 8, 3, 7), np.int64)
    for w, a, b, k, c in np.ndindex(2, 2, 2, 2, 2):
        mass = (l if a != w else 20 - l) * (r if b != w else 20 - r)
        first = np.rint(past[..., a, b] * 2).astype(np.int64)
        selector = first if k == 0 else 2 - first
        same = c == (a, b)[k]
        new = (c, b) if k == 0 else (a, c)
        even = joint[..., new[0], new[1]]
        recent = weighted[..., k, new[0], new[1]]
        votes = np.stack(
            [
                recent if same else even,
                even,
                recent,
                even if same else recent,
                alone[..., 1 - k, (b, a)[k]],
                joint[..., a, b],
                alone[..., k, c],
            ],
            -1,
        )
        q = 9 if c == w else 1
        prob = np.array([20 * int(c == w), 2 * q, 10 * int(same) + q])
        total += (
            mass
            * selector[:, None, :, :, None, None]
            * prob[:, None]
            * (1 + (1 - 2 * w) * votes[..., None, :])
        )
    if np.any(total > DEN) or np.any(total < 0):
        raise ValueError("Invalid mass")
    return total


def contrasts(total):
    # Summed over five error regimes. All comparisons use the same selector.
    base = total[:, 0, ..., :1]
    control = np.concatenate(
        [total[:, 0][..., [1, 2, 3, 6]], total[:, 1:, ..., 0].transpose(0, 2, 3, 4, 1)],
        -1,
    )
    diff = base - control
    lang = diff[:, :, :, 1].reshape(2, 32, 2, 4, 11).sum((1, 3))
    style = diff[:, :, :, 1].reshape(2, 2, 16, 8, 11).sum((1, 3))
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    dots = signs @ style.transpose(1, 0, 2).reshape(16, 22)
    raw = (abs(dots) >= abs(style.sum(1)).reshape(1, 22)).mean(0).reshape(2, 11)
    adj = holm(raw)
    size = 5 * 32 * 8 * DEN
    threshold = np.array([1] * 4 + [2] * 7)
    passed = (
        (adj <= 0.05) & (lang > 0).all(1) & (100 * style.sum(1) >= threshold * size)
    )
    passed[:, :4] &= (200 * diff.sum((1, 2))[:, [0, 2], :4] >= -size).all(1)
    return {
        "p": raw,
        "adjusted": adj,
        "passed": passed,
        "languageDelta": lang / (size / 2),
        "paired": style,
    }


def evaluate(z):
    for k, dims in (("joint", (2, 2)), ("weighted", (2, 2, 2)), ("alone", (2, 2))):
        a = z[k]
        if (
            a.shape != (2, 8, 32, 8, *dims)
            or a.dtype.kind != "i"
            or not np.isin(a, (-1, 0, 1)).all()
        ):
            raise ValueError("Unexpected decisions")
    t = z["past"]
    if (
        t.shape != (2, 32, 8, 2, 2)
        or not np.isin(t, (0, 0.5, 1)).all()
        or not np.array_equal(t[0], t[1])
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["readers"], p.METHODS[:8])
    ):
        raise ValueError("Unmatched selector")
    results = [conditional(z, e) for e in p.RATES]
    expected = np.stack([a.mean((2, 3)) / DEN for a in results], 3)
    movement = (z["weighted"][..., 0, :, :] != z["weighted"][..., 1, :, :]).mean(
        (2, 3, 4, 5)
    )
    return dict(
        expected=expected,
        means=expected.mean(3),
        movement=movement,
        policies=np.array(POLICIES),
        **contrasts(sum(results)),
    )


def report():
    if LOCK != PINS[7557]:
        raise ValueError("Changed priorities")
    return {
        "run": 7558,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, reader, repeat quality, error pair, policy. Tests against equal, recent, changed, repeat alone then seven alternative readers.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
