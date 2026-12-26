"""R7623. Joint questions with independent tool identities and four balanced worlds."""

import numpy as np
import rtm_repair_memoprobe_data as prior
from rtm_repair_memopos_feature import paired

REG = "de357898e24eb87a5fe548f014c0835aa0b8e625"
io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
SOURCES = (7435, 7447, 7475, 7488, 7503, 7521, 7536, 7551, 7566, 7581, 7596, 7611)
ROWS = np.array(list(np.ndindex(32, 2, 2, 2, 2)))
WORLDS = np.array(list(np.ndindex(2, 2)))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memojoin-{label}.json"


DEST = file(7623, "data")


def factories():
    from rtm_repair_memojoin_order import factory as first
    from rtm_repair_memojoin_other import factory as second

    return tuple(first()) + tuple(second())


def past():
    old = prior.old
    modules = (
        old.prior.prior.prior.prior,
        old.prior.prior.prior,
        old.prior,
        old,
        prior.previous,
        prior.frozen,
        prior.feedback,
        prior.center,
        prior.selected,
        prior.signed,
        prior.fit,
        prior,
    )
    return [io.load(m.DEST, PINS[n]) for m, n in zip(modules, SOURCES, strict=True)]


def panel(items, history):
    tasks = []
    runs = []
    for name, operators, *cases in items:
        tasks.append(name)
        values = []
        for args in cases:
            if not isinstance(args, tuple):
                raise TypeError("Expected tuple inputs")
            values.append((repr(args), *(repr(f(*args)) for f in operators)))
        runs.append(values)
    a = np.asarray(runs)
    if (
        a.shape != (32, 4, 3)
        or len(set(tasks)) != 32
        or len(set(a[:, :, 0].flat)) != 128
    ):
        raise ValueError("Repeated task or argument")
    for row in a:
        if (
            len(set(row[:, 1:].flat)) != 8
            or len(set(map(len, row[:, 1:].flat))) != 1
            or any(not (s.isascii() and s.isprintable()) for s in row.flat)
        ):
            raise ValueError("Inconsistent outputs")
    for old in history:
        if set(old["runs"][:, :, 0].flat).intersection(a[:, :, 0].flat):
            raise ValueError("Repeated earlier input")
    return np.asarray(tasks), a.reshape(32, 2, 2, 3)


def encode(runs):
    features = [paired(x, y) for x, a, b in runs.reshape(-1, 3) for y in (a, b)]
    both = tuple(
        np.stack(items).reshape(32, 2, 2, 2, -1)
        for items in zip(*features, strict=True)
    )
    for z in both:
        np.testing.assert_allclose(
            np.linalg.norm(z, axis=-1), 1.0, atol=1.0e-12, rtol=0
        )
    return both


def training(old):
    i = np.arange(32)
    row = old["runs"]
    calls = np.stack([row[:, [0, 2]], row[i ^ 1][:, [1, 2]]], axis=1)
    j, _, l, r, _ = ROWS.T
    train = ROWS[(l == j % 2) & (r == (j // 2) % 2)]
    return calls, train


def prompt(queries, row):
    i, lang, l, r, rev = row
    left, right = queries[i]
    lead = (
        (
            "Left tool",
            "Right tool",
            "Will the two outputs have the same option number?",
            "Same",
            "Different",
            "Answer",
        ),
        (
            "왼쪽 도구",
            "오른쪽 도구",
            "두 도구의 출력은 같은 번호의 보기인가요?",
            "같음",
            "다름",
            "정답",
        ),
    )[lang]

    def line(name, options, flip):
        return f"{name} {options[0]}\n1. {options[1 + flip]}\n2. {options[2 - flip]}"

    return "\n".join(
        [
            line(lead[0], left, l),
            line(lead[1], right, r),
            lead[2],
            f"A. {lead[3 + rev]}",
            f"B. {lead[4 - rev]}",
            lead[5] + " (A/B)",
        ]
    )


def report():
    hist = past()
    names, runs = panel(factories(), hist)
    train, rows = training(hist[-1])
    base, phi = encode(runs)
    _, train_phi = encode(train)
    i, l, a, b, _ = ROWS.T
    keep = (l == i % 2) & (a == (i // 2) % 2) & (b == (i // 4) % 2)
    live = np.flatnonzero(keep)
    if len(live) != 64 or len(hist[-1]["general"]) != 24:
        raise ValueError("Audit size changed")
    return {
        "run": 7623,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Independent rules on left and right. Rows by item, language, left flip, right flip, answer flip. Four worlds per identical prompt. Train only on R7611 paired by adjacent items.",
    }, {
        "names": names,
        "runs": runs,
        "testPhi": phi,
        "oldPhi": base,
        "train": train,
        "trainPhi": train_phi,
        "rows": ROWS,
        "trainRows": rows,
        "worlds": WORLDS,
        "liveRows": live,
        "liveWorld": (i[keep] // 8) % 4,
        "general": hist[-1]["general"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
