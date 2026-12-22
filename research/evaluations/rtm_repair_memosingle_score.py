"""R7621. Test if a single verified record generalizes across three causes."""

import numpy as np
import rtm_repair_memosingle_policy as p
from rtm_repair_memoprobe_score import DEN, decision, population
from rtm_repair_memoselect_policy import choose

io, PINS = p.io, p.PINS
LOCK = "60c09dd13fa2c7a64461de6e7ee8f46f6b3c0bbb2eb9ff749fa19f6bcd2641f6"
COMMIT = "7f5365838bb3db4ec3d8afd42d9a935503f6aa7f"
DEST = p.file(7621, "score")
METHODS = (
    "useful alone",
    "useful angle",
    "random alone",
    "less familiar alone",
    "less familiar angle",
    "vector",
    "external",
    "direct",
    "cosine alone",
    "cosine half",
    "cosine half on agreement",
    "full alone",
    "full less familiar angle",
)


def evaluate(x, z):
    if not np.array_equal(z["weights"], [1.0, 0.5]):
        raise ValueError("Unexpected direct weights")
    points = np.zeros((2, 32, 8, 3, 13), np.int64)
    found = np.zeros(3, np.int64)
    for i, r in np.ndindex(32, 2):
        t, first, second = population(i, r)
        for j, (a, b) in enumerate(zip(first, second, strict=True)):
            cause = 0 if j == 0 else 1 if j < 3 else 2
            weights = np.full(13, z["useful"][i, a, b], np.int64)
            weights[2] = 1
            weights[[3, 4, 12]] = x["pick"][i, a, b]
            for s, w in enumerate((weights, 2 - weights)):
                left, right = (a, t) if s else (t, b)
                changed = x["bank"][i // 4, s, (a, b)[s]] != x["bank"][i // 4, s, t]
                single = 3 + s
                mix = single if changed else 1 + s
                post = x["actions"][:, i, :, left, right]
                final = x["full"][:, i, :, left, right]
                v = np.empty((2, 8, 13), np.int64)
                v[..., :5] = post[..., 0, single, None]
                v[..., [1, 4]] = post[..., 0, mix, None]
                v[..., 5:8] = post[..., 2:, single]
                sure = x["margin"][i, s, t]
                other = x["margin"][i, 1 - s, (b, a)[s]]
                soft = (2 * sure + other) / 3
                v[..., 8:11] = choose(np.array([sure, soft, sure if changed else soft]))
                v[..., 11] = final[..., single]
                v[..., 12] = final[..., mix]
                mass = w * (6, 3, 1)[cause]
                points[:, i, :, cause] += (1 + (1 - 2 * r) * v) * mass
                found[cause] += mass[0] * changed
    by = points.sum((1, 2)) / (32 * 8 * (DEN // 3))
    test = decision(points, [1] * 4 + [4] * 6)
    del test["safe"]
    return dict(
        expected=by.mean(1), byCause=by, detect=found / (32 * 2 * 2 * 6), **test
    )


def report():
    if LOCK != PINS[7620]:
        raise ValueError("Changed plan")
    return {
        "run": 7621,
        "registration": p.REG,
        "sources": [PINS[7614], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": METHODS,
        "layout": "Uniform causes and rules. Useful alone compared against ten checks and controls. Final two columns use full logits.",
    }, evaluate(io.load(p.old.DEST, PINS[7614]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
