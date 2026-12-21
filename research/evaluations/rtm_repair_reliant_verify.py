"""R7113. Reconstruct strengths, writes, integer hits, leave-outs and verdicts."""

import numpy as np
import rtm_repair_reliant_score as score
from rtm_repair_reliant_audit import audit
from rtm_repair_reliant_check import physical

src, p = score.src, score.p
io, PINS = p.io, p.PINS
DEST = src.file(7113, "verify")


def verify_counts(choice, damaged, index, passed, summary):
    target = np.where(index[:, 2] == 0, 1, -1)

    def twice(values):
        return np.where(values == 0, 1, 2 * (values == target)).astype(int)

    hit = twice(choice)
    second = twice(damaged)
    err = {}

    def same(k, x):
        if summary[k].shape != x.shape or not np.array_equal(x, summary[k]):
            raise ValueError(f"Incorrect {k}")
        err[k] = np.max(np.abs(summary[k].astype(float) - x))

    same("hit", hit / 2)
    same("mean", hit.sum(-1) / 256)
    same("ties", (choice == 0).sum(-1))
    same("changes", np.count_nonzero(choice != choice[:, 5:6], axis=-1))
    dif = hit[:, 5:6] - hit
    same("gains", np.clip(dif, 0, None).sum(-1) / 2)
    same("losses", np.clip(-dif, 0, None).sum(-1) / 2)
    same("stateHit", second / 2)
    rows = second.sum(-1) / 256
    same("stateMean", rows)
    same(
        "repair",
        np.stack(
            [
                rows[:, 0],
                (rows[:, 2] + rows[:, 3]) / 2,
                rows[:, 1],
                (rows[:, 4] + rows[:, 5]) / 2,
            ],
            1,
        ),
    )

    def parts(k, n):
        ans = []
        for group in range(n):
            keep = np.flatnonzero(index[:, k] == group)
            ans.append(hit[:, :, keep].sum(-1) / (2 * len(keep)))
        return np.stack(ans)

    same("byGroup", parts(0, 8))
    same("byLanguage", parts(1, 2))

    def compare(x):
        direct = max([x[0], x[1], *x[6:28]])
        return [
            x[16] - x[10],
            *(x[5] - b for b in (x[0], x[2], x[3], x[4], direct, max(x[28:]))),
        ]

    full = hit.sum(-1)
    d = np.array([compare(x) for x in full])
    omissions = []
    for g in range(8):
        small = full - hit[:, :, index[:, 0] == g].sum(-1)
        omissions.append([compare(x) for x in small])
    small = np.asarray(omissions)
    ok = (
        (100 * d >= np.array([2, 3, 1, 1, 1, 1, 1]) * 256)
        & (small > 0).all(0)
        & passed[:, None]
    )
    same("delta", d / 256)
    same("leave", small / 224)
    same("accepted", ok)
    same("both", ok.all(0))
    same("adopt", np.array(ok[:, 1:].all()))
    return np.array(list(err.values()))


def checks(raw, group):
    y = raw["logits"].astype(float)
    local = np.where((group == 2)[:, None, None], y[6], y[5])

    def decision(x):
        margins = (x[:, 0, 0] - x[:, 0, 1]) - (x[:, 1, 0] - x[:, 1, 1])
        return (margins > 1e-12).astype(int) - (margins < -1e-12).astype(int)

    def diff(a, b):
        return np.count_nonzero(decision(a) != decision(b))

    return np.array(
        [
            np.max(abs(y[11] - local)),
            np.max(abs(y[12] - y[5])),
            np.max(abs(raw["ordinaryError"])),
            diff(y[11], local),
            diff(y[12], y[5]),
            np.count_nonzero(raw["ordinaryFirst"] != raw["ordinaryLast"]),
            diff(y[11], y[5]),
            diff(y[6], y[5]),
            diff(y[5], y[3]),
            diff(y[5], y[4]),
        ]
    )


def report():
    data = io.load(src.DEST, PINS[7108])
    fixed = io.load(p.DEST, PINS[7111])
    summary = io.load(score.DEST, PINS[7112])
    writes, reads, pairs = [], [], []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7109 + j, name), PINS[7109 + j])
        clean, damaged, error = audit(data, raw)
        writes.append(physical(data, raw))
        reads.append(error)
        pairs.append(checks(raw, data["index"][:, 0]))
        if not np.array_equal(clean, fixed["choice"][j]) or not np.array_equal(
            damaged, fixed["damaged"][j]
        ):
            raise ValueError("Different choices in independent reconstruction")
    a = np.stack(pairs)
    passed = (
        (a[:, :3] <= 0.002).all(1)
        & (a[:, 3:6] == 0).all(1)
        & (fixed["errors"] <= [1e-8, 0, 1e-8, 0]).all(1)
    )
    if not np.array_equal(a, fixed["checks"]) or not np.array_equal(
        passed, fixed["passed"]
    ):
        raise ValueError("Restoration check mismatch")
    errors = verify_counts(
        fixed["choice"], fixed["damaged"], data["index"], passed, summary
    )
    return {
        "run": 7113,
        "registration": src.REG,
        "sources": [PINS[i] for i in range(7108, 7113)],
        "layout": "Physical early lengths and signed projections replayed with the recorded FP32 states. Late summaries compared to the requested update, not a second backbone execution. Independent Gram read, weight and strength errors. All choices, metrics and acceptance checks compared to the locked records.",
    }, {
        "writes": np.stack(writes),
        "reads": np.stack(reads),
        "matched": np.array(fixed["choice"].size + fixed["damaged"].size),
        "passed": passed,
        "checks": a,
        "countErrors": errors,
        "both": summary["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
