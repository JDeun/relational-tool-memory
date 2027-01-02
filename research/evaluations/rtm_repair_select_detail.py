"""R6118. Diagnose observability, site selection and per-reader compute."""

import json

import numpy as np
import rtm_repair_select_score as score

plan = score.plan
data = plan.data
io = data.io
PINS = data.PINS
DEST = data.file(6118, "select-detail")


def bounds(texts, target):
    ceiling = np.zeros(12, dtype=int)
    brier = np.zeros(12)
    ambiguous = np.zeros_like(target)
    for k, row in enumerate(texts):
        for text in np.unique(row):
            same = row == text
            counts = np.bincount(target[k, same].astype(int), minlength=2)
            ceiling[k] += int(max(counts))
            brier[k] += np.prod(counts) / counts.sum()
            ambiguous[k, same] = min(counts) > 0
    return ceiling, brier / 4, ambiguous


def work(mode):
    # Logical cost if skipping disabled writes. The measured replay batches
    # all 96 displays including zero shifts. Common backbone is excluded.
    n = mode.shape[-1] * mode.shape[-2]
    use = (mode > 0).sum((-1, -2))
    joint = (mode == 2).sum((-1, -2))
    full = np.full(len(mode), n)
    diag = np.zeros((len(mode), 13, 4), int)
    diag[:, [0, 1, 2], 0] = 2 * n
    diag[:, 8, 0] = 2 * use
    diag[:, [0, 1, 4, 6, 7, 8, 9, 10, 11, 12], 1] = 2 * n
    diag[:, [0, 2, 5, 6, 7, 8, 9, 10, 11, 12], 2] = n
    diag[:, [6, 7, 11, 12], 3] = np.stack([full, full, joint, joint], -1)
    return diag


def report():
    v = io.load(plan.DEST, PINS[6113])
    a = io.load(data.DEST, PINS[6110])
    z = io.load(score.DEST, PINS[6115])
    raw = io.load(score.actions.DEST, PINS[6114])
    msgs = a["messages"][:, 2:]
    ceiling, floor, ambiguous = bounds(msgs, z["target"])
    repeats = (msgs[:, :, None] == a["messages"][:, None, :2]).any(-1)
    unknown = (a["messages"][:, 0] == a["messages"][:, 1])[:, None]
    groups = np.stack(
        [
            ambiguous,
            ~ambiguous,
            repeats,
            ~repeats,
            z["far"],
            ~z["far"],
            np.broadcast_to(unknown, repeats.shape),
            np.broadcast_to(~unknown, repeats.shape),
        ]
    )
    pre = (v["prob"] >= 0.5) == z["target"]
    metrics = [pre, raw["exact"], raw["fixed_exact"], v["buy"]]
    counts = np.stack(
        [np.einsum("abij,cij->abc", x.astype(int), groups) for x in metrics]
    )
    modes = np.stack(
        [
            np.einsum("aij,cij->ac", (v["mode"] == m).astype(int), groups)
            for m in range(3)
        ],
        1,
    )
    if (pre.sum((-1, -2)) > ceiling.sum()).any() or (
        z["error"][..., 0].mean(-1) < floor.mean() - 1e-12
    ).any():
        raise ValueError("Observable ceiling violated")
    times = []
    for i, name in enumerate(data.MODELS):
        info = json.loads(data.file(6111 + i, "select-" + name).read_text())
        times.append([info["similarityTime"], *info["selectTime"]])
    return {
        "run": 6118,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6110, 6111, 6112, 6113, 6114, 6115)],
        "arms": plan.ARMS,
        "groups": [
            "opposingLabels",
            "unambiguous",
            "repeat",
            "new",
            "far",
            "near",
            "identicalHistory",
            "distinctHistory",
        ],
        "metrics": ["first", "after", "matched", "buy"],
        "logicalWork": [
            "extraTailDisplays",
            "textComparisons",
            "projectionRows",
            "externalHeadRows",
        ],
        "layout": "Descriptive. Ceiling only for deterministic decisions with the same operation pair and message. Work counts a standalone arm with sparse writes, including two comparisons per query. Actual selected replay processes all 96 displays even when disabled. Times in seconds for selection text matching, then each of three routed tails, excluding capture.",
    }, {
        "ceiling": ceiling,
        "floor": floor,
        "groups": groups,
        "counts": counts,
        "modes": modes,
        "work": work(v["mode"]),
        "seconds": np.asarray(times),
        "pre": pre,
        "changedSite": (v["buy"] != v["fixed"]).any(-1).sum(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
