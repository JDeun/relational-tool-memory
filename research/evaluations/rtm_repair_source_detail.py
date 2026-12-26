"""R6104. Post-hoc message strata, collateral changes and common inspection replay."""

import numpy as np
import rtm_repair_source_replication as replication
import rtm_repair_source_score as score

plan = score.plan
fresh = score.fresh
io = score.io
PINS = score.PINS
DEST = fresh.file(6104, "source-detail")
LABELS = (
    "repeat",
    "new",
    "nearNew",
    "far",
    "farTypeError",
    "farValues",
    "farText",
    "ambiguousWithinPair",
    "sameTextDifferentCall",
)
SCOPES = ("otherSource", "uncheckedCommonClean", "uncheckedCommonWrong", "checked")


def strata(a, target, far):
    text = a["messages"]
    now = text[:, 2:]
    repeated = (now[:, :, None] == text[:, None, :2]).any(-1)
    ids = np.where(target, 0, 1)
    cause = np.column_stack([np.tile(np.arange(2), (12, 1)), ids])
    ambiguous = (
        (now[:, :, None] == text[:, None, :]) & (ids[:, :, None] != cause[:, None, :])
    ).any(-1)
    labels = np.take_along_axis(a["names"], cause, axis=1)
    matches = (now[:, :, None] == text.ravel()) & (
        labels[:, 2:, None] != labels.ravel()
    )
    values = np.arange(len(text))[:, None] < 6
    return np.stack(
        [
            repeated,
            ~repeated,
            ~repeated & ~far,
            far,
            far & np.char.startswith(now, "TypeError:"),
            far & values,
            far & ~values,
            ambiguous,
            matches.any(-1),
        ]
    )


def matched(v, raw, target):
    # Share the joint reader's observed inspection at every source pattern.
    idx = np.broadcast_to(v["selected"][:, :1], v["selected"].shape)
    receipts = raw["probe"][raw["probeIndex"][:, :1]]
    first = np.broadcast_to(receipts == "", idx.shape)
    expose = {
        "p": v["p"],
        "q": v["q"],
        "off": v["prob"][:, 3],
        "separate": v["separate"],
    }
    fix = score.actions.policies(expose, idx, first, True)[0]
    ok = fix == target
    np.testing.assert_array_equal(ok[:, 0], raw["exact"][:, 0])
    return score.by_pair(ok)


def collateral(v, raw):
    # Outcome-only stratification, never used in the update.
    item, _, _, fallback = np.moveaxis(raw["exact"][:, 0], 1, 0)
    up = fallback & ~item
    down = item & ~fallback
    chosen = v["selected"][:, 0, ..., None] == np.arange(4)
    separate = np.broadcast_to(v["separate"][:, None, :], chosen.shape)
    wrong = v["corrupt"][:, None, :]
    free = ~separate & ~chosen
    scopes = np.stack([separate, free & ~wrong, free & wrong, chosen], 1)
    np.testing.assert_array_equal(scopes.sum(1), np.ones_like(chosen))
    return np.stack(
        [
            np.stack(
                [
                    (scopes & change[:, None])[:, :, i:j].sum((-1, -2, -3))
                    for i, j in score.BLOCKS
                ],
                -1,
            )
            for change in (up, down)
        ],
        1,
    )


def report():
    a, v, z, raw = [
        io.load(mod.DEST, PINS[n])
        for mod, n in (
            (fresh, 6096),
            (plan, 6099),
            (replication, 6101),
            (score.actions, 6102),
        )
    ]
    subsets = strata(a, z["target"], z["far"])
    correct = (v["prob"] >= 0.5) == z["target"]
    compare = np.stack(
        [correct[:, 0] & ~correct[:, 3], correct[:, 3] & ~correct[:, 0]], 1
    )
    exact = io.load(score.baseline.DEST, PINS[6100])["exact"]
    return {
        "run": 6104,
        "registration": fresh.REG,
        "sources": [PINS[i] for i in (6096, 6099, 6100, 6101, 6102)],
        "strata": LABELS,
        "scopes": SCOPES,
        "layout": "Post-hoc, no new independent evidence. Counts per diagnostic subgroup, gains/losses versus off. Collateral gains and losses versus one-item correction across the same repeated positions. Matched accuracy is counterfactual replay using known intervention outcomes and only the joint inspection for each policy.",
    }, {
        "groups": subsets,
        "first": correct,
        "overrides": compare,
        "initial": np.einsum("abij,cij->abc", correct.astype(int), subsets),
        "after": np.einsum("abij,cij->abc", exact.astype(int), subsets),
        "collateral": collateral(v, raw),
        "matched": matched(v, raw, z["target"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
