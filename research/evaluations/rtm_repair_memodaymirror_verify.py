"""R8638. Reconstruct the cache and conditional choices from frozen model captures."""

import numpy as np
import rtm_repair_memodaymirror_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodaymirror_audit import audit
from rtm_repair_memodaymirror_cost import recount as costs
from rtm_repair_memodaymirror_grade import recount
from rtm_repair_memodaymirror_text import bank
from rtm_repair_memodayscope_score import stack


def replay(raw, ep, perm):
    """Reconstruct alias identity by canonical prompt number rather than text."""
    p = np.empty((3, 6, 256, 32), dtype=np.int64)
    ref = np.empty((3, 4, 256, 32), dtype=np.int64)
    error = np.zeros((3, 4), dtype=int)
    sign = np.zeros_like(error)
    timing = error.copy()
    mismatch = error.copy()
    receipts = np.zeros((3, 3), dtype=int)
    changed = np.zeros(3, dtype=int)
    restored = changed.copy()
    for j in range(3):
        owner = {}
        for i, idx in enumerate(perm):
            if i % 64 == 0:
                owner = {}
            fst = owner.setdefault(idx // 4, i)
            row, off = divmod(i, 8)
            first_slot, first_pos = divmod(fst, 8)
            order = raw["timedOrder"][j, row, off]
            z = raw["timedMargin"][j, row, :, off]
            val = raw["values"][j, i].argmax(-1)
            hot = raw["hotValues"][j, i].argmax(-1)
            original = int(raw["margin"][j, i] < 0)
            direct = int(raw["linear"][j, i] < 0)
            for arm in range(4):
                chosen = ep["test"][:, int(z[arm] < 0)]
                p[j, arm, i] = (
                    chosen if arm == 2 else (hot if arm == 0 else val)[chosen]
                )
                ref[j, arm, i] = (
                    ep["test"][:, direct] if arm == 2 else val[ep["test"][:, original]]
                )
                sign[j, arm] += int(z[arm] < 0) != (direct if arm == 2 else original)
                day = raw["timedPred"][j, row, arm, off]
                timing[j, arm] += day != ref[j, arm, i, order]
                mismatch[j, arm] += day != p[j, arm, i, order]
            p[j, 4, i] = raw["off"][i].argmax()
            stale = int(raw["timedMargin"][j, first_slot, 0, first_pos] < 0)
            p[j, 5, i] = hot[ep["test"][:, stale]]
            seen = raw["hotPred"][j, :, i]
            for k, v in enumerate(("test", "wrong", "restored")):
                receipts[j, k] += seen[k] != val[ep[v][order, original]]
            changed[j] += seen[0] != seen[1]
            restored[j] += seen[0] != seen[2]
    direction = np.signbit(raw["hotMargin"]) & (raw["hotMargin"] != 0)
    return {
        "prediction": p,
        "dateDiff": np.count_nonzero(p[:, :4] != ref, axis=(2, 3)),
        "signDiff": sign,
        "timedDiff": timing,
        "matchedDiff": mismatch,
        "receiptDiff": receipts,
        "receiptSignDiff": np.count_nonzero(
            direction != (raw["margin"][:, None] < 0), axis=2
        ),
        "changed": changed,
        "restorationDiff": restored,
    }


def assess(score):
    wall = score["cost_wallSum"]
    energy = score["cost_joulesPerCorrect"]
    savings = np.stack(
        [
            np.maximum(wall[:, :, 0] / wall[:, :, k], energy[:, :, 0] / energy[:, :, k])
            <= cap
            for k, cap in ((1, 0.9), (2, 0.95), (3, 0.9))
        ],
        axis=-1,
    )
    preserve = np.array(
        [
            not any(
                score[k][j].any()
                for k in (
                    "receiptDiff",
                    "receiptSignDiff",
                    "restorationDiff",
                    "disabled",
                )
            )
            and score["cost_valid"][j].all()
            for j in (0, 1)
        ]
    )
    check = {
        "preserved": preserve,
        "savings": savings,
        "reused": preserve & savings[:, :, ::2].all(axis=(1, 2)),
        "efficient": preserve & savings[:, :, 1].all(1) & score["directClose"],
    }
    for k, x in check.items():
        np.testing.assert_array_equal(score[k], x, err_msg=k)


def report():
    public, ep = data.read(8633), data.read(8634)
    score = data.read(8637)
    ids = {s: i for i, s in enumerate(bank())}
    perm = np.asarray([ids[t] for t in public["prompts"]])
    np.testing.assert_array_equal(perm, data.permutation())
    pairs = _recover(ep, "test")
    grade = recount(score["prediction"], pairs, perm)
    for k, x in grade.items():
        np.testing.assert_allclose(score[k], x, rtol=0, atol=1e-11, err_msg=k)
    old = data.prior.read(8624)
    rows = []
    for i, name in enumerate(data.MODELS):
        for k in ("learned", "internal_v", "linearF_v", "finalMean"):
            label = name + "_" + k
            np.testing.assert_array_equal(ep[label], old[label])
        raw = data.read(8635 + i)
        rows.append(audit(raw, ep, public, name))
        verified = replay(raw, ep, perm)
        for k, x in verified.items():
            np.testing.assert_array_equal(x, score[k][i], err_msg=k)
        for j in range(3):
            valid = np.logical_and.reduce(
                [
                    verified[k][j] == 0
                    for k in ("dateDiff", "timedDiff", "matchedDiff", "signDiff")
                ]
            )
            seed = {k: v[j] for k, v in raw.items() if v.shape[0] == 3}
            values = costs(seed, grade["target"], valid)
            for k, x in values.items():
                np.testing.assert_allclose(
                    score["cost_" + k][i, j], x, rtol=1e-12, atol=1e-10, err_msg=k
                )
            g = raw["general"][j]
            np.testing.assert_equal(g[:, 0].max(), score["disabled"][i, j])
            np.testing.assert_equal(
                np.mean(g[:, 2] != g[:, 3]), score["forcedFlip"][i, j]
            )
    assess(score)
    result = stack(rows)
    result["safeReuse"] = result["mechanism"] & score["reused"]
    result["advantage"] = result["mechanism"] & score["efficient"]
    result["accuracy"] = (
        result["mechanism"] & score["preserved"] & score["directBetter"]
    )
    return {
        "run": 8638,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8624, 8633, 8634, 8635, 8636, 8637)],
        "layout": "Rebuild decisions by prompt indices, then verify receipt repair, timing, energy, and model intervention independently.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8638, "verify"), *report())
