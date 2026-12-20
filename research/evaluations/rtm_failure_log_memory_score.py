"""R5816. Score paired memory writes after both sets of frozen predictions are locked."""

import json

import numpy as np
import rtm_failure_log_memory as task
import rtm_failure_log_risk as economics
import rtm_failure_log_score as base

io = task.io
REG = task.REG
LOCK = "b1d6bb1451d59abcaa3d0b4165e959afe8c03877"
DATA = "c35fbb6ed629a46ccd22c3c7c642d7e1f1d39df9ffeed6702a3ad6084ac57f85"
PREV = "a8837f7034900161e928594cde52734216ddef60012f4d2e40000ed8cc248940"
RUNS = (
    "6f982529b0592e03cf5c8ac833be73a839cfa583e9327bfc6b15fd78ce17efb1",
    "f9e981bd66a4f39171fc45605b759b7586ff1067ef5f59da0cc8ed900027ec17",
)
DEST = io.ROOT / "rtm-autoresearch-5816-failure-log-memory-score.json"
REF = (0, 1, 5, 6)
ARMS = task.ARMS + tuple(base.ARMS[i] for i in REF)


def align(prob):
    p = np.asarray(prob)
    if p.shape != (len(task.ARMS), 16) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError(
            "Expected valid probabilities for 16 prompts in both orders averaged"
        )
    return p[:, np.argsort(task.order())].reshape(len(task.ARMS), 8, 2)[:, 4:]


def evaluate(p):
    p = np.asarray(p)
    if p.shape != (2, len(ARMS), 4, 2):
        raise ValueError("Expected pairs for four held implementations for every arm")
    stats = economics.assess(p, 0.25)
    independent = economics.assess(p, 0.5)
    np.testing.assert_array_equal(stats["actions"], independent["actions"])
    test = stats["risk"].mean(-1)
    margin = test[:, 1:] - test[:, :1]
    ordered = p[..., 1] > p[..., 0]
    paired = ordered.sum(-1)
    null = independent["risk"].mean(-1)
    harm = null[:, 0] - null[:, ARMS.index("ignore")] > 0.001
    passed = (margin >= 0.001).all(-1) & (paired[:, 0] >= 3)
    return {
        **stats,
        "prob": p,
        "test": test,
        "margin": margin,
        "ordered": ordered,
        "paired": paired,
        "byToolIndependent": independent["risk"],
        "independent": null,
        "harm": harm,
        "passed": passed,
        "correct": (p > 0.5) == np.array([False, True]),
    }


def check(rows, x):
    for prefix in ("", "damaged_"):
        ledger = x.copy()
        if prefix:
            ledger[0] = x[1]
        e, r, n = task.memory(ledger)
        for key, value in zip(
            ("experience", "relation", "nearest"), (e, r, n), strict=True
        ):
            np.testing.assert_array_equal(rows[prefix + key], value)
        h, episode, relation, zero = rows[prefix + "corners"]
        interaction = (h - relation) - (episode - zero)
        features = (
            interaction,
            h,
            episode,
            relation,
            zero,
            ledger,
            ledger + e + r,
            e * r,
            np.concatenate([ledger, e, r], axis=-1),
            np.concatenate([zero, episode, relation], axis=-1),
            np.zeros_like(ledger),
        )
        for i, feature in enumerate(features):
            scores, prob = task.ridge(feature)
            np.testing.assert_allclose(
                scores, rows[prefix + "scores"][i], rtol=0, atol=1e-8
            )
            np.testing.assert_allclose(
                prob, rows[prefix + "prob"][i], rtol=0, atol=1e-8
            )
    np.testing.assert_array_equal(rows["prob"], rows["recovered"])


def report():
    prev = io.load(base.DEST, PREV)
    data = io.load(task.DEST, DATA)
    clean, damaged = [], []
    for i, name in enumerate(task.NAMES):
        path = DEST.with_name(
            f"rtm-autoresearch-{5814 + i}-failure-log-write-{name}.json"
        )
        rows = io.load(path, RUNS[i])
        meta = json.loads(path.read_text())
        if (
            meta["name"] != name
            or meta["source"] != DATA
            or meta["registration"] != REG
            or tuple(meta["arms"]) != task.ARMS
            or meta["restored"] != 0
            or not 0 <= meta["batchError"] <= 1e-8
        ):
            raise ValueError("Incompatible memory run")
        check(rows, data[name])
        clean.append(align(rows["prob"]))
        damaged.append(align(rows["damaged_prob"]))
    p = np.concatenate((np.stack(clean), prev["prob"][:, REF, 4:]), axis=1)
    np.testing.assert_array_equal(
        p[:, ARMS.index("silent")], p[:, ARMS.index("ignore")]
    )
    stats = evaluate(p)
    np.testing.assert_allclose(
        stats["test"][:, len(task.ARMS) :], prev["test"][:, REF], atol=1e-12, rtol=0
    )
    stats["damagedProb"] = np.stack(damaged)
    stats["damagedRisk"] = economics.assess(stats["damagedProb"], 0.25)["risk"]
    return (
        {
            "run": 5816,
            "registration": REG,
            "lock": LOCK,
            "inputs": DATA,
            "previous": PREV,
            "sources": RUNS,
            "models": task.NAMES,
            "arms": ARMS,
            "held": list(base.inputs.prior.logs.NAMES[4:]),
            "axes": "risk=model,arm,held implementation; prob adds setting; actions append setting,history group; margin=control minus interaction; damaged arrays omit four prior arms; independent retains assumed 25% noise",
            "reuses": 5811,
            "bothPass": bool(stats["passed"].all()),
            **{
                k: stats[k].tolist()
                for k in ("test", "paired", "independent", "harm", "margin", "passed")
            },
        },
        stats,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
