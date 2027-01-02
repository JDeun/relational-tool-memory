"""R8637. Cross the measured ordered decisions with 32 new orders per policy."""

import numpy as np
import rtm_repair_memodaymirror_data as data
from rtm_repair_memodaymirror_cost import summarize
from rtm_repair_memodaymirror_grade import SEED, grade
from rtm_repair_memodayscope_score import stack


def first_views(public):
    """First orientation recorded for each reversible pair, block by block."""
    rows = []
    for i, (a, b) in enumerate(zip(public["marked"], public["other"], strict=True)):
        if i % 64 == 0:
            seen = {}
        rows.append(seen.setdefault(frozenset((a, b)), i))
    return np.array(rows)


def panel(raw, ep, first):
    actual = raw["timedMargin"].transpose(0, 2, 1, 3).reshape(3, 4, 256)
    days = raw["values"].argmax(-1)
    hot = raw["hotValues"].argmax(-1)
    prompt = np.arange(256)
    seed = np.arange(3)[:, None, None]

    def read(score, source, table):
        chosen = source.T[(score < 0).astype(int)]
        if table is None:
            return chosen
        return table[seed, prompt[:, None], chosen]

    # Factual arms use the actual streaming decision, not its recomputed label.
    bank = ep["test"]
    results = [
        read(actual[:, arm], bank, table)
        for arm, table in enumerate((hot, days, None, days))
    ]
    results.append(np.broadcast_to(raw["off"].argmax(-1)[None, :, None], (3, 256, 32)))
    results.append(read(actual[:, 0, first], bank, hot))
    pred = np.stack(results, axis=1)
    reference = read(raw["margin"], bank, days)
    direct = read(raw["linear"], bank, None)
    truth = np.stack([reference, reference, direct, reference], axis=1)
    control = np.stack(
        [raw[k] for k in ("margin", "margin", "linear", "margin")], axis=1
    )
    order = raw["timedOrder"].reshape(3, 256)

    def timed(x):
        return x[seed, np.arange(x.shape[1])[:, None], prompt, order[:, None, :]]

    timed_pred = raw["timedPred"].transpose(0, 2, 1, 3).reshape(3, 4, 256)
    expected = np.stack(
        [read(raw["margin"], ep[k], days) for k in ("test", "wrong", "restored")],
        axis=1,
    )
    receipt = raw["hotPred"]
    gen = raw["general"]
    if (
        gen.shape != (3, 120, 4)
        or np.any(gen[..., 1] < 0)
        or np.any(raw["repairCalls"] != 1536)
    ):
        raise ValueError("Invalid general probe or replayed SQL count")
    return {
        "prediction": pred,
        "signDiff": ((actual >= 0) != (control >= 0)).sum(-1),
        "marginError": np.abs(actual - control).max(-1),
        "dateDiff": (pred[:, :4] != truth).sum(axis=(2, 3)),
        "timedDiff": (timed_pred != timed(truth)).sum(-1),
        "matchedDiff": (timed_pred != timed(pred[:, :4])).sum(-1),
        "receiptDiff": (receipt != timed(expected)).sum(-1),
        "receiptSignDiff": (
            (raw["hotMargin"] >= 0) != (raw["margin"][:, None] >= 0)
        ).sum(-1),
        "changed": (receipt[:, 0] != receipt[:, 1]).sum(-1),
        "restorationDiff": (receipt[:, 0] != receipt[:, 2]).sum(-1),
        "disabled": gen[:, :, 0].max(-1),
        "forcedFlip": (gen[:, :, 2] != gen[:, :, 3]).mean(-1),
        "ties": (actual == 0).sum(-1),
    }


def per_seed(raw, i):
    return {
        k: v[i]
        for k, v in raw.items()
        if k not in ("h", "otherH", "final", "otherFinal", "off")
    }


def decisions(summary):
    # Every initialization must meet both resource limits separately.
    valid = summary["cost_valid"].all(axis=(1, 2))
    clean = valid.copy()
    for k in ("receiptDiff", "receiptSignDiff", "restorationDiff", "disabled"):
        clean &= (summary[k] == 0).reshape(2, -1).all(1)
    save = np.ones((2, 3, 3), dtype=bool)
    for k in ("cost_wallSum", "cost_joulesPerCorrect"):
        x = summary[k]
        save &= x[:, :, :1] <= x[:, :, 1:] * np.array([0.9, 0.95, 0.9])
    passes = save.all(1)
    return {
        "preserved": clean,
        "savings": save,
        "reused": clean & passes[:, 0] & passes[:, 2],
        "efficient": clean & summary["directClose"] & passes[:, 1],
    }


def report():
    public, ep = data.read(8633), data.read(8634)
    first = first_views(public)
    raws = [data.read(n) for n in (8635, 8636)]
    out = stack([panel(raw, ep, first) for raw in raws])
    out.update(grade(out["prediction"], ep["test"], data.permutation()))
    ok = ~np.logical_or.reduce(
        [out[k] != 0 for k in ("signDiff", "dateDiff", "timedDiff", "matchedDiff")]
    )
    costs = stack(
        [
            stack(
                [summarize(per_seed(raw, j), out["target"], ok[m, j]) for j in range(3)]
            )
            for m, raw in enumerate(raws)
        ]
    )
    out.update({"cost_" + k: x for k, x in costs.items()})
    out.update(decisions(out))
    return {
        "run": 8637,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8633, 8637)],
        "arms": data.ARMS,
        "timed": data.ARMS[:4],
        "seed": SEED,
        "layout": "Cross observed source decisions with all current dates, checking measured predictions separately. Stale retains the first sign even when the views switch.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8637, "score"), *report())
