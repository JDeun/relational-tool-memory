"""R8724. Paired resource and causal-continuation gates."""

import numpy as np
import rtm_repair_memodaydefer_data as data
import rtm_repair_memodaydefer_stats as stats


def grade(lock, raw, target):
    a = [
        stats.summarize(v, e, target)
        for v, e in zip(raw, lock["expected"], strict=True)
    ]
    results = {k: np.stack([row[k] for row in a]) for k in a[0]}
    pred = lock["responses"]
    restored = (pred[:, :, 1] == pred[:, :, 3]).sum(-1)
    valid = (results["mismatch"][:, 0] == 0).all(1) & (restored == 256).all(1)
    p95 = results["batchMs"][:, 0, :, 1]
    rate = results["correctPerSecond"][:, 0]
    mem = results["incrementMiB"][:, 0]
    efficient = (
        valid[:, None]
        & (results["interval"][:, 0, :, 1] < [0.90, 1, 1])
        & (rate[:, :1] > rate[:, 1:])
        & (p95[:, :1] <= p95[:, 1:])
        & (mem[:, :1] <= mem[:, 1:])
    )
    pairs = lock["pairs"]

    def match(x):
        return (x == pairs).sum(axis=1)

    initial = match(lock["initial"][:, :, 1:3])
    carry = match(lock["next"][:, :, 1:3])
    repeated = match(lock["next"][:, :, 3:])
    control = ((initial / 64 >= 0.95) & (repeated / 64 >= 0.95)).all(1)
    persists = control & (carry / 64 >= 0.90).all(1)

    def gather(key):
        return np.stack([v[key] for v in raw])

    return {
        **results,
        "target": target,
        "restored": restored,
        "valid": valid,
        "efficient": efficient,
        "changedAnswers": (pred[:, :, 0] != pred[:, :, 1]).sum(2),
        "changedTruth": np.asarray((target[0] != target[1]).sum()),
        "payload": gather("payload"),
        **{
            k: gather(k).reshape(2, 4, 32, 4).sum(2)
            for k in ("calls", "checks", "active", "misses")
        },
        "firstHits": initial,
        "carryHits": carry,
        "repeatHits": repeated,
        "control": control,
        "persists": persists,
        "cacheBytes": gather("probeBytes").mean(axis=1),
        "offHits": match(lock["next"][:, :, :1]),
        **{
            k + "Max": lock[k].max(1)
            for k in ("prefixState", "suffixState", "wholeVocab")
        },
    }


def report():
    a, b = np.divmod(data.read(8719)["orders"], 4)
    target = data.prior.read(8707)["target"][data.prior.permutation(), a, b]
    return {
        "run": 8724,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8707, 8719, 8721, 8722, 8723)],
        "groups": stats.GROUPS,
        "arms": data.ARMS,
        "seed": stats.SEED,
        "layout": "Times are per eight-request batch except wall totals and CPU ms per request. 32 joint blocks. Efficiency columns against eager, hidden, text. Four cache maxima vs off.",
    }, grade(data.read(8723), [data.read(n) for n in (8721, 8722)], target)


if __name__ == "__main__":
    data.io.save(data.file(8724, "score"), *report())
