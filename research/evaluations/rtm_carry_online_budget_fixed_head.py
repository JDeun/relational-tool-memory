"""R5001. Cross the signal with the trust rule while holding all observations fixed."""

import argparse
import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_transfer_game as transfer

REG = "c0a13ed8c62b3a2b171c200d7b53c9c834ce0557"
STAMP = "27e751f4d0891e05adb2a548d916a6f5f52e4ecf6a46833f0f3de5c1f8d089ef"
SIGNALS = ("internal", "relationOff", "linearized", "direct")
STAGES = ("later", "both")


def weight(record, part):
    item = record["pooled"] if part is None else record["folds"][part]
    assert item["train"] == [j for j in range(4) if j != part]
    if part is not None:
        assert item["held"] == part
    labels = transfer.setup.LABELS
    assert item["direction"].keys() <= set(labels)
    d = [F(item["direction"].get(k, 0)) for k in labels]
    t = F(item["exactStep"])
    assert min(d) >= 0 and sum(d) == 1 and 0 <= t <= 1
    return np.array([float(t * x) for x in d]).reshape(4, 8)


def panels(stage, ref, full, arm, mode, b, c, held, mapped, main):
    def record(m):
        d = ref["results"][arm][mode]["methods"][m]
        return d if stage == "both" else d["later"]["refit"]

    scores = {}
    error = 0.0
    for s in SIGNALS:
        m = transfer.METHODS.index(s)
        bx = b[:, :, :, m]
        cx = c[:, :, :, m]
        for rule in dict.fromkeys(("internal", s)):
            w = np.stack([weight(record(rule), None if held else k) for k in range(4)])
            if held:
                np.testing.assert_array_equal(
                    w, np.broadcast_to(mapped[stage, arm, mode, rule][0], w.shape)
                )
            if stage == "later":
                assert not w[:, ::2].any()

            def calc(x, bx=bx, cx=cx):
                return np.einsum("ngki,ngi->nk", bx, x) - np.einsum(
                    "ngi,ngkij,ngj->nk", x, cx, x
                )

            y = calc(w)
            if s == "relationOff":
                # All four interpolation weights are exactly 1/4 at the zero read.
                flat = w.reshape(4, 4, 4, 2).mean(2, keepdims=True)
                uniform = np.repeat(flat, 4, axis=2).reshape(w.shape)
                error = max(error, float(abs(calc(uniform) - y).max()))
            if rule == s:
                expected = (
                    full["results"][stage][arm][mode]["methods"][s]["panels"]
                    if held
                    else [r["gains"] for r in record(s)["folds"]]
                )
                error = max(error, float(abs(y - expected).max()))
            scores[s, rule] = y
    orig = scores["internal", "internal"]
    data = {}
    wins = np.ones(4, bool)
    for s in SIGNALS[1:]:
        swapped = scores[s, "internal"]
        own = scores[s, s]
        signal = orig - swapped
        head = swapped - own
        total = orig - own
        error = max(error, float(abs(signal + head - total).max()))
        a = signal.mean(0)
        u = total.mean(0)
        wins &= (a[main] > 0) & (u[main] > 0)
        data[s] = {
            "swapped": swapped.tolist(),
            "own": own.tolist(),
            "signal": a.tolist(),
            "policy": head.mean(0).tolist(),
            "total": u.tolist(),
            "meanSignal": float(a[main].mean()),
            "meanPolicy": float(head.mean(0)[main].mean()),
            "meanTotal": float(u[main].mean()),
            "signalWins": int((a[main] > 0).sum()),
        }
    assert error < 1e-14
    jointly = (np.array(data["relationOff"]["signal"])[main] > 0) & (
        np.array(data["linearized"]["signal"])[main] > 0
    )
    lost = int((orig.mean(0)[~main] < 0).sum())
    return {
        "original": orig.tolist(),
        "effects": data,
        "signalJoint": int(jointly.sum()),
        "wins": int(wins.sum()),
        "losses": lost,
        "pass": bool(wins.all() and not lost),
        "error": error,
    }


def dataset(held):
    prev, policies, stamp = transfer.freeze()
    assert stamp == STAMP
    split = transfer.load("4991-later-components.json")
    keys = prev["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    b, c, hashes = transfer.read_panels(transfer.ROOT, prev, held, keys)
    full = None
    if held:
        p = transfer.path("5000-transfer-game.json")
        full = json.loads(p.read_text())
        assert (
            full["policies"] == stamp
            and full["keys"] == keys
            and full["held"] == hashes
        )
        assert full["registration"] == transfer.REG and full["locks"] == transfer.LOCKS
        hashes = {**hashes, "score": transfer.sha(p)}
    results = {}
    for stage in STAGES:
        results[stage] = {}
        for a, arm in enumerate(transfer.ARMS):
            results[stage][arm] = {}
            for j, mode in enumerate(transfer.MODES):
                results[stage][arm][mode] = panels(
                    stage,
                    prev if stage == "both" else split,
                    full,
                    arm,
                    mode,
                    b[:, j, :, :, a],
                    c[:, j, :, :, a],
                    held,
                    policies,
                    main,
                )
    return {
        "run": 5001,
        "registration": REG,
        "keys": keys,
        "held": held,
        "source": hashes,
        "results": results,
    }


def report():
    dev = dataset(False)
    test = dataset(True)
    assert dev["keys"] == test["keys"]
    arms = transfer.ARMS
    count1 = sum(
        dev["results"]["later"][a]["mean"]["effects"]["relationOff"]["meanSignal"] <= 0
        for a in arms
    )
    count2 = sum(test["results"]["later"][a]["mean"]["signalJoint"] <= 2 for a in arms)
    passed = [
        (s, a, m)
        for s in STAGES
        for a in arms
        for m in transfer.MODES
        if all(d["results"][s][a][m]["pass"] for d in (dev, test))
    ]
    return {
        "registration": REG,
        "run": 5001,
        "development": dev,
        "transfer": test,
        "offNonnegative": count1,
        "lowJoint": count2,
        "bothPassed": passed,
        "predictions": [count1 >= 2, count2 >= 2, not passed],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--dev", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    print(
        json.dumps(
            dataset(False) if p.parse_args().dev else report(),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
