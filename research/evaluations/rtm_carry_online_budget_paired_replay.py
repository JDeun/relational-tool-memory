"""R5018. Replay held histories and replace the internal read by its training mean."""

import json
import sys
from fractions import Fraction as F
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_paired_guards as paired

game = paired.game
s = game.s
t = game.t
REG = "3d4be1ec1e23bfd3252053d74a45c1ea316b0d00"
LOCK = "aa34765e4a1d26ee453f9fa64ba14105f22710fbee72f6da14d8d91726590581"
SWAPS = ("relationOff", "direct", "linearized", "constant")
CORNERS = ("00", "01", "10", "11")
TOL = 1e-14


def training_constants(ref):
    # The fast correction component is the sum of its four corners.
    # Its cross product with one corner and its norm are available without labels.
    mats = []
    prev = json.loads(t.path("5014-sign-bound.json").read_text())
    assert t.sha(t.path("5014-sign-bound.json")) == paired.finite.LOCK
    for n in range(8):
        path = s.path(n)
        assert t.sha(path) == prev["files"][n]
        with np.load(path) as z:
            whole = [k.endswith("/all") for k in z["keys"].tolist()]
            assert sum(whole) == 4 and tuple(z["groups"]) == s.GROUPS
            mats.append(
                z["c"][:, s.GROUPS.index("agree/corrected/initial")][
                    :, :, :, t.METHODS.index("internal"), 1::2, 1::2
                ][:, whole].sum(1)
            )
    mats = np.stack(mats)
    assert mats.shape == (8, 2, 3, 4, 4)
    result = {}
    for name, plans in ref["plans"].items():
        if not name.startswith("internal/"):
            continue
        _, arm, mode = name.split("/")
        results = []
        for n, plan in enumerate(plans):
            assert plan["held"] == n and plan["train"] == [
                x for x in range(4) if x != n
            ]
            used = [
                k
                for k in plan["direction"]
                if k.startswith("internal/") and F(plan["step"])
            ]
            if not used:
                results.append(None)
                continue
            assert len(used) == 1
            k = used[0]
            assert k.startswith(name + "/agree/corrected/initial/") and k.endswith(
                "/fast"
            )
            j = CORNERS.index(k.split("/")[-2])
            train = [i for i in range(8) if i % 4 != n]
            a = mats[train, t.MODES.index(mode), t.ARMS.index(arm)].sum(0)
            assert a.sum() > 0
            coef = a[j].sum() / a.sum()

            def error(x, a=a, j=j):
                return a[j, j] - 2 * x * a[j].sum() + x * x * a.sum()

            assert (
                0 <= coef <= 1 and -TOL <= error(coef) <= min(error(0), error(1)) + TOL
            )
            results.append({"key": k, "mean": float(coef), "train": train})
        result[name] = results
    return result


def rules_for(ref, constants, n):
    rules = {}
    for name, plans in ref["plans"].items():
        rec = plans[n]
        amt = F(rec["step"])
        alts = (None, *SWAPS) if name in constants else (None,)
        for swap in alts:
            code = (
                "" if swap is None else "off/" if swap == "relationOff" else swap + "/"
            ) + name
            entries = []
            for label, ratio in rec["direction"].items():
                if not amt:
                    continue
                m, a, r, sign, state, when, corner, act = label.split("/")
                g = s.GROUPS.index(f"{sign}/{state}/{when}")
                weight = float(amt * F(ratio))
                if swap and m == "internal":
                    m = swap
                    if swap == "constant":
                        row = constants[name][n]
                        assert row["key"] == label
                        weight *= row["mean"]
                entries.append((g, act, m, a, r, corner, weight))
            assert sum(e[-1] for e in entries) <= 1 + TOL
            rules[code] = entries
    assert len(rules) == 49
    return rules


def replay(doc, truth, masks, values, reply, rules, keys):
    steps = doc["steps"]
    total = np.zeros((len(rules), 24))
    counts = []
    for sched, name in enumerate(s.old.forecast.SCHEDULES):
        w = doc["prob"][sched]
        first = doc["one"][sched]
        short = values[1, :, sched]
        fast = np.clip(first + (short[1] - short[0]), 0, 1)
        second = doc["two"][sched]
        live = np.arange(64) >= (steps[:, 5] + 2)[:, None, None]
        h, f, k = np.where(
            (w[..., None] > 0) & live & ((second != first) | (fast != first))
        )
        due = steps[h, 5] + 2
        read_at = np.where((steps[h, 6] > due) & (k >= steps[h, 6]), steps[h, 6], due)
        assert (read_at <= k).all()
        later = (steps[h] <= k[:, None]).sum(1) > (steps[h] <= due[:, None]).sum(1)
        corrected = ((doc["flips"][h, f] >> 5) & 1).astype(bool)
        p = first[h, f, k]
        d = {"fast": fast[h, f, k] - p, "usual": second[h, f, k] - p}
        agree = np.sign(d["fast"]) == np.sign(d["usual"])
        groups = 4 * (~agree) + 2 * corrected + later
        counts.append(np.bincount(groups, minlength=8))
        pr = reply[sched, h, f, read_at]
        probs = np.where(corrected, pr, 1 - pr)
        which = doc["indices"][(read_at > due).astype(int), sched, h, f]
        pos = []
        masks2 = []
        for j, env in enumerate(s.old.ENVS):
            domain = slice(j * 128, (j + 1) * 128)
            for key, mask in masks.items():
                pos.append(keys.index(f"{env}/{name}/{key}"))
                masks2.append(
                    (mask[h, k] & (h // 128 == j)) * w[h, f] / mask[domain].sum()
                )
        masks2 = np.array(masks2)
        loss = (truth[h, k] - p) ** 2
        for seed in range(5):
            cache = {}
            for i, entries in enumerate(rules.values()):
                pred = p.copy()
                for g, act, m, a, r, corner, weight in entries:
                    key = (g, act, m, a, r, corner)
                    if key not in cache:
                        use = groups == g
                        if m == "constant":
                            q = 1.0
                        else:
                            if m == "probability":
                                x = y = probs[use]
                            elif m == "corrected":
                                x = y = corrected[use].astype(float)
                            else:
                                raw = doc["signals"][
                                    t.ARMS.index(a),
                                    seed,
                                    t.METHODS.index(m),
                                    which[use],
                                ]
                                x, y = ((np.tanh(raw) + 1) * 0.5).T
                                if r == "mean":
                                    x = y = (x + y) * 0.5
                            q = (x if corner[0] == "1" else 1 - x) * (
                                y if corner[1] == "1" else 1 - y
                            )
                        cache[key] = use, d[act][use] * q
                    use, change = cache[key]
                    pred[use] += change * weight
                assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
                total[i, pos] += masks2 @ (loss - (truth[h, k] - pred) ** 2) / 5
    return dict(zip(rules, total.tolist(), strict=True)), np.array(counts)


def report():
    src = t.path("5017-paired-guards.json")
    assert t.sha(src) == LOCK
    ref = json.loads(src.read_text())
    constants = training_constants(ref)
    keys = [x.split("/", 1)[1] for x in ref["keys"][:24]]
    assert ref["keys"] == [f"{p}/{k}" for p in game.PANELS for k in keys]
    rules = [rules_for(ref, constants, n) for n in range(4)]
    records = []

    def collect(i, doc, y, masks, check, folder, held=False):
        n = i + int(held) * 4
        assert n == len(records)
        path = s.transfer.duration.path(i) if held else s.head.protocol.duration.path(i)
        assert t.sha(path) == check["hash"]
        with np.load(path) as z:
            values = z["values"]
        reply, _ = (s.transfer.trial.forecast if held else s.old).inputs(i, doc)
        result, counts = replay(doc, y, masks, values, reply, rules[i], keys)
        with np.load(s.path(n)) as z:
            assert t.sha(path) == str(z["duration"])
            np.testing.assert_array_equal(counts, z["counts"])
        records.append(result)
        print("checked", n, file=sys.stderr, flush=True)

    with patch.object(s.origin, "collect", collect):
        s.origin.build(t.ROOT)
    docs, labels = s.transfer.archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        collect(i, doc, y, masks, s.transfer.duration.check(i, t.ROOT), t.ROOT, True)
    assert len(records) == 8
    scores = {
        k: np.array([r[k] for r in records]).reshape(2, 4, 24).mean(1).ravel()
        for k in records[0]
    }
    peak = 0.0
    for key, row in ref["scores"].items():
        g = scores[key]
        peak = max(
            peak, float((row["lower"] - g).max()), float((g - row["upper"]).max())
        )
    assert peak < TOL
    main = np.array([k.endswith("/all") for k in ref["keys"]])
    results = {}
    for name in constants:
        a = scores[name]
        controls = [
            "side",
            "off/" + name,
            "linearized/" + name,
            "constant/" + name,
            "direct/" + name,
        ] + [m + "/" + name.split("/", 1)[1] for m in paired.finite.EXTRA[1:]]
        comparisons = {n: scores[n] for n in controls}
        comparisons["F"] = np.array(ref["fixed"])
        wins = {k: int((a[main] > v[main] + TOL).sum()) for k, v in comparisons.items()}
        ties = {
            k: int((abs(a[main] - v[main]) <= TOL).sum())
            for k, v in comparisons.items()
        }
        simultaneous = (
            a
            > np.maximum(scores["constant/" + name], scores["linearized/" + name]) + TOL
        )
        lost = int((a[~main] < -TOL).sum())
        results[name] = {
            "wins": wins,
            "ties": ties,
            "joint": int(simultaneous[main].sum()),
            "lost": lost,
            "pass": not lost and min(wins.values()) == 8,
        }
    return {
        "run": 5018,
        "registration": REG,
        "source": LOCK,
        "constants": constants,
        "panels": records,
        "keys": ref["keys"],
        "scores": {k: v.tolist() for k, v in scores.items()},
        "maxViolation": peak,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    s.head.torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
