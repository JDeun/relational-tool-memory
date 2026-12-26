"""R5039. Independent request-level evaluation of the 186 archived policies."""

import json
import sys
from fractions import Fraction as F
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_magnitude as mag

t = mag.t
s = mag.s
REG = "77a22ec8c67d726b8a5d41df7167d22b12dddf9a"
LOCK = "780731e49d204bf0b5ea7731bfe9a39ba260e4478c99ba873a4590c6aee29cbd"
OLD = "28f973062e79fbbe977e7c7535464c0798d70484f01f3432d40e22f14988f473"
TOL = 1e-14


def weights(ref, n):
    rules = {}
    for setting, trial in ref["trials"].items():
        for policy, plans in trial["plans"].items():
            rec = plans[n]
            assert rec["held"] == n and rec["train"] == [i for i in range(4) if i != n]
            for mode, field in (("original", "step"), ("expanded", "expanded")):
                for off in (
                    (False, True) if policy.startswith("internal/") else (False,)
                ):
                    key = setting + "/" + mode + "/" + ("off/" if off else "") + policy
                    coeff = {}
                    for label, x in rec["direction"].items():
                        if off:
                            label = label.replace("internal/", "relationOff/", 1)
                        coeff[label] = float(F(x) * F(rec[field]))
                    rules[key] = coeff
    assert len(rules) == 186
    return rules


def panel(doc, truth, masks, values, reply, rules, keys):
    # Compute all forecasts first. The scorer never reads the moment matrices.
    total = np.zeros((len(rules), 24))
    steps = doc["steps"]
    for sched, name in enumerate(s.old.forecast.SCHEDULES):
        due = steps[:, 5] + 2
        w = doc["prob"][sched]
        h, f, k = np.where((w[..., None] > 0) & (np.arange(64) >= due[:, None, None]))
        read_at = np.where(
            (steps[h, 6] > due[h]) & (steps[h, 6] <= k), steps[h, 6], due[h]
        )
        assert (read_at <= k).all()
        seen = ((steps[h] > due[h, None]) & (steps[h] <= k[:, None])).any(1)
        hit = ((doc["flips"][h, f] >> 5) & 1).astype(bool)
        pr = reply[sched, h, f, read_at]
        prob = np.where(hit, pr, 1 - pr)
        assert prob.min() > 0 and prob.max() < 1
        p, q, ab, ba = [
            doc[label][sched, h, f, k] for label in ("one", "two", "ab", "ba")
        ]
        fast = np.clip(
            p + (values[1, 1, sched, h, f, k] - values[1, 0, sched, h, f, k]), 0, 1
        )
        fixed = ab + 0.8 * (q - ab)
        odds = p + np.minimum(1 - prob, prob) / prob * (fixed - p)
        actions = {
            "usual": q,
            "fast": fast,
            "cause": ba,
            "outcome": ab,
            "fixed": fixed,
            "odds": odds,
        }
        agree = ((q > p) & (fast > p)) | ((q < p) & (fast < p))
        code = 4 * (~agree) + 2 * hit + seen
        large = abs(ba - p) > abs(ab - p) + 1e-10
        ix = doc["indices"][(read_at > due[h]).astype(int), sched, h, f]
        target = truth[h, k]
        positions = []
        sample = []
        for j, env in enumerate(("usual", "shifted")):
            for key, mask in masks.items():
                positions.append(keys.index(f"{env}/{name}/{key}"))
                sample.append(
                    w[h, f]
                    * (mask[h, k] & (h // 128 == j))
                    / mask[j * 128 : (j + 1) * 128].sum()
                )
        sample = np.stack(sample)
        for seed in range(5):
            cache = {}
            for i, params in enumerate(rules.values()):
                pred = p.copy()
                used = np.zeros_like(p)
                for label, coef in params.items():
                    if not coef:
                        continue
                    if label not in cache:
                        method, arm, mode, *branch, corner, action = label.split("/")
                        use = code == s.GROUPS.index("/".join(branch[-3:]))
                        if len(branch) == 4:
                            assert branch[0] in ("cause", "other")
                            use &= large if branch[0] == "cause" else ~large
                        else:
                            assert len(branch) == 3
                        if method == "probability":
                            x = y = prob[use]
                        elif method == "corrected":
                            x = y = hit[use].astype(float)
                        else:
                            z = doc["signals"][
                                t.ARMS.index(arm),
                                seed,
                                t.METHODS.index(method),
                                ix[use],
                            ]
                            x, y = ((np.tanh(z) + 1) * 0.5).T
                            if mode == "mean":
                                x = y = (x + y) / 2
                        v = (x if corner[0] == "1" else 1 - x) * (
                            y if corner[1] == "1" else 1 - y
                        )
                        cache[label] = use, v, v * (actions[action][use] - p[use])
                    use, v, delta = cache[label]
                    pred[use] += coef * delta
                    used[use] += coef * v
                assert used.min() >= 0 and used.max() <= 1 + TOL
                assert pred.min() >= -1e-10 and pred.max() <= 1 + 1e-10
                total[i, positions] += (
                    sample @ ((target - p) ** 2 - (target - pred) ** 2) / 5
                )
    return dict(zip(rules, total.tolist(), strict=True))


def report():
    src = t.path("5038-branch-step.json")
    before = t.path("5018-paired-replay.json")
    assert t.sha(src) == LOCK and t.sha(before) == OLD
    ref = json.loads(src.read_text())
    baseline = json.loads(before.read_text())
    assert ref["keys"] == baseline["keys"]
    keys = [k.split("/", 1)[1] for k in ref["keys"][:24]]
    records = []

    def collect(i, doc, y, masks, check, folder, held=False):
        n = i + int(held) * 4
        assert n == len(records)
        path = s.transfer.duration.path(i) if held else s.head.protocol.duration.path(i)
        assert t.sha(path) == check["hash"]
        with np.load(path) as z:
            values = z["values"]
        reply, _ = (s.transfer.trial.forecast if held else s.old).inputs(i, doc)
        records.append(panel(doc, y, masks, values, reply, weights(ref, i), keys))
        print("panel", n, file=sys.stderr, flush=True)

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
    peak = repeated = 0.0
    for k, v in scores.items():
        setting, mode, name = k.split("/", 2)
        limits = ref["trials"][setting]["scores"][mode][name]
        peak = max(
            peak, float((limits["lower"] - v).max()), float((v - limits["upper"]).max())
        )
        if (setting, mode) == ("two", "original"):
            repeated = max(repeated, float(abs(v - baseline["scores"][name]).max()))
    assert peak < TOL and repeated < TOL
    prior = t.path("5017-paired-guards.json")
    assert t.sha(prior) == ref["source"]
    fixed = np.array(json.loads(prior.read_text())["fixed"])
    whole = np.array([k.endswith("/all") for k in ref["keys"]])
    results = {}
    for key, g in scores.items():
        setting, mode, name = key.split("/", 2)
        if not name.startswith("internal/"):
            continue
        controls = ["side", "off/" + name] + [
            m + "/" + name.split("/", 1)[1] for m in ("direct", "relationOff", "untied")
        ]
        compare = {k: scores[f"{setting}/{mode}/{k}"] for k in controls}
        compare["F"] = fixed
        wins = {k: int((g[whole] > v[whole] + TOL).sum()) for k, v in compare.items()}
        ties = {
            k: int((abs(g[whole] - v[whole]) <= TOL).sum()) for k, v in compare.items()
        }
        losses = [
            k
            for k, v in zip(ref["keys"], g, strict=True)
            if not k.endswith("/all") and v < -TOL
        ]
        results[key] = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "gain": float(g[whole].mean()),
            "pass": not losses and min(wins.values()) == 8,
        }
    assert len(results) == 36
    return {
        "run": 5039,
        "registration": REG,
        "source": LOCK,
        "original": OLD,
        "keys": ref["keys"],
        "panels": records,
        "scores": {k: v.tolist() for k, v in scores.items()},
        "results": results,
        "violation": peak,
        "replayError": repeated,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    s.head.torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
