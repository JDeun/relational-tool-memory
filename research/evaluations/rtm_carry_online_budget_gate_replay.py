"""R5050. Replay frozen temporal gates on individual archived forecast paths."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_magnitude as mag

t = mag.t
s = mag.s

REG = "703ac24315383cb2212ef0125198a25943f1b009"
LOCK = "344865cc8c11ecb719ccd3796cd157322c137e82b9619842e2757eeab553213d"
METHODS = ("internal", "direct", "relationOff", "linearized", "mlp", "untied")


def weights(ref, n):
    result = {}
    for a, arm in enumerate(t.ARMS):
        for mode in ref["scores"][arm]:
            fit = mode if mode in ref["weights"][arm] else "internal"
            fold = ref["weights"][arm][fit][n]
            assert fold["held"] == [n, n + 4] and fold["trained"] == [
                j for j in range(8) if j % 4 != n
            ]
            use = (
                "relationOff"
                if mode == "off"
                else mode
                if mode in METHODS
                else "internal"
            )
            result[arm + "/" + mode] = (
                a,
                METHODS.index(use),
                mode,
                np.array(fold["weights"]),
            )
    assert len(result) == 33
    return result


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

        refreshed = read_at > due[h]
        prior = reply[sched, h, f, due[h]]
        initial_prob = np.where(hit, prior, 1 - prior)
        common = np.column_stack(
            (
                np.ones(len(p)),
                hit,
                seen,
                refreshed,
                agree,
                2 * prob - 1,
                prob - initial_prob,
            )
        )
        start = doc["indices"][0, sched, h, f]
        alternatives = np.column_stack([p, *actions.values()])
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
            for i, (a, m, mode, theta) in enumerate(rules.values()):
                r = np.tanh(doc["signals"][a, seed, m])
                initial = r[start]
                current = r[ix]
                if mode in ("substituteCurrent", "current"):
                    initial = current
                if mode in ("initial", "dropChange"):
                    current = initial
                x = np.column_stack([common, initial, current - initial])
                logits = np.zeros_like(alternatives)
                logits[:, 1:] = x @ theta
                scores = np.exp(logits - logits.max(1, keepdims=True))
                pred = (scores * alternatives).sum(1) / scores.sum(1)
                assert 0 <= pred.min() <= pred.max() <= 1
                total[i, positions] += (
                    sample @ ((p - target) ** 2 - (pred - target) ** 2) / 5
                )
    return {name: row.tolist() for name, row in zip(rules, total, strict=True)}


def report():
    src = t.path("5049-gate-fit.json")
    assert t.sha(src) == LOCK
    ref = json.loads(src.read_text())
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

    peak = 0.0
    for key, means in scores.items():
        arm, mode = key.split("/")
        expected = ref["scores"][arm][mode]
        peak = max(
            peak,
            float(abs(means - expected["means"]).max()),
            float(abs(np.array([r[key] for r in records]) - expected["panels"]).max()),
        )
    assert peak < 1e-12
    main = np.array([k.endswith("/all") for k in ref["keys"]])
    fixed = np.array(json.loads(t.path("5017-paired-guards.json").read_text())["fixed"])
    checks = {}
    for arm in t.ARMS:
        current = scores[arm + "/internal"]
        controls = {
            k.split("/")[1]: v
            for k, v in scores.items()
            if k.startswith(arm + "/") and k != arm + "/internal"
        }
        controls["F"] = fixed
        wins = {
            k: int((current[main] > v[main] + 1e-14).sum()) for k, v in controls.items()
        }
        losses = [
            k
            for k, v in zip(ref["keys"], current, strict=True)
            if not k.endswith("/all") and v < -1e-14
        ]
        ok = min(wins.values()) == 8 and not losses
        result = ref["results"][arm]
        assert (
            wins == result["wins"]
            and losses == result["losses"]
            and ok == result["pass"]
        )
        checks[arm] = {"wins": wins, "losses": losses, "pass": ok}
    return {
        "run": 5050,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
        "panels": records,
        "means": {k: v.tolist() for k, v in scores.items()},
        "peak": peak,
        "checks": checks,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    s.head.torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
