"""R5115–5118. Freeze decisions after the answer, then after the next observation."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_fit as fit
import rtm_carry_online_budget_odds_forecasts as old
import rtm_carry_online_budget_wait_duration as duration
import torch

value = duration.value
export, pred = value.archive, value.pred
raw, budget, archived = old.raw, old.budget, old.archived
ROOT = pred.ROOT
CANDIDATES, SCHEDULES = raw.CANDIDATES, raw.SCHEDULES
SEEDS = (512401, 512402)
LEARNED = fit.FIT + fit.SWAPS
METHODS = (
    *LEARNED,
    "first",
    "waitF",
    "waitOdds",
    "waitOutcome",
    "F",
    "odds",
    "immediate",
)
WEIGHTS = ROOT / "rtm-autoresearch-5056-gate-conditional.json"
LOCK = "8a2e1b20d43ee82a90f9477af7b118b2f265fc7cce294a01474784ad3fb10b2d"
assert len(METHODS) == 18 and METHODS[0] == "internal" and len(LEARNED) == 11


def path(i):
    return ROOT / f"rtm-autoresearch-{5115 + i}-wait-forecasts.json"


def inputs(i, doc):
    with patch.object(archived, "value", value):
        return archived.inputs(i, doc)


def coefficients(i):
    assert pred.sha(WEIGHTS) == LOCK
    learned = json.loads(WEIGHTS.read_text())
    out = {}
    for a, arm in enumerate(CANDIDATES):
        for mode in LEARNED:
            source = "internal" if mode in fit.SWAPS else mode
            fold = learned["weights"][arm][source][i]
            assert fold["held"] == [i, i + 4] and fold["trained"] == [
                k for k in range(8) if k % 4 != i
            ]
            out[a, mode] = np.array(fold["weights"])
    return out


def changes(doc, t, prob, values, weights):
    # Compute only observable times. A later read is never used before its timestamp.
    steps = doc["steps"]
    due = steps[:, 5] + 2
    h, f, k = np.where(
        np.broadcast_to(np.arange(64) >= due[:, None, None], (256, 9, 64))
    )
    fresh = (steps[h, 6] > due[h]) & (steps[h, 6] <= k)
    seen = ((steps[h] > due[h, None]) & (steps[h] <= k[:, None])).any(1)
    assert not (fresh & ~seen).any()
    updated = fresh | seen
    at = np.where(fresh, steps[h, 6], due[h])
    assert (at <= k).all()
    hit = (doc["flips"][h, f] & 32) != 0
    first_prob, now = [
        np.where(hit, prob[h, f, j], 1 - prob[h, f, j]) for j in (due[h], at)
    ]
    assert now.min() > 0 and now.max() < 1
    p, q, ba, ab = [doc[key][t, h, f, k] for key in ("one", "two", "ba", "ab")]
    fast = np.clip(p + (values[1, 1, t, h, f, k] - values[1, 0, t, h, f, k]), 0, 1)
    F = ab + 0.8 * (q - ab)
    odds = p + np.minimum(1, (1 - now) / now) * (F - p)
    diff = np.column_stack((q, fast, ba, ab, F, odds)) - p[:, None]
    agree = ((q > p) & (fast > p)) | ((q < p) & (fast < p))
    common = np.column_stack(
        (np.ones_like(p), hit, seen, fresh, agree, 2 * now - 1, now - first_prob)
    )
    initial = doc["indices"][0, t, h, f]
    current = doc["indices"][fresh.astype(int), t, h, f]
    # Group identical observables only to factor out repeated softmax evaluations.
    _, keep, inv = np.unique(
        np.column_stack((common, initial, current)),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    inv = inv.ravel()
    np.testing.assert_array_equal(common[keep][inv], common)
    assert np.array_equal(initial[keep][inv], initial) and np.array_equal(
        current[keep][inv], current
    )
    indices = [initial[keep], current[keep]]
    for seed in range(5):
        out = np.zeros((3, len(METHODS), 256, 9, 64))

        def put(arm, mode, delta, wait=True, out=out):
            out[arm, METHODS.index(mode), h, f, k] = (
                np.where(updated, delta, 0) if wait else delta
            )

        for a in range(3):
            for mode in LEARNED:
                method = (
                    "relationOff"
                    if mode == "off"
                    else mode
                    if mode in fit.data.METHODS
                    else "internal"
                )
                signal = np.tanh(
                    doc["signals"][a, seed, fit.data.METHODS.index(method)]
                )
                z0, z1 = [signal[j] for j in indices]
                if mode in ("current", "substituteCurrent"):
                    z0 = z1
                if mode in ("initial", "dropChange"):
                    z1 = z0
                obs = np.column_stack((common[keep], z0, z1 - z0))
                logits = obs @ weights[a, mode]
                logits = np.column_stack((np.zeros(len(logits)), logits))
                scores = np.exp(logits - logits.max(1, keepdims=True))
                dist = scores[:, 1:] / scores.sum(1, keepdims=True)
                delta = (dist[inv] * diff).sum(1)
                put(a, mode, delta)
                if mode == "internal":
                    put(a, "immediate", delta, False)
            for mode, adjusted in (
                ("F", F),
                ("odds", odds),
                ("waitF", F),
                ("waitOdds", odds),
                ("waitOutcome", ab),
            ):
                put(a, mode, adjusted - p, mode.startswith("wait"))
        yield out


def commitment(i, doc, values):
    prob, _ = inputs(i, doc)
    weights = coefficients(i)
    hashes, checks, clocks = [], [], []
    retained = METHODS.index("first")
    for t in range(2):
        clocks.append(old.clock_check(prob[t], doc["steps"], doc["flips"]))
        for delta in changes(doc, t, prob[t], values, weights):
            rows = doc["one"][t] + delta
            assert rows.shape == (3, 18, 256, 9, 64)
            assert rows.min() > -1e-12 and rows.max() < 1 + 1e-12
            assert not delta[:, retained].any()
            np.testing.assert_array_equal(rows[0, retained:-1], rows[1, retained:-1])
            np.testing.assert_array_equal(rows[1, retained:-1], rows[2, retained:-1])
            count, err = raw.common.factor.panel.prefix.audit(
                np.moveaxis(rows.reshape(54, 256, 9, 64), 0, -1),
                doc["steps"],
                doc["flips"],
            )
            assert count > 0 and err < 1e-10
            hashes.append(raw.digest(rows))
            checks.append(float(err))
    assert len(hashes) == 10
    return {
        "hashes": hashes,
        "clocks": clocks,
        "prefixMax": max(checks),
        "prob": raw.digest(doc["prob"]),
        "late": int((doc["steps"][:, 6] > doc["steps"][:, 5] + 2).sum()),
        "weights": LOCK,
    }


def verify(i, gemma, create=False):
    d, f, cross, _ = export.load(i)
    doc = raw.combine(d, f, cross, gemma)
    with patch.object(budget, "pred", pred):
        audit = budget.audit(i)
    audit["trial"] = 5101 + i
    record = {
        "run": 5115 + i,
        "registration": value.REG,
        "source": pred.sha(value.path(i)),
        "gemma": pred.sha(export.RESULT),
        "budget": audit,
        "duration": pred.sha(duration.path(i)),
        **commitment(i, doc, duration.verify(i)),
    }
    assert audit["laterHistories"] == record["late"]
    if create:
        with path(i).open("x") as out:
            print(
                json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=out
            )
    assert record == json.loads(path(i).read_text())
    return doc, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    torch.set_num_threads(1)
    gemma, meta = export.verify()
    assert meta["sha256"] == pred.sha(export.RESULT)
    for j, scores in enumerate(gemma):
        _, result = verify(j, scores, args.create)
        print(j, result["prefixMax"], pred.sha(path(j)), flush=True)
