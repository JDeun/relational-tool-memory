"""R4908–4911. Freeze every adjusted prediction, verify timing and observation cost."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_odds_value as value
import rtm_carry_online_budget_short_budget_audit as budget
import rtm_carry_online_budget_short_odds as archived
import torch

export, pred = value.archive, value.pred
raw = archived.forecast
ROOT = pred.ROOT
SEEDS = (492001, 492002)
METHODS, CANDIDATES = archived.METHODS, archived.ARMS
SCHEDULES = raw.SCHEDULES
read_inputs = archived.inputs


def path(i):
    return ROOT / f"rtm-autoresearch-{4908 + i}-odds-forecasts.json"


def inputs(i, doc):
    with patch.object(archived, "value", value):
        return read_inputs(i, doc)


def scales(prob, flips, due, reread):
    # Never gather a filter probability from a later request.
    k = np.arange(64)
    live = k >= due[:, None, None]
    late = (reread > due)[:, None, None] & (k >= reread[:, None, None])
    clock = np.where(late, reread[:, None, None], np.where(live, due[:, None, None], k))
    assert (clock <= k).all()
    now = np.where(live, np.where((flips & 32)[..., None], prob, 1 - prob), 0.5)
    held = np.take_along_axis(now, clock, axis=-1)
    odds = archived.odds.odds
    return odds(held), odds(1 - held), held < 0.5, odds(now)


def changes(doc, t, prob):
    due = doc["steps"][:, 5] + 2
    late = doc["steps"][:, 6]
    live = np.arange(64) >= due[:, None, None]
    scale, reverse, binary, current = scales(prob, doc["flips"], due, late)
    for seed in range(5):
        delta = raw.forecasts(doc, t, seed)[:, :8] - doc["one"][t]
        assert np.max(abs(np.where(live, 0, delta))) < 1e-13
        delta = np.where(live, delta, 0.0)
        result = np.concatenate(
            [
                scale * delta,
                delta[:, [0, 1, 2, 6]],
                delta[:, :1] * np.stack([reverse, binary, current]),
            ],
            axis=1,
        )
        assert not np.where(live, 0, result).any()
        yield result


def clock_check(prob, steps, flips):
    # Forward scan. A second verification is first usable after the two-step delay.
    due = steps[:, 5] + 2
    reread = steps[:, 6]
    assert np.all((due >= 0) & (due < 64))
    hit = (flips & 32) != 0
    rules = scales(prob, flips, due, reread)
    held = np.full(hit.shape, 0.5)
    for k in range(64):
        live = (due <= k)[:, None]
        this = np.where(hit, prob[..., k], 1 - prob[..., k])
        assert np.all((~live) | ((this > 0) & (this < 1)))
        actual = np.where(live, this, 0.5)
        updated = (k == due) | ((k == reread) & (k > due))
        held[updated] = actual[updated]
        for p, rule in zip(
            (held, 1 - held, actual), (rules[0], rules[1], rules[3]), strict=True
        ):
            np.testing.assert_allclose(
                p * rule[..., k], np.minimum(p, 1 - p), atol=1e-15, rtol=0
            )
        np.testing.assert_array_equal(held < 0.5, rules[2][..., k])
    return [raw.digest(z) for z in rules]


def commitment(i, doc):
    prob, _ = inputs(i, doc)
    hashes, checks, clocks = [], [], []
    for t in range(2):
        clocks.append(clock_check(prob[t], doc["steps"], doc["flips"]))
        for step in changes(doc, t, prob[t]):
            rows = doc["one"][t] + step
            assert rows.shape == (3, 15, 256, 9, 64)
            assert rows.min() > -1e-12 and rows.max() < 1 + 1e-12
            np.testing.assert_array_equal(
                rows[:, 7], np.broadcast_to(doc["one"][t], rows[:, 7].shape)
            )
            np.testing.assert_array_equal(rows[0, [1, 4, 5, 9]], rows[1, [1, 4, 5, 9]])
            count, err = raw.common.factor.panel.prefix.audit(
                np.moveaxis(rows.reshape(45, 256, 9, 64), 0, -1),
                doc["steps"],
                doc["flips"],
            )
            assert count > 0 and err < 1e-10
            checks.append(float(err))
            hashes.append(raw.digest(rows))
    assert len(hashes) == 10
    return {
        "hashes": hashes,
        "clocks": clocks,
        "prefixMax": max(checks),
        "prob": raw.digest(doc["prob"]),
        "late": int((doc["steps"][:, 6] > doc["steps"][:, 5] + 2).sum()),
    }


def verify(i, gemma, create=False):
    d, f, cross, _ = export.load(i)
    doc = raw.combine(d, f, cross, gemma)
    with patch.object(budget, "pred", pred):
        audit = budget.audit(i)
    audit["trial"] = 4898 + i
    record = {
        "run": 4908 + i,
        "registration": value.REG,
        "source": pred.sha(value.path(i)),
        "gemma": pred.sha(export.RESULT),
        "budget": audit,
        **commitment(i, doc),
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
