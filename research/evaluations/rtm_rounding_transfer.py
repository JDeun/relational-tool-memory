"""R5770. Score locked predictions by executing a separate native decimal operation."""

import decimal
from itertools import product

import numpy as np
import rtm_rounding_predictions as pred
from rtm_carry_online_budget_confirmation_source_frontier import store_results

LOCK = "d7e17cbdad03e4a7cbf4cc60430e6d9ac8d0fe1f"
SHA = "145911fdbd04a2df769a6983f20f13b28eec220161a6acf0abdaa07a0ce9eb5a"
DEST = pred.DEST.with_name("rtm-autoresearch-5770-rounding-transfer.json")
RATES = (0.5, 0.9, 0.99)
COLUMNS = (
    "causeError",
    "probes",
    "causeLoss",
    "targetBrier",
    "targetLoss",
    "targetAccuracy",
)
KEYS = (
    "run",
    "registration",
    "predictionLock",
    "predictionHash",
    "arms",
    "rates",
    "columns",
    "fee",
)


def target(mode, x):
    number = decimal.Decimal(x)
    value = decimal.Context(prec=16, rounding=mode).to_integral_value(number)
    bit = abs(int(value)) - abs(int(number))
    if bit not in (0, 1) or number.is_signed() != value.is_signed():
        raise ArithmeticError("Expected adjacent integer with same sign")
    return str(value), bit


def score(v, answers):
    old, current = v["pairs"].T
    assert set(zip(old, current, strict=True)) == set(product(range(8), repeat=2))
    truth = answers[current, None]
    error = (v["posterior"].argmax(axis=-1) != current[:, None]).astype(float)
    count = (v["queries"] >= 0).sum(axis=-1)
    fees = count * float(v["fee"])
    brier = ((v["forecast"] - truth) ** 2).mean(axis=-1)
    accuracy = ((v["forecast"] > 0.5) == truth).mean(axis=-1)
    per_pair = np.stack(
        [error, count, error + fees, brier, brier + fees, accuracy], axis=-1
    )
    weights = np.array([np.where(old == current, r, (1 - r) / 7) / 8 for r in RATES])
    np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=1e-14, rtol=0)
    return per_pair, weights, np.einsum("rp,pac->rac", weights, per_pair)


def report():
    v = pred.locked(pred.DEST, SHA)
    assert tuple(v["targets"]) == pred.TARGETS and tuple(v["arms"]) == pred.ARMS
    assert v["registration"] == pred.REG and float(v["fee"]) == float(pred.dev.FEE)
    rows = [target(m, x) for m, x in product(pred.dev.MODES, pred.TARGETS)]
    outputs, answers = (np.asarray(a).reshape(8, 80) for a in zip(*rows, strict=True))
    per_pair, weights, means = score(v, answers)
    changes = np.abs(v["corrupted"] - v["forecast"][:, 1]) > 1e-12
    delta = max(
        float(np.abs(v["restored"] - v["forecast"][:, 1]).max()),
        float(np.abs(v["restoredPosterior"] - v["posterior"][:, 1]).max()),
    )
    correction = bool(changes.any() and delta <= 1e-12)
    perfect = bool(np.all(per_pair[:, 1, 0] == 0) and np.all(per_pair[:, 1, 3] == 0))
    return {
        "run": 5770,
        "registration": pred.REG,
        "predictionLock": LOCK,
        "predictionHash": SHA,
        "arms": pred.ARMS,
        "rates": RATES,
        "columns": COLUMNS,
        "fee": float(v["fee"]),
        "targetCalls": len(rows),
        "adaptivePerfect": perfect,
        "correctionPass": correction,
        "correctionMaxDelta": delta,
        "changedPairs": int(changes.any(axis=1).sum()),
        "changedEntries": int(changes.sum()),
        "means": means.tolist(),
        "axes": "means=actual retention, arm, column; perPair=pair, arm, column; outputs / answers=current mode, target; weights=actual retention, pair",
        "tie": "target accuracy chooses bit 0 at probability 0.5; Brier uses full probability",
    }, {
        "means": means,
        "perPair": per_pair,
        "weights": weights,
        "outputs": outputs,
        "answers": answers,
        "pairs": v["pairs"],
        "targets": v["targets"],
        "modes": pred.dev.MODES,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
