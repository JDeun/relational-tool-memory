"""R8480. Freeze all delivery predictions before opening the target ledger."""

import numpy as np
import rtm_repair_memodaythird_data as data
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodaythird_grade import ARMS
from rtm_repair_memodaythird_plan import joint


def _extra(panel, sku, extra, forecast, low, high):
    """Condition only the current row, leaving the two-receipt filter intact."""
    base = forecast["filter"]
    mass = joint(panel, forecast["prior"], low, high)
    out = np.broadcast_to(base, (4, *base.shape)).copy()
    method, row = np.nonzero(extra >= 0)
    evidence = mass[row, sku[row], extra[method, row]]
    total = evidence.sum(axis=1, keepdims=True)
    if not (total > 0).all():
        raise ValueError("Impossible third diagnostic")
    out[method, row] = evidence / total
    return out


def evaluate(data, base):
    public = data.read(base)
    panel = data.panel(public)
    extra = data.read(base + 1)["extra"]
    _, streams, length, switch, low, high = data.TEST
    n = streams * length
    selected, sku = public["selected"], public["sku"]
    if (
        selected.shape != (3, n)
        or selected.dtype.kind != "b"
        or not (selected.reshape(3, streams // 4, 4, length).sum(axis=2) == 1).all()
        or sku.shape != (n,)
        or sku.dtype.kind not in "iu"
        or (sku < 0).any()
        or (sku > 3).any()
        or (panel["probes"] == sku[:, None]).any()
        or extra.shape != (3, n)
        or extra.dtype.kind != "i"
        or (extra < -1).any()
        or (extra > 3).any()
        or not np.array_equal(extra >= 0, selected)
    ):
        raise ValueError("Invalid allocation or receipt for the third diagnostic")

    train = estimate(panel, length, 1 / 32, 0.1, 0.9)
    test = estimate(panel, length, switch, low, high)
    train_extra = _extra(panel, sku, extra, train, 0.1, 0.9)
    test_extra = _extra(panel, sku, extra, test, low, high)
    choice = np.empty((len(data.MODELS), 3, n, len(ARMS)), dtype=np.int8)
    choice[..., 14] = panel["h"][np.arange(n), panel["item"]]
    choice[..., 15:19] = train_extra.argmax(axis=-1).T
    choice[..., 19:23] = test_extra.argmax(axis=-1).T
    for model, run in enumerate((base + 2, base + 3)):
        logits = data.read(run)["logits"]
        if (
            logits.shape != (3, n, 14, 4)
            or logits.dtype.kind != "f"
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Expected 14 finite four-day forecasts per order and seed")
        choice[model, ..., :14] = logits.argmax(axis=-1)

    return {
        "run": base + 4,
        "registration": data.REG,
        "sources": [data.PINS[base + k] for k in (0, 1, 2, 3)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": (
            "Backbone, training seed, stream-major order and reader. The two "
            "law-specific posterior arrays use gain, uncertainty, rotation and "
            "two probes in that order. Third receipts affect only selected orders. "
            "The test-law filter, static, noFeedback and prior use two probes."
        ),
    }, {
        "choice": choice,
        **test,
        "trainExtra": train_extra,
        "testExtra": test_extra,
    }


def report():
    return evaluate(data, 8476)


if __name__ == "__main__":
    data.io.save(data.file(8480, "policy"), *report())
