"""R8494. Freeze all delivery predictions before opening the target ledger."""

import numpy as np
import rtm_repair_memodayveto_data as data
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodaythird_policy import _extra
from rtm_repair_memodayveto_grade import ARMS


def _veto(two, three, posterior):
    """Choose between the proposed days. An exact tie uses the latest receipt."""
    rows = np.arange(len(posterior))
    return np.where(posterior[rows, three] >= posterior[rows, two], three, two)


def evaluate(data, base):
    public = data.read(base)
    panel = data.panel(public)
    extra = data.read(base + 1)["extra"]
    _, streams, length, switch, low, high = data.TEST
    n = streams * length
    selected, sku = public["selected"][:1], public["sku"]
    if (
        selected.shape != (1, n)
        or selected.dtype.kind != "b"
        or not (selected.reshape(1, streams // 4, 4, length).sum(axis=2) == 1).all()
        or sku.shape != (n,)
        or sku.dtype.kind not in "iu"
        or (sku < 0).any()
        or (sku > 3).any()
        or (panel["probes"] == sku[:, None]).any()
        or extra.shape != (1, n)
        or extra.dtype.kind != "i"
        or (extra < -1).any()
        or (extra > 3).any()
        or not np.array_equal(extra >= 0, selected)
    ):
        raise ValueError("Invalid allocation or receipt for the third diagnostic")

    train = estimate(panel, length, 1 / 32, 0.1, 0.9)
    test = estimate(panel, length, switch, low, high)
    # The shared helper stores the two-probe baseline last and gain allocation first.
    train_extra = _extra(panel, sku, extra, train, 0.1, 0.9)[[3, 0]]
    test_extra = _extra(panel, sku, extra, test, low, high)[[3, 0]]
    choice = np.empty((len(data.MODELS), 3, n, len(ARMS)), dtype=np.int8)
    choice[..., 19] = panel["h"][np.arange(n), panel["item"]]
    choice[..., 20:22] = train_extra.argmax(axis=-1).T
    choice[..., 22:24] = test_extra.argmax(axis=-1).T
    for model, run in enumerate((base + 2, base + 3)):
        logits = data.read(run)["logits"]
        if (
            logits.shape != (3, n, 22, 4)
            or logits.dtype.kind != "f"
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Expected 22 finite four-day forecasts per order and seed")
        predicted = logits.argmax(axis=-1)
        choice[model, ..., :19] = predicted[..., :19]
        choice[model, ..., 25:] = predicted[..., 19:]
    choice[..., 24] = _veto(choice[..., 2], choice[..., 1], train_extra[1])

    return {
        "run": base + 4,
        "registration": data.REG,
        "sources": [data.PINS[base + k] for k in (0, 1, 2, 3)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": (
            "Backbone, training seed, stream-major order and reader. The two "
            "law-specific posterior arrays store two probes then three probes "
            "for the gain allocation. Only the selected orders see a third receipt. "
            "The test-law filter, static, noFeedback and prior use two probes."
        ),
    }, {
        "choice": choice,
        **test,
        "trainExtra": train_extra,
        "testExtra": test_extra,
    }


def report():
    return evaluate(data, 8490)


if __name__ == "__main__":
    data.io.save(data.file(8494, "policy"), *report())
