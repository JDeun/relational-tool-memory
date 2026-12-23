"""R8501. Freeze choices from public observations and a known stale-response rate."""

import numpy as np
from rtm_repair_memodayecho_grade import ARMS
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodaythird_plan import joint


def _extra(panel, sku, extra, forecast, low, high):
    """Marginalize the unseen 50% archive substitution before conditioning."""
    rows = np.arange(len(sku))
    base = forecast["filter"]
    fresh = joint(panel, forecast["prior"], low, high)[rows, sku]
    mixed = 0.5 * fresh
    mixed[rows, panel["h"][rows, sku]] += 0.5 * base
    np.testing.assert_allclose(mixed.sum(axis=(1, 2)), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mixed.sum(axis=1), base, atol=1e-12, rtol=0)

    # A third reply is evidence for this order only. Future priors still
    # use the two regular probes and the delayed day.
    out = base.copy()
    received = np.flatnonzero(extra[0] >= 0)
    evidence = mixed[received, extra[0, received]]
    total = evidence.sum(axis=1, keepdims=True)
    if not (total > 0).all():
        raise ValueError("Impossible third diagnostic under the mixture")
    out[received] = evidence / total
    return np.stack((base, out))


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
    train_extra = _extra(panel, sku, extra, train, 0.1, 0.9)
    test_extra = _extra(panel, sku, extra, test, low, high)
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
            "Both posterior controls integrate a 50% chance of returning the "
            "archive. The test-law filter, static, noFeedback and prior use two probes."
        ),
    }, {
        "choice": choice,
        **test,
        "trainExtra": train_extra,
        "testExtra": test_extra,
    }


def report():
    import rtm_repair_memodayecho_data as data

    return evaluate(data, 8497)


if __name__ == "__main__":
    import rtm_repair_memodayecho_data as data

    data.io.save(data.file(8501, "policy"), *report())
