"""R8508. Lock 36 predictions before unblinding tool and delivery states."""

import numpy as np
import rtm_repair_memodaymix_data as data
from rtm_repair_memodayecho_policy import _veto
from rtm_repair_memodaymix_filter import HELD, forecast
from rtm_repair_memodaymix_grade import ARMS


def evaluate(data, base, *, lookup=None):
    read = data.read if lookup is None else lookup
    public = read(base)
    panel = data.panel(public)
    frozen = read(base + 1)
    extra = frozen["extra"]
    route = frozen.get("route")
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

    _, train_extra, w, f = forecast(panel, sku, extra, length, route=route)
    test, test_extra, _, _ = forecast(
        panel, sku, extra, length, (switch, low, high), HELD, route=route
    )
    np.testing.assert_array_equal(frozen["trust"], w)
    np.testing.assert_array_equal(frozen["fixed"], f)
    choice = np.empty((len(data.MODELS), 3, n, len(ARMS)), dtype=np.int8)
    choice[..., 25] = panel["h"][np.arange(n), panel["item"]]
    choice[..., 26:29] = train_extra.argmax(axis=-1).T
    choice[..., 29:32] = test_extra.argmax(axis=-1).T
    for model, run in enumerate((base + 2, base + 3)):
        logits = read(run)["logits"]
        if (
            logits.shape != (3, n, 28, 4)
            or logits.dtype.kind != "f"
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Invalid 28-column capture")
        predicted = logits.argmax(axis=-1)
        choice[model, ..., :25] = predicted[..., :25]
        choice[model, ..., 33:] = predicted[..., 25:]
    choice[..., 32] = _veto(choice[..., 2], choice[..., 1], train_extra[1])
    return {
        "run": base + 4,
        "registration": data.REG,
        "sources": [data.PINS[base + k] for k in range(4)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": "Order within stream after backbone and seed. Training and test laws each provide two reads, adaptive source and fixed-prior source. Test calibration is not used for learned readers. Source and order filters are separate.",
    }, {"choice": choice, **test, "trainExtra": train_extra, "testExtra": test_extra}


def report():
    return evaluate(data, 8504)


if __name__ == "__main__":
    data.io.save(data.file(8508, "policy"), *report())
