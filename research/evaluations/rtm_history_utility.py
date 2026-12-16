"""R771. Separate posterior trust in history from its relevance to a given forecast."""

import numpy as np
import rtm_regime_orders as orders
import torch

from rtm_model.revision_evidence import digest

pop, regions = orders.pop, orders.pop.regions


def study(records, labels):
    a, b, _, r = np.moveaxis(records[:, 0], -1, 0)
    assert labels.shape == a.shape == (32, 64)
    predicted = (2 * r - 1) * (a - b) ** 2
    actual = (b - labels) ** 2 - (a - labels) ** 2
    strong = np.abs(a - b) >= 0.1
    idx = np.arange(32).reshape(2, 2, 8)
    draw = np.random.default_rng(77101).integers(0, 2, (10000, 2, 2, 8))
    panels = idx[np.arange(2)[None, :, None, None], draw, np.arange(8)].reshape(10000, 32)
    table = {}
    samples = {}
    for key, mask in (
        ("large", (r > 0.8) & strong),
        ("small", (r > 0.8) & ~strong),
        ("lowTrustLarge", (r < 0.2) & strong),
        ("intermediateLarge", (r >= 0.2) & (r <= 0.8) & strong),
    ):
        counts = mask.sum(1)
        total = counts[panels].sum(-1)
        numerator = (actual * mask).sum(1)[panels].sum(-1)
        values = np.divide(numerator, total, out=np.full(10000, np.nan), where=total > 0)
        samples[key] = values
        info = {"cases": int(mask.sum()), "scopes": int((counts > 0).sum()), "emptyDraws": int((total == 0).sum())}
        if counts.sum():
            info.update(
                expected=float(predicted[mask].mean()),
                gain=float(actual[mask].mean()),
                interval=np.nanquantile(values, [0.025, 0.975]).tolist(),
            )
        table[key] = info
    supported = all(table[k]["cases"] >= 64 and table[k]["scopes"] >= 8 for k in ("large", "small"))
    if all(table[k]["cases"] for k in ("large", "small")):
        diff = table["large"]["gain"] - table["small"]["gain"]
        ci = np.nanquantile(samples["large"] - samples["small"], [0.025, 0.975]).tolist()
        return {"groups": table, "difference": diff, "interval": ci, "pass": supported and diff >= 0.002 and ci[0] > 0}
    return {"groups": table, "pass": False}


def main():
    torch.set_num_threads(1)
    old = orders.b.fresh.read(orders.ROOT / "rtm-autoresearch-747-budget-evidence.json.gz")
    assert digest(old["sealed"]) == old["seal"]
    first = study(np.array(regions.paths(old["sealed"]["data"])), pop.observed(old))
    records, labels, _ = orders.read()
    second = study(records, labels)
    orders.b.decoder.print_report(
        {"run": 771, "cases": 4096, "747": first, "756": second, "advance": first["pass"] and second["pass"]}
    )


if __name__ == "__main__":
    main()
