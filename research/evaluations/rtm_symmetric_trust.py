"""R787. Apply an odds-squared decision weight while preserving the observed evidence."""

import numpy as np
import rtm_regime_orders as orders
import rtm_reversible_hold as hold
import torch

from rtm_model.revision_evidence import digest

b = orders.b


def cohorts():
    novel = np.array([orders.trial.experiment.PANELS[g].startswith("novel/") for g in np.arange(2048) // 64 % 8])
    arc = b.fresh.read(orders.ROOT / "rtm-autoresearch-747-budget-evidence.json.gz")
    assert digest(arc["sealed"]) == arc["seal"]
    rows = np.asarray(orders.pop.regions.paths(arc["sealed"]["data"]))
    yield 747, rows, orders.pop.observed(arc), novel, arc["seal"]
    paths, y, ref = orders.read()
    yield 756, paths, y, novel, ref["seal"]
    paths, y, mask, seal = hold.paired()
    np.testing.assert_array_equal(novel, mask)
    yield 786, paths, y, novel, seal


def study(paths, y, novel, seal):
    a, c, d, r = np.moveaxis(paths, -1, 0)
    assert a.shape == (32, 2, 64)
    np.testing.assert_allclose(d, c + r * (a - c), rtol=0, atol=1e-10)
    weight = r**2 / (r**2 + (1 - r) ** 2)
    revised = c + weight * (a - c)
    original = (d - y[:, None, :]) ** 2
    loss = (revised - y[:, None, :]) ** 2
    delta = original - loss
    summary = hold.summarize(delta.mean(1), novel)
    gain = delta.mean((0, 2)).tolist()
    ok = summary["gain"] >= 0.0005 and summary["interval"][0] > 0 and min(gain) >= -0.0005 and summary["novel"] >= 0
    return {
        "source": seal,
        "gainOriginalSwapped": gain,
        "improvement": summary,
        "pass": ok,
        "continuous": float(original.mean()),
        "symmetric": float(loss.mean()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = {str(run): study(*args) for run, *args in cohorts()}
    b.decoder.print_report(
        {"run": 787, "newTargets": 0, "advance": all(v["pass"] for v in result.values()), "cohorts": result}
    )
