"""R3294–3296. Compare trained trust on R3086 and R3246 using identical allocations."""

import json

import numpy as np
import rtm_carry_online_budget_trust as fit
import torch

data = fit.data
METHODS = fit.METHODS
assert METHODS[0] == "internal"


def read(path, rows):
    with np.load(path) as z:
        assert (
            str(z["source"]) == fit.prev.LOCK
            and tuple(z["inputs"]) == fit.request.SOURCES
        )
        np.testing.assert_array_equal(z["order"], fit.order())
        np.testing.assert_array_equal(np.sort(z["order"].ravel()), np.arange(2560))
        assert z["ordinary"].tolist() == [6, 0] and z["audit"].max() < 1e-8
        assert not z["relationOff"].any()
        for name in fit.base.FIT:
            assert z["loss_" + name].shape == (640,)
            assert np.isfinite(z["loss_" + name]).all()
            assert z["w_" + name].size == (127 if name == "mlp" else 128)
        idx = z["index"]
        np.testing.assert_array_equal(
            z["unique"][idx], rows[5:].reshape(2, 2, 256, 9, 16)
        )
        rates = {
            k: fit.ratio(torch.from_numpy(z[k][idx])).numpy()
            for k in fit.base.base.KINDS
        }
        assert (rates["relationOff"] == 0.8).all()
        rates["full"] = np.ones_like(rates["internal"])
        rates["common20"] = rates["full"] * 0.2
        assert tuple(rates) == METHODS
        return np.stack(list(rates.values())), len(z["unique"]), float(z["audit"].max())


def evaluate(d, rates):
    block = slice(5, None)
    p = d["first"][block]
    # Trial and schedule both have length two. Only the trial indexes targets.
    y = d["targets"][block, None, :, None, :]
    assert y.shape == (2, 1, 256, 1, 64)
    delta = d["second"][block] - p
    w = d["weight"][block, :, 0]
    mixed = p + rates[..., None] * delta
    assert mixed.min() >= -1e-14 and mixed.max() <= 1 + 1e-14
    gain = (((p - y) ** 2 - (mixed - y) ** 2) * w[..., None]).sum(-2)
    b = 2 * (y - p) * delta
    a = delta**2
    quadratic = np.einsum("mrtip,rtipj->mrtij", rates * w, b) - np.einsum(
        "mrtip,rtipj->mrtij", rates**2 * w, a
    )
    np.testing.assert_allclose(gain, quadratic, atol=1e-15, rtol=0)
    ref = json.loads((data.root / "rtm-autoresearch-3276-direction.json").read_text())[
        "policies"
    ]["error"]["trials"]
    records = {}
    for r, n in enumerate(data.RUNS[5:]):
        for t, s in enumerate(data.primary.SCHEDULES):
            for j, e in enumerate(data.primary.gate.prior.ENVS):
                sl = slice(128 * j, 128 * j + 128)
                for phase, m in zip(data.PHASES, d["masks"][r + 5], strict=True):
                    tag = f"{e}/{s}/{phase}"
                    vals = gain[:, r, t, sl][:, m[sl]].mean(1)
                    np.testing.assert_allclose(
                        vals[-2:], ref[str(n)]["rows"][tag][:2], atol=1e-15, rtol=0
                    )
                    records[f"{n}/{tag}"] = vals
    return records


def summary(records):
    x = np.stack([v for k, v in records.items() if k.endswith("/all")])
    safe = np.stack([v for k, v in records.items() if not k.endswith("/all")])
    assert x.shape == (8, 8) and safe.shape == (40, 8)
    mean = x.mean(0)
    wins = (x[:, 0, None] > x[:, 1:]).sum(0)
    losses = (safe < 0).sum(0)
    passed = (
        (wins >= 5).all()
        and (mean[0] > mean[1:]).all()
        and (losses[0] <= losses[1:]).all()
    )
    return {
        "mean": mean.tolist(),
        "wins": wins.tolist(),
        "losses": losses.tolist(),
        "pass": bool(passed),
    }


def report():
    d, rows = fit.inputs()
    rates, n, error = read(fit.PATH, rows)
    records = evaluate(d, rates)
    w = d["weight"][5:, :, 0]
    assert abs(w.sum() - 512) < 1e-12
    cell = d["corrected"][5:, None]
    avg = {
        str(b): (
            (rates * (w * (cell == b))).sum((1, 2, 3, 4)) / (w * (cell == b)).sum()
        ).tolist()
        for b in (0, 1)
    }
    return {
        "run": 3296,
        "weights": data.sha(fit.PATH),
        "source": fit.prev.LOCK,
        "methods": METHODS,
        "unique": n,
        "audit": error,
        "rates": avg,
        "rows": {k: v.tolist() for k, v in records.items()},
        **summary(records),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
