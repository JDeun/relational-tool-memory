"""R2031. Compare frozen readout substitutions, paired by history."""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability_collapse as fit
import rtm_carry_delivery_reliability_reuse as reuse
import torch

REFERENCE = fit.PATH.with_name("rtm-autoresearch-2027-reliability-residual-trial.json")
BASELINE = "5e1f528e850215de2fe038ee0c489614d88b90bfdebc8fb7f4dc75904321718f"


def restore(lock):
    sha = reuse.trial.sha
    assert (
        sha(fit.PATH) == lock
        and sha(fit.train.PATH) == fit.LOCK
        and sha(REFERENCE) == BASELINE
    )
    batch, held, _, weight, _ = fit.model.inputs()
    x = batch[0][batch[-1]]
    mass = weight[None, :, None].expand_as(batch[-1])[batch[-1]]
    u, state, keep, valid = held
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == fit.LOCK and 0 <= float(f["error"]) < 1e-10
        c, rank, _ = fit.distill(x.numpy(), f["teacher"], mass.numpy())
        assert int(f["rank"]) == rank
        coeff = f["coefficients"]
        np.testing.assert_allclose(c, coeff[1], rtol=1e-6, atol=1e-7)
        s = torch.from_numpy(f["scores"])
        assert not s[:, ~valid].any()
        for i in range(2):
            direct = fit.bilinear(u[valid], torch.from_numpy(coeff[i]))
            torch.testing.assert_close(direct, s[i, valid], atol=1e-10, rtol=0)
        p = fit.train.direct.project(state, s, keep).numpy()
        np.testing.assert_array_equal(p, f["forecast"])
    with np.load(fit.train.PATH, allow_pickle=False) as f:
        internal = f["forecast"][0]
    return np.concatenate([p, internal[None], keep.numpy()[None]])


def row(delta, distance, baseline, draws):
    n = len(delta)
    assert (
        n == len(distance) == len(baseline) == draws.shape[1] and (distance >= 0).all()
    )
    assert np.all(abs(delta) <= 2 * distance + 1e-12)
    gain = delta.mean(-1)
    interval = np.quantile(draws @ gain / n, [0.025, 0.975]).tolist()
    amt = distance.mean()
    return {
        "gain": float(gain.mean()),
        "bounds": interval,
        "equivalent": bool(interval[0] > -5e-5 and interval[1] < 5e-5),
        "absolute": float(amt),
        "relative": float(amt / baseline.mean()),
        "bound": float(2 * amt),
    }


def report(lock):
    pred = restore(lock)
    y, _ = reuse.trial.trial.evidence()
    draws = reuse.trial.prior.paired.draws()
    risk = reuse.trial.trial.average((pred - y) ** 2, reuse.W).reshape(4, 384, 64)
    distance = reuse.trial.trial.average(abs(pred - pred[2]), reuse.W).reshape(
        4, 384, 64
    )
    prev = json.loads(REFERENCE.read_text())["cases"]["mixture"]["brier"]
    assert abs(risk[2].mean() - prev["internal"]) < 1e-13
    rows = {}
    for i, name in enumerate(("mixed", "distilled")):

        def estimate(ix, i=i):
            return row(
                risk[i, ix] - risk[2, ix],
                distance[i, ix],
                distance[-1, ix],
                draws[:, ix],
            )

        rows[name] = {
            "overall": estimate(slice(None)),
            "brier": float(risk[i].mean()),
            "panels": [estimate(slice(j, j + 128)) for j in (0, 128, 256)],
        }
    r = rows["distilled"]
    return {
        "run": 2031,
        "source": lock,
        "prior": BASELINE,
        "development": True,
        "newTargets": 0,
        "rows": rows,
        "predictionMet": r["overall"]["relative"] < 0.1
        and all(p["equivalent"] for p in r["panels"])
        and r["overall"]["absolute"] < rows["mixed"]["overall"]["absolute"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
