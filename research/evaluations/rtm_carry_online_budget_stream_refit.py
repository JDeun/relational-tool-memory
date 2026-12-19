"""R5373. Learn trust on the archived panel with matched verification allocation."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_observation_order as joint
import rtm_carry_online_budget_stream_training as weights
import torch

prior, risk, f = joint.prior, joint.risk, joint.f
REG = "5fbf9ae4d750822d820fc8f59bcb40bdae4f15df"
LOCKS = [
    "261ca89ff61bdb66d6edf380a3dbb3c6b357339c71937a3ff96f7656231837b4",
    "fbe4650cc9d1c0830fb028729d1b47f2ab78c050037a26db4b0153ca84b730ba",
    "8004f4867996909b5d22166bb397c5679c705c4a7965d87f658999f5c8cfa0ca",
    "b8dc887436d65e71676e21e77fffc16eef0b6aceaacbdfb9d80cb56e23237272",
]


def load():
    panels = []
    for i, lock in enumerate(LOCKS):
        src = weights.path(i)
        assert f.pred.sha(src) == lock
        with np.load(src) as z:
            assert z["run"] == 5369 + i and str(z["scores"]) == weights.SCORES[i]
            assert z["methods"].tolist() == ["long", "disagreement"]
            panels.append(z["weights"])
    panel = np.stack(panels)
    assert panel.shape == (4, 2, 2, 256, 9) and (panel >= 0).all()
    np.testing.assert_allclose(
        panel.reshape(4, 2, 2, 8, -1).sum(-1), 16, atol=1e-12, rtol=0
    )
    return panel


def allocate(panel, mass, h, b):
    if (
        panel.ndim != 3
        or panel.shape[0] != 2
        or mass.shape != panel.shape[1:] + (3,)
        or (panel < 0).any()
        or (mass < 0).any()
    ):
        raise ValueError("Invalid allocation")
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1e-14)
    return (panel[:, h, b, None] * mass[h, b]).transpose(0, 2, 1)


def pooled(stats):
    return np.stack([prior.OrderTrust(s).rates.numpy() for s in stats])


def benefit(stats, before, after):
    a, b = stats.transpose(1, 0, 2)
    return ((after - before) * (2 * b - (after + before) * a)).sum(-1)


@torch.no_grad()
def report(observe=None, collect=None):
    module = joint.bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    ref = joint.prior_data()
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    panel = load()
    tables = prior.pair.prior.calibration()
    params = prior.pair.calibrate(tables)
    stats = np.zeros((2, 4, 2, 24))
    diff = 0.0
    n = 0
    with patch.object(prior.pair.prior, "calibration", return_value=tables):
        for (i, t, seed), (obs, ctx, variants, y, w) in prior.training_panels(
            src, module.restore(data), grouped=True
        ):
            assert n == i * 10 + t * 5 + seed
            h, b, _ = obs[0]
            masses = []
            for e, env in enumerate(risk.ENVS):
                original, paths, _ = tables[env + "/" + f.SCHEDULES[t] + "/initial"]
                sl = slice(i * 128, (i + 1) * 128)
                diff = max(
                    diff,
                    float(
                        abs(
                            panel[i, 0, t, 128 * e : 128 * (e + 1)] - original[sl]
                        ).max()
                    ),
                )
                p, m = prior.base.decisions(paths, *params, seed, sl)
                masses.append(prior.mass(p[1], m[1], np.mean(prior.base.RATES)))
            both = allocate(panel[i, :, t], np.concatenate(masses), h, b)
            diff = max(diff, float(abs(both[0] - w).max()))
            assert diff < 1e-12, diff
            for u, z in enumerate(variants):
                key, mu = prior.features(ctx, torch.from_numpy(z))
                for r in range(3):
                    for a in range(2):
                        contribution = prior.moments(
                            key[r].numpy(), z[r], mu[0].numpy(), y, both[a, r]
                        )
                        stats[a, u] += contribution
                        if observe is not None:
                            observe(i, a, u, contribution)
            if collect is not None:
                collect(
                    i,
                    t,
                    seed,
                    obs,
                    ctx,
                    variants,
                    y,
                    src[2][i][1],
                    panel[i, 1, t],
                    tables,
                    params,
                )
            n += 1
    assert n == 40
    rates = np.stack([pooled(x) for x in stats])
    baseline = np.asarray(ref["moments"])
    error = max(
        float(abs(stats[0] - baseline).max()),
        float(abs(rates[0] - pooled(baseline)).max()),
    )
    assert error < 1e-10, error
    return {
        "run": 5373,
        "registration": REG,
        "train": src[-1],
        "sources": [joint.bound.LOCK, module.LOCK, *LOCKS],
        "methods": ["long", "disagreement"],
        "arms": ["internal", "common", "direct", "other"],
        "moments": stats.tolist(),
        "rates": rates.tolist(),
        "changes": (abs(rates[1] - rates[0]) > 0.01).sum(-1).tolist(),
        "benefit": [benefit(s, *rates).tolist() for s in stats],
        "allocationError": diff,
        "error": error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
