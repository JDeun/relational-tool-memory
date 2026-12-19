"""R5314. Estimate reliability from the change in support for an observed check."""

import json

import numpy as np
import rtm_carry_online_budget_observation_order as joint
import torch

from research.runtime.rtm_change_trust import ChangeTrust, bins, moments

REG = "2386e42c030914473477dff5bdb3487b0166ac4e"
LOCK = "533bafc5b0dd0a351783194e413127fba9f6fc6dd9ada9a219a120f364340513"
prior, risk, f, base = joint.prior, joint.risk, joint.f, joint.base
NAMES = (
    "change",
    "direct",
    "other",
    "off",
    "bilinear",
    "sham",
    "static",
    "raw",
    "prior",
    "priorDirect",
    "priorOther",
    "first",
    "odds",
    "F",
)


def train(gate, ref):
    module = joint.bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    stats = [torch.zeros((2, n), dtype=torch.float64) for n in (24, 72)]
    panels = 0
    for obs, ctx, variants, y, weights in prior.training_panels(
        src, module.restore(data)
    ):
        fixed = torch.from_numpy(obs[5])
        keys = bins(torch.from_numpy(obs[3]), fixed)
        z = gate(ctx, torch.from_numpy(variants[1]))
        for j, k in enumerate(keys):
            stats[j] += moments(
                k,
                stats[j].shape[1],
                z,
                fixed,
                torch.from_numpy(y),
                torch.from_numpy(weights),
            )
        panels += 1
    assert panels == 40
    torch.testing.assert_close(
        stats[0], stats[1].reshape(2, 24, 3).sum(-1), rtol=1e-11, atol=1e-12
    )
    return stats


def forecast(obs, raw, models, gates):
    fixed = torch.from_numpy(obs[5])
    shared = torch.from_numpy(obs[3])
    ctx = prior.context(shared)
    static, change = bins(shared, fixed)
    z = torch.from_numpy(raw)
    current = [gates[0](ctx, z[:, r]) for r in (0, 2, 4, 1, 8, 3, 9)]
    tuned = [models[1](change, fixed, v) for v in current]
    previous = [gates[u](ctx, z[:, r]) for u, r in enumerate(joint.VARIANTS)]
    # Slot 7 first verifies the common R5308 baseline. Its scores are then
    # replaced by the locked R5311 comparator, never used for prediction.
    return torch.stack(
        [
            *tuned[:6],
            models[0](static, fixed, current[0]),
            previous[1],
            previous[0],
            previous[2],
            previous[3],
            z[:, 5],
            z[:, 6],
            z[:, 7],
            tuned[-1],
        ],
        1,
    ).numpy()


@torch.no_grad()
def report():
    ref = joint.prior_data()
    path = f.ROOT / "rtm-autoresearch-5311-raw-observation.json"
    assert f.pred.sha(path) == LOCK
    raw = json.loads(path.read_text())
    path = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert (
        f.pred.sha(path)
        == "98d4351b090934928d658e9dd1cc9296898f749e5439509205ec6f55266b51ee"
    )
    ceiling = json.loads(path.read_text())
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    stats = train(gates[0], ref)
    models = [ChangeTrust(s) for s in stats]
    src = risk.load(False)
    study = joint.Study(models, gates, src, predictor=forecast)
    replay = prior.Study(gates, observer=study)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80
    windows, error = joint.check(study, ref, ceiling)
    for k, row in study.blocks.items():
        error = max(
            error, float(abs(row[..., 7] - np.array(ref["blocks"][k])[..., 1]).max())
        )
        row[..., 7] = np.array(raw["blocks"][k])[..., 0]
    assert error < 1e-12, error
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    summary = prior.summarize(blocks, NAMES)
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5314,
        "registration": REG,
        "sources": [joint.bound.LOCK, LOCK, f.pred.sha(path)],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "moments": [s.tolist() for s in stats],
        "trust": [m.rates.tolist() for m in models],
        "blocks": blocks,
        "windows": joint.bound.WINDOWS,
        "windowMethods": ["change", "prior"],
        "gains": windows,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
