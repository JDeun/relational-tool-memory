"""R5347. Fit distinct duration and verification effects on R5124 only."""

import json

import numpy as np
import rtm_carry_online_budget_duration_reweight as direct
import torch

from research.runtime.rtm_factored_trust import MODES, solve, terms

REG = "44156d01992670e362d086c0bc5cb38af92337de"
local, prior, risk, f = direct.local, direct.prior, direct.risk, direct.f
joint = local.joint


def axes(data, t, obs):
    h, b, q = obs[0]
    long = data[0][0, :, t][:, h, b, q]
    mixed = data[2][:, t][:, h, b, q]
    np.testing.assert_allclose(long[0], obs[3][:, 8], atol=1e-10, rtol=0)
    u = mixed[0] - long[0]
    v = (mixed[1] - mixed[0]) - (long[1] - long[0])
    np.testing.assert_allclose(u + v, mixed[1] - long[1], atol=1e-10, rtol=0)
    return torch.from_numpy(u), torch.from_numpy(v)


def train(gates, ref):
    module = joint.bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    stats = torch.zeros((3, 288, 5, 5), dtype=torch.float64)
    files = []
    n = 0
    for (i, t, seed), (obs, ctx, variants, y, w) in prior.training_panels(
        src, module.restore(data), grouped=True
    ):
        assert n == i * 10 + t * 5 + seed
        if t == seed == 0:
            panel = direct.panel(5332 + i, direct.evidence.ROOT)
            files.append(panel[-1])
        u, v = axes(panel, t, obs)
        fixed = torch.from_numpy(obs[5])
        k = local.indices(torch.from_numpy(obs[3]), fixed)
        anchor = torch.from_numpy(variants[1])
        p = gates[1](ctx, anchor)
        for j, r in enumerate((0, 2, 3)):
            d = local.center(anchor, torch.from_numpy(variants[r]))
            stats[j] += terms(
                k, p, fixed, u, v, d, torch.from_numpy(y), torch.from_numpy(w)
            )
        n += 1
    assert n == 40 and len(files) == 4
    return stats.numpy(), files


@torch.no_grad()
def report():
    ref = joint.prior_data()
    old = direct.reference()
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    stats, files = train(gates, ref)
    recovered = np.stack(
        [stats[:, :, i, j] for i, j in [(0, 0), (0, 3), (3, 3), (0, 4), (3, 4)]], axis=1
    )
    diff = float(abs(recovered - old["moments"]).max())
    tables, losses = {}, {}
    for mode in MODES:
        packed = [solve(s, mode) for s in stats]
        tables[mode] = [t.tolist() for t, _, _ in packed]
        losses[mode] = [l for _, l, _ in packed]
        diff = max(diff, max(err for _, _, err in packed))
    diff = max(
        diff,
        float(
            abs(
                np.asarray(tables["previous"])[:, :, [0, 3]].transpose(0, 2, 1)
                - old["tables"]
            ).max()
        ),
    )
    assert diff < 1e-10, diff
    for loss in losses.values():
        assert (np.asarray(loss) >= np.asarray(losses["full"]) - 1e-10).all()
    return {
        "run": 5347,
        "registration": REG,
        "train": ref["train"],
        "inputs": files,
        "checks": [direct.LOCK, joint.bound.LOCK],
        "arms": ["internal", "direct", "other"],
        "modes": MODES,
        "fields": ["F", "period", "interaction", "order"],
        "stats": stats.tolist(),
        "tables": tables,
        "objectives": losses,
        "error": diff,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
