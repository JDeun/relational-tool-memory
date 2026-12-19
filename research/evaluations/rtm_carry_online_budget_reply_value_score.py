"""R4816. Compare the filter's predicted value with observed Brier gains."""

import json

import numpy as np
import rtm_carry_online_budget_attenuation as study
import rtm_carry_online_budget_reply_value as branch
import torch

factor = branch.factor
sha = branch.state.model.sha


def values(panel, i):
    n, a, b, w, y, *_ = panel
    f = branch.path(i)
    src = branch.state.path(i + 5)
    with np.load(f) as z, np.load(src) as ref:
        assert str(z["state"]) == sha(src) and str(z["registration"]) == branch.REGISTER
        assert int(z["trial"]) == n and n == factor.RUNS[i]
        assert str(z["source"]) == factor.alignment.SOURCES[i][1]
        assert str(z["predictions"]) == factor.LOCKS[i]
        assert z["audit"].shape == (256, 5) and z["audit"].max() < 1e-10
        audit = z["audit"].max(0).tolist()
        steps, flips = ref["steps"], ref["flips"]
        p, q0, q1 = z["values"]
        assert z["values"].min() >= 0 and z["values"].max() <= 1 + 1e-12
    live = np.arange(64) >= (steps[:, 5] + 2)[:, None, None]
    bit = ((flips >> 5) & 1).astype(bool)[..., None]
    assert p.shape == q0.shape == q1.shape == a.shape == b.shape == (2, 256, 9, 64)
    assert not np.where(live, 0, p + q0 + q1).any()
    mixture = (1 - p) * q0 + p * q1
    conditional = np.where(bit, q1, q0)
    np.testing.assert_allclose(np.where(live, mixture, a), a, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.where(live, conditional, a), b, atol=1e-10, rtol=0)
    expected = p * (1 - p) * (q1 - q0) ** 2
    d = np.where(live, b - a, 0)
    residual = y[:, None, :] - b
    realized = (y[:, None, :] - a) ** 2 - residual**2
    terms = np.stack([expected, d**2 - expected, 2 * residual * d])
    err = float(abs(realized - terms.sum(0)).max())
    assert err < 1e-13 and not np.where(live, 0, terms).any()
    assert w.min() >= 0 and np.allclose(w.sum((1, 2)), 128)
    return (np.concatenate([terms, realized[None]]) * w[None, ..., None]).sum(-2), {
        "sha": sha(f),
        "maxError": audit,
        "identity": err,
    }


def report():
    inputs = {}
    rows = {}
    errors = []
    for i, (panel, meta) in enumerate(
        zip(study.prior.panels(), study.metadata(), strict=True)
    ):
        n = panel[0]
        assert meta[0] == n
        terms, inputs[n] = values(panel, i)
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * (j + 1))
            for t, name in enumerate(factor.seal.SCHEDULES):
                for part, mask in meta[2].items():
                    key = f"{env}/{name}/{part}"
                    row = terms[:, t, sl][:, mask[sl]].mean(-1)
                    errors.append(abs(row[:3].sum() - row[3]))
                    if key in panel[-1]:
                        errors.append(abs(row[3] - panel[-1][key]["full"]))
                    else:
                        assert part != "all"
                    rows[f"{n}/{key}"] = row.tolist()
    assert len(rows) == 72 and max(errors) < 1e-14
    loss = {k: v for k, v in rows.items() if not k.endswith("/all") and v[3] < 0}
    return {
        "run": 4816,
        "registration": branch.REGISTER,
        "inputs": inputs,
        "rows": rows,
        "fields": ["expected", "squaredShiftMinusExpected", "residual", "observed"],
        "losses": len(loss),
        "largerResidual": sum(abs(v[2]) > abs(v[1]) for v in loss.values()),
        "maxError": float(max(errors)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
