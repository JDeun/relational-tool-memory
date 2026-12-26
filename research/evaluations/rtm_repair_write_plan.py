"""R6185. Freeze both report interpretations without reading a single test outcome."""

import numpy as np
import rtm_repair_invert_policy as base
import rtm_repair_triplet_fit as fit
import torch
from rtm_repair_write_module import DirectionWrite

REG = "c2b77b9cf306cbdf7becdb803f6a9c3cf5fa57d0"
data = base.data
io = base.io
PINS = base.PINS
DEST = data.file(6185, "write-plan")
COHORTS = base.base.COHORTS
MODELS = base.base.MODELS


@torch.no_grad()
def compute(z, keys, bins, raw, seed):
    m = fit.memory.TripletMemory()
    m.load_state_dict(
        {k: torch.from_numpy(z["jointMem_" + k][seed]) for k in ("weight", "values")}
    )
    plus, attention = m(keys, bins)
    # Same graph and table. Only the current-report bit is replaced.
    minus = (attention * m.values.tanh()[bins ^ 8]).sum(1)
    return torch.stack(
        [torch.stack([raw, plus], 1), torch.stack([-raw, minus], 1)], 1
    ).numpy()


def report():
    a = io.load(data.DEST, PINS[6170])
    p = io.load(base.DEST, PINS[6179])
    forecast = torch.zeros((13, 12), dtype=torch.bool)
    sample = torch.arange(12)[None, :] >= torch.arange(13)[:, None]
    reports = 2 * sample.long() - 1
    count = DirectionWrite.count(forecast, reports)
    broken = reports.clone()
    broken[:, 0] *= -1
    damaged = DirectionWrite.count(forecast, broken)
    assert torch.equal(count, torch.arange(13))
    assert torch.equal(damaged, torch.tensor([1, *range(12)]))
    out = {
        "posterior": p["w12"],
        "count": count.numpy(),
        "damaged": damaged.numpy(),
        "reports": reports.numpy(),
    }
    raw = [base.base.fitted(i)[0] for i in range(2)]
    for pre in COHORTS:
        args = fit.candidates(a, pre)
        out[pre + "_pair"] = a[pre + "_pair"]
        for name, z in zip(MODELS, raw, strict=True):
            end = np.stack([compute(z, *args, j) for j in range(2)])
            np.testing.assert_allclose(
                end[:, :, 0], z[pre + "_signals"][:, 0], atol=1e-6
            )
            out[name + "_" + pre] = end
    return {
        "run": 6185,
        "registration": REG,
        "sources": [PINS[n] for n in (6170, 6171, 6172, 6179)],
        "layout": "Endpoint arrays seed, observation, original or reversed current report, two memory channels. Canonical 12-report examples realize each sufficient count for one-report corruption checks. Actual receipt probabilities enter only in R6189.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
