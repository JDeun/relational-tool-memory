"""R8715. Hold the recheck budget fixed while changing shared error prevalence."""

import numpy as np
import rtm_repair_memodaycoflip_data as data
from rtm_repair_memodaytwin_grade import grade


def report():
    x, lock = data.read(8713), data.read(8714)
    target = data.prior.read(8707)["target"]
    pred = lock["prediction"][:, :, :, :, data.prior.permutation().argsort()]
    parts = [grade(p, target) for p in np.split(pred, 2, axis=3)]
    out = {k: np.concatenate([v[k] for v in parts], axis=1) for k in parts[0]}
    lo = out["interval"][..., 0]
    d = out["delta"]
    preserved = (lo[:, [0, 2, 3], 0] > -0.01).all(1)
    gate = (d[:, 1, 0] >= 0.01) & (lo[:, 1, 0] > 0) & preserved
    random = (d[..., 1] >= 0.02) & (lo[..., 1] > 0) & (lo[..., 3] > 0)
    unique = ((d[..., 4:9] >= 0.02) & (lo[..., 4:9] > 0)).all(-1)
    changed = (lock["observed"][0] >= 0) & (lock["observed"][0] != x["received"][:, 0])
    co = changed & x["coupled"]
    return {
        "run": 8715,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8707, 8713, 8714)],
        "arms": data.ARMS,
        "sharing": data.SHARING,
        "layout": "Paired within-language family intervals across four sharing regimes. Separate gates against A-only, random audits and direct controls.",
    }, {
        **out,
        "target": target,
        "coupled": x["coupled"].sum((1, 2)),
        "changed": changed.sum((1, 2)),
        "coflipped": co.sum((1, 2)),
        "gate": gate,
        "random": random,
        "unique": unique,
    }


if __name__ == "__main__":
    data.io.save(data.file(8715, "score"), *report())
