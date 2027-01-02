"""R8720. Hold the fitted decoders and available past evidence fixed."""

import rtm_repair_memodaydefer_data as data
from rtm_repair_memodayfresh_extra import fit


def report():
    pub, ep = data.read(8719), data.prior.read(8703)
    x = data.evidence.read(8713)
    old = data.evidence.read(8714)
    out = {k: ep[k] for k in ("base", "newProbe", "current", "dates")}
    out.update({k: x[k] for k in ("flags", "offers")})
    out.update(
        received=x["received"][data.WORLD],
        coupled=x["coupled"][data.WORLD],
        checked=old["observed"][0, data.WORLD],
        y=ep["trainY"][:, 1],
    )
    for i, name in enumerate(data.MODELS):
        raw = data.prior.read(8704 + i)
        center, weight = fit(raw["train"], pub["trainSwap"], out["y"])
        out[name + "_center"] = center
        out[name + "_weight"] = weight
        out[name + "_w"] = raw["w"][0]
        out[name + "_writer"] = ep[name + "_internal_v"][0]
    return {
        "run": 8720,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8703, 8704, 8705, 8713, 8714, 8719)],
        "layout": "No previous test logits or response cache. Both histories, signed interventions, rank-selected rechecks and training-only regressors.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8720, "extra"), *report())
