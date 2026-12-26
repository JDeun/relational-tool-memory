"""R6567. Acquire evidence causally, then reweight with a fixed change filter."""

import numpy as np
import rtm_repair_drift_belief as belief
import rtm_repair_drift_trust as prior
import rtm_repair_tied_stream as stream

data = stream.data
PINS = stream.PINS
io = stream.io
MODELS = prior.MODELS
DEST = data.file(6567, "trust")


def report():
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    z = io.load(stream.DEST, PINS[6566])
    fit = io.load(prior.probe.DEST, PINS[6465])
    xy = v["part"][z["observed"]].sum(-1)
    rows = []
    for j, name in enumerate(MODELS):
        x = io.load(data.file(6564 + j, name), PINS[6564 + j])
        gate = prior.probe.predict(prior.probe.design(x, False), fit["coef_" + name])
        q = prior.route.probabilities(gate, np.zeros_like(gate))[
            prior.route.GATES.index("routeHalf")
        ]
        trace = prior.history(
            xy,
            q[z["ticket"]],
            z["offered"],
            z["explore"],
            z["coin"],
            prior.observer(z["damage"]),
        )
        p = belief.filter_trace(trace["selected"], trace["reply"])
        w = prior.correction(trace, p)
        if not np.isfinite(w).all() or abs(w).max() > 1:
            raise ValueError("Invalid reliability")
        rows.append({"gate": gate, "q": q, "weight": w, "belief": p, **trace})
    return {
        "run": 6567,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6465, 6564, 6565, 6566)],
        "models": MODELS,
        "layout": "All six writes use identical checks and evidence within a model. R6536 chooses checks. R6546 estimates pre-check source probabilities. No future or unchecked damage passed to the model.",
    }, {
        "ticket": z["ticket"],
        "observed": z["observed"],
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
