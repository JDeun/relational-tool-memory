"""R6591. Acquire evidence causally, then reweight with a fixed change filter."""

import numpy as np
import rtm_repair_drift_belief as belief
import rtm_repair_drift_trust as prior
import rtm_repair_replica_stream as stream

data = stream.data
PINS = stream.PINS
io = stream.io
MODELS = prior.MODELS
DEST = data.file(6591, "trust")


def compute(indices):
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    z = io.load(stream.DEST, PINS[6590])
    fit = io.load(prior.probe.DEST, PINS[6465])
    xy = v["part"][z["observed"]].sum(-1)
    rows = []
    for j in indices:
        name = MODELS[j]
        x = io.load(data.file(6588 + j, name), PINS[6588 + j])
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
        w[5:] = 1 - 2 * p[5:]
        np.testing.assert_array_equal(
            trace["selected"][5:], np.where(z["offered"][5:], z["coin"][5:], -1)
        )
        if not np.isfinite(w).all() or abs(w).max() > 1:
            raise ValueError("Invalid reliability")
        rows.append({"gate": gate, "q": q, "weight": w, "belief": p, **trace})
    return {
        "ticket": z["ticket"],
        "observed": z["observed"],
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    }


def report():
    return {
        "run": 6591,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6465, 6588, 6589, 6590)],
        "models": MODELS,
        "layout": "All three writes use identical checks and evidence within a model. R6536 chooses checks for the first five. Uniform checks, delayed by one step, for FRF and RFR. R6546 estimates pre-check source probabilities. No future or unchecked damage passed to the model.",
    }, compute(range(2))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--single", choices=MODELS)
    cli.add_argument("--output")
    args = cli.parse_args()
    if args.single:
        u = compute([MODELS.index(args.single)])
        with open(args.output, "xb") as f:
            np.savez_compressed(
                f,
                gate=u["gate"][0],
                weight=u["weight"][0],
                ticket=u["ticket"],
                observed=u["observed"],
            )
    else:
        io.save(DEST, *report())
