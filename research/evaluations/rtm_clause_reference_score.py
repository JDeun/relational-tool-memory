"""R5985. Run one shared standard versus a second terminal check on a single order."""

import numpy as np
import rtm_clause_outcome as task
import rtm_clause_reference as plan
import rtm_dispatch_witness_score as prior

d = plan.d
DEST = d.file(5985, "clause-check-score")


def assignments(v):
    idx = np.argsort(d.feed.shuffle())[96:]
    base = np.take(v["decisions"], idx, axis=4)
    known = v["knownRole"][:, :, (np.tile(d.SIGN, 24) < 0).astype(int)]
    shape = (2, 1, 2, 4, 96, 4, 3)
    return np.concatenate(
        [base, np.broadcast_to(known, shape), np.broadcast_to(v["single"], shape)],
        axis=1,
    )


def aggregate(x, mass, e):
    w = np.array([[1 - e, e], [e, 1 - e]]) / 2
    value = np.einsum("mabhifs,rhis,rb->mai", x, mass[:2], w, optimize=True)
    return value.reshape(2, 9, 24, 4).mean(-1) / 16


def run(v):
    bits = prior.witness()
    both = prior.targeted(v)
    choice = assignments(v)
    obs = []
    for b in (0, 1):
        selected = np.stack(
            [choice[:, :, bits[f, b], :, :, f] for f in range(4)], axis=-2
        )
        if np.any(selected[..., 0] == 0):
            raise ValueError("Expected one target probe each")
        obs.append(task.execute(selected))
    table = {k: np.stack([z[k] for z in obs], axis=2) for k in obs[0]}
    mass = task.weights(d.policy.Q)
    charge = prior.p.COST[table["status"]] / 100 + 0.06
    pair = np.stack([aggregate(charge, mass, e) for e in v["error"]], axis=2)
    rates = np.stack(
        [
            np.stack(
                [
                    aggregate((table["status"] == k).astype(float), mass, e).mean(-1)
                    for e in v["error"]
                ],
                axis=2,
            )
            for k in range(4)
        ],
        axis=-1,
    )
    stats = prior.metrics(pair, rates)
    stats["prediction"] = stats["local"][:, 1, 2] - stats["shared"][:, 4, 1, 2] >= 0.01
    return {
        **table,
        "reference": bits,
        "targeted": both,
        "choice": choice,
        "pair": pair,
        "rates": rates,
        **stats,
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[5984])
    for k, x in plan.report()[1].items():
        np.testing.assert_array_equal(x, v[k])
    return {
        "run": 5985,
        "registration": plan.REG,
        "source": d.PINS[5984],
        "arms": plan.ARMS,
        "models": d.feed.MODELS,
        "axes": "R5974 layout with 96 notices. Prediction tests the external product in groups of 32.",
    }, run(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
