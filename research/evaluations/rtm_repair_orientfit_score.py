"""R7127. Measure transfer to the third panel after freezing both fits."""

import numpy as np
import rtm_repair_farbank_tools as tools
import rtm_repair_orientfit_fit as p

io, PINS = p.io, p.PINS
DEST = p.file(7127, "score")
LOCK = "ddc82a07ab700851865ef6b31db6310641ec4c14777f6844ccffbe0d90bd1797"
COMMIT = "130808b8f5061000fac1b4d86e1ac526be8f5336"


def predict(gram, alpha, beta):
    e, f = p.encode(gram)
    a, d, k = np.split(e, 3, axis=-1)
    c = a.sum(-1) * 4
    odds = e @ alpha
    orient = p.vote(np.stack([c, d.sum(-1), k.sum(-1), odds], -1)).astype(np.int8)
    prior = 0.5 + np.sign(c) * np.where(abs(c) >= 4, 0.4, 0.15)
    prob = np.stack([prior, 1 / (1 + np.exp(-odds))], -1)
    x = f[..., :4]
    vote = p.vote(x)
    z = vote.sum(-1)
    w = np.maximum(a * 4, 0)[:, :, None, :]
    weighted = (vote * w).sum(-1)
    total = x.sum(-1)
    weak = abs(z) <= 1
    weak_vote = np.where(weak, weighted, z)
    fallback = np.divide(weighted, w.sum(-1), out=total.copy() / 4, where=weighted != 0)
    strength = np.where(weak, fallback, z / 4)
    values = np.stack([z, total, weighted, weak_vote, strength, f @ beta], -1)
    return {
        "gram": gram,
        "evidence": e,
        "x": x,
        "orient": orient,
        "ticket": p.vote(values).astype(np.int8),
        "prob": prob,
    }


def performance(orient, ticket, prob):
    if (
        orient.shape != (8, 190, 4)
        or ticket.shape != (8, 190, 36, 6)
        or prob.shape != (8, 190, 2)
    ):
        raise ValueError("Incomplete tool groups")
    direction = (1 + orient.mean(1)) / 2
    response = (
        1 + (ticket * np.tile([1, -1], 18)[None, None, :, None]).mean((1, 2))
    ) / 2
    brier = ((1 - prob) ** 2).mean(1)

    def gap(keep):
        s, t, u = [a[keep].mean(0) for a in (direction, response, brier)]
        return np.array([s[-1] - s[:-1].max(), t[-1] - t[:-1].max(), u[0] - u[1]])

    delta = gap(np.ones(8, bool))
    leave = np.stack([gap(np.arange(8) != i) for i in range(8)])
    return {
        "direction": direction,
        "response": response,
        "brier": brier,
        "delta": delta,
        "leave": leave,
        "accepted": (delta >= [0.01 - 1e-12, 0.01 - 1e-12, 0.005 - 1e-12])
        & (leave.min(0) > 1e-12),
    }


def counts(agreement):
    return np.stack([(p.vote(agreement) == i).sum(-1) for i in (1, 0, -1)], -1)


def report():
    if PINS[7126] != LOCK:
        raise ValueError("Fit changed after publication")
    fit = io.load(p.DEST, LOCK)
    inputs = tools.bank()
    outputs = p.responses(inputs, tools.execute)
    test = predict(p.kernels(inputs, outputs), fit["alpha"], fit["beta"])
    stats = performance(test["orient"], test["ticket"], test["prob"])
    all_c = np.stack(
        [p.encode(g)[0][..., :4].sum(-1) * 4 for g in [*fit["gram"], test["gram"]]]
    )
    return {
        "run": 7127,
        "registration": p.REG,
        "sources": [PINS[7117], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Every 2 of 20 support pairs per operation. C counts by panel, operation, positive/tied/negative. Other scores on R7117 only. Direction order C, sum D, sum K, learned. Response order vote, continuous, weighted, weak weighted, hybrid, learned. Brier on correct orientation equals the symmetric swapped-label average. Gaps are orientation accuracy, response accuracy and Brier reduction.",
    }, dict(
        test, **stats, inputs=inputs, outputs=outputs, c=all_c, counts=counts(all_c)
    )


if __name__ == "__main__":
    io.save(DEST, *report())
