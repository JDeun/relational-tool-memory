"""R7079. Reassign records from two observations and replay actual GB10 decisions."""

import numpy as np
import rtm_repair_pairaudit_policy as src
from rtm_repair_aliasbind_score import Q
from rtm_repair_axisprobe_score import DIRECT
from rtm_repair_casewrite_score import CORRUPTION

io, PINS = src.io, src.PINS
DEST = src.file(7079, "score")
COMMIT = "2dcd3ed82b67f257a400c3d73f52c4d24539e4b4"
SUPPLEMENT = "f49e5326d7ec0bec296e89742758918098d510cb"
LOCK = "beccb74cebebea3732cac946b0507b97012387bd194b9a76092fca7b3f8d2613"


def draws():
    # True orientation, prior estimate, English and Korean label states,
    # two observed orientations, randomly selected support for mixed checks.
    d, a, e, k, i, j, v = np.indices((2, 2, 4, 4, 2, 2, 2)).reshape(7, -1)
    mass = np.array([2, 2, 1, 1]) / 6
    prior = np.stack([np.where(k == e, mass[e], 0), mass[k] * mass[e]])
    miss = (0.1 + 0.8 * Q)[:, None]
    estimate = np.where(d == a, 1 - miss, miss)
    error = CORRUPTION[:, None]
    observed = np.where(i == d, 1 - error, error) * np.where(j == d, 1 - error, error)
    prob = (
        prior[:, None, None, :]
        * estimate[None, :, None, :]
        * observed[None, None, :, :]
        / 4
    )
    np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-12, rtol=0)
    return (d, a, e, k, i, j, v), prob


def evaluate(data, outputs, choice):
    index = data["index"]
    if choice.shape != (2, 4, 13, 64) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Expected all four previously captured label states")
    (d, a, e, k, i, j, v), prob = draws()
    result = np.empty((2, 5, 5, 5, 2, 13, 64))
    distinct = np.empty((2, 5, 5, 2, 13, 64))
    for g in range(8):
        plan = outputs["plan"][g, a, e, i, j, v]
        for lang, stored in enumerate((e, k)):
            rows = np.flatnonzero((index[:, 0] == g) & (index[:, 1] == lang))
            if len(rows) != 4:
                raise ValueError("Missing request")
            corrected = src.SIGNS[stored, None, :] * plan[:, :, 1:]
            use = (corrected[:, :, None, :] == src.SIGNS).all(-1)
            if not (use.sum(-1) == 1).all():
                raise ValueError("Missing corrected label state")
            # Keep only the signed probability of each resulting state. The
            # frozen reader is then reused unchanged for every strategy.
            kernel = use * plan[:, :, 0, None] * (1 - 2 * d[:, None, None])
            mapped = np.einsum("rqpn,nsk->rqpsk", prob, kernel, optimize=True)
            raw = np.einsum(
                "rqpsk,bkmt->rqpsbmt", mapped, choice[..., rows], optimize=True
            )
            live = np.einsum(
                "rqpn,nt->rqpt",
                prob,
                (1 - 2 * d[:, None]) * outputs["liveChoice"][i][:, rows],
                optimize=True,
            )
            direct = live[..., None, None, :]
            # For each marginal ticket either of the two identical-cost
            # fresh checks has the same error law. Use one for both marginals.
            baseline = raw[:, :, :, 4].copy()
            raw[:, :, :, 3] = 0.75 * baseline + 0.25 * direct
            target = 1 - 2 * index[rows, 2]
            result[..., rows] = 0.5 + 0.5 * raw * target
            distinct[..., rows] = 0.5 + 0.25 * (direct + baseline) * target
    return result, distinct


def compare(rate, distinct, index):
    core = rate[:, 1, 0]

    def gap(selection):
        avg = core[0][..., selection].mean(-1)
        main = avg[0, :, 8]
        return np.stack(
            [main - avg[1:4, :, 8].max(0), main - avg[0][:, DIRECT].max(-1)], axis=-1
        )

    delta = gap(np.ones(64, bool))
    leave = np.stack([gap(index[:, 0] != g) for g in range(8)])
    lang = np.stack([core[..., index[:, 1] == l].mean(-1) for l in (0, 1)], axis=1)
    accepted = (delta >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    return {
        "delta": delta,
        "leave": leave,
        "language": lang,
        "accepted": accepted,
        "distinctDelta": core[0, 0, :, 8].mean(-1) - distinct[0, 1, 0, :, 8].mean(-1),
        "languageByNoise": np.stack(
            [rate[:, 1][..., index[:, 1] == l].mean(-1) for l in (0, 1)], axis=1
        ),
    }


def report():
    if LOCK != PINS[7078]:
        raise ValueError("Observation policy changed")
    panel = io.load(src.prev.DEST, PINS[7072])
    outputs = io.load(src.DEST, LOCK)
    fixed = io.load(src.prev.file(7075, "policy"), PINS[7075])
    rate, distinct = evaluate(panel, outputs, fixed["choice"])
    return {
        "run": 7079,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7072, 7075, 7078)],
        "freeze": LOCK,
        "commit": COMMIT,
        "supplement": SUPPLEMENT,
        "strategies": src.STRATEGIES,
        "layout": "Rate by shared/independent corruption, q, inspection error, strategy, model, reader and request. DistinctLive omits strategy. Delta compares both-history intervention with three active controls and best direct reader. DistinctDelta uses reply reuse on two distinct inputs. Language order EN then KO.",
    }, {
        "q": Q,
        "noise": CORRUPTION,
        "rate": rate,
        "distinctLive": distinct,
        "mean": rate.mean(-1),
        **compare(rate, distinct, panel["index"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
