"""R7195. Pay for the next sign only if it lowers conditional Bayes risk."""

import numpy as np
import rtm_repair_latetrust_policy as src

old, io, PINS = src.old, src.io, src.PINS
REG = "06518ddb957c10bf3e8f753ca61b85d5d84f1dac"
PRICE = np.array([0.0, 0.01, 0.04])
H = old.H
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-stopaudit-{label}.json"


DEST = file(7195, "policy")


def risk(p):
    """Minimum expected fraction of wrong labels with ties kept."""
    positive = p @ (H == 1)
    return np.minimum(positive, 1 - positive).mean(-1)


def plan(q, c, v):
    """Before observing v, average the best continuation for either first reply."""
    belief = old.prior(q)
    belief /= belief.sum(-1, keepdims=True)
    before = belief @ (H < 0).mean(-1)
    price = PRICE[None, :, None]
    cont = np.zeros((len(c), len(PRICE), len(q)))
    gains = []
    for sign in (1, -1):
        first = np.where(H[:, v] == sign, 0.8, 0.2)
        mass = belief * first
        first_prob = mass.sum(-1)
        posterior = mass / first_prob[:, None]
        current = risk(posterior)
        future = np.zeros((len(c), len(q)))
        for second in (1, -1):
            other = H[:, 1 - v] == second
            resp = (1 - c[:, None, None]) * np.where(other, 0.8, 0.2) + c[
                :, None, None
            ] * ((first == 0.8) == other)
            # Bayes loss is homogeneous in the branch mass, including zero mass.
            branch = posterior * resp
            pos = branch @ (H == 1)
            neg = branch @ (H < 0)
            future += np.minimum(pos, neg).mean(-1)
        gains.append(current - future)
        next_risk = np.where(
            gains[-1][:, None] > price + EPS, price + future[:, None], current
        )
        cont += first_prob * next_risk
    return before - cont, np.stack(gains, 1)


def choose(q, estimate, matches, states):
    if (
        q.shape != (4, 16)
        or estimate.shape != (17,)
        or matches.shape != (4, 2, 2, 16)
        or states.shape != (17, 4, 2, 2, 2, 7, 16)
        or not all(((a >= 0) & (a <= 1)).all() for a in (q, estimate))
        or not np.isin(matches, (-1, 1)).all()
        or not np.isin(states, range(4)).all()
        or not np.array_equal(states[:, :, :, :, 0, 1], states[:, :, :, :, 1, 1])
    ):
        raise ValueError("Invalid signs, estimates or single-observation edits")
    calls = np.zeros((17, 4, 2, 2, 2, 3, 16), np.int8)
    updated = np.empty_like(calls)
    threshold = PRICE[None, :, None] + EPS
    for w, v in np.ndindex(4, 2):
        initial, second = plan(q[w], estimate, v)
        begin = initial > threshold
        for b in (0, 1):
            gain = np.where(matches[w, v, b] > 0, second[:, 0], second[:, 1])
            count = np.where(begin, 1 + (gain[:, None] > threshold), 0)
            calls[:, w, v, b] = count[:, None]
            after = states[:, w, v, b]
            updated[:, w, v, b] = np.where(
                count[:, None] == 0,
                w,
                np.where(
                    count[:, None] == 1, after[:, :, 1, None], after[:, :, 6, None]
                ),
            )
    return {"calls": calls, "state": updated}


def report():
    f = io.load(src.DEST, PINS[7192])
    estimate = io.load(old.cal.DEST, PINS[7159])["estimate"][1]
    return {
        "run": 7195,
        "registration": REG,
        "sources": [PINS[n] for n in (7159, 7192)],
        "prices": PRICE.tolist(),
        "layout": "Target inspections and final receipt per calibration count, orientation, initial input, first and second error, price and slot. The same 32 trusted calibration observations precede the target decision.",
    }, choose(f["q"], estimate, f["matches"], f["state"])


if __name__ == "__main__":
    io.save(DEST, *report())
