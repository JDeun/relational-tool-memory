"""R6806. Learn which source predicts outcomes from randomized historical actions."""

import numpy as np
import rtm_repair_pivot_data as old

io, PINS = old.io, old.PINS
REG = "689aafd783fc2f3ce265d1eba75f95056b9ac711"
SEED = 680601
READERS = (
    "adaptive",
    "constant",
    "past",
    "prompt",
    "uniform",
    "noInverse",
    "perRequest",
)
SCENARIOS = ("A", "B", "C", "D")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-outcome-{label}.json"


DEST = file(6806, "past")


def log_likelihood(x, y, action, bit):
    if (
        x.shape != y.shape
        or action.shape != x.shape[1:]
        or bit.shape != action.shape
        or not np.isin(action, [-1, 1]).all()
        or not np.isin(bit, [0, 1]).all()
        or not np.isfinite([x, y]).all()
        or np.max(np.abs([x, y])) > 1 + 1e-6
    ):
        raise ValueError("Expected two estimates and one randomized outcome")
    success = 0.61375 + 0.21375 * action * np.stack([x, -y])
    likelihood = np.where(bit == 1, success, 1 - success)
    return np.log(likelihood[0]) - np.log(likelihood[1])


def learn(history, action, bit):
    x, y = np.moveaxis(history.sum(-1), -1, 0)
    delta = log_likelihood(x, y, action, bit)
    logit = delta.sum((-2, -1))
    return {"p": np.exp(-np.logaddexp(0.0, -logit)), "logit": logit}


def report():
    prior = io.load(old.DEST, PINS[6791])["history"]
    edge = io.load(old.file(6795, "score"), PINS[6795])["edge"]
    # One occurrence per ticket, population, trajectory and no duplicate scenario.
    mask = (np.arange(16) % 2) == 0
    h = np.where(mask[:, None, None], prior[:, :, 0], prior[:, :, 1])
    e = np.where(mask, edge[:, 0], edge[:, 1])
    rng = np.random.default_rng(SEED)
    a = rng.choice(np.array([-1, 1], np.int8), size=e.shape)
    b = (rng.random(e.shape) < 0.61375 + 0.21375 * a * e).astype(np.int8)
    return {
        "run": 6806,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[i] for i in (6791, 6795)],
        "layout": "Old request, population, path. One randomized action and one simulated post-action success bit, shared by models. Use strong only on even paths and irregular only on odd paths. P is the historical probability of giving source zero priority, by model and request. Learner sees observed channel pairs and logged actions/bits only.",
    }, {"history": h, "action": a, "bit": b, **learn(h, a, b)}


if __name__ == "__main__":
    io.save(DEST, *report())
