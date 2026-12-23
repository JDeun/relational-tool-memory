"""R8677. Freeze causal probe choices with a two-batch reporting delay."""

import numpy as np
import rtm_repair_memodaylag_data as data
from rtm_repair_memodaylag_service import generate


def normal_risk(k):
    # Likelihood ratio between Binomial(16, .45) and Binomial(16, .05).
    log_odds = k * np.log(9.0) + (16 - k) * np.log(11 / 19)
    return 0.05 + 0.4 / (1 + np.exp(-log_odds))


def release(count, damaged, slot):
    """Only release the selected audit at the moment it becomes observable."""
    if not (
        count.shape == damaged.shape == (2, 128, 64, 8) and slot.shape == (128, 64)
    ):
        raise ValueError("Unexpected audit geometry")
    delayed = np.full((2, 128, 64, 2), -1, dtype=np.int64)
    selected = slot[None, :, :-2, None]
    for i, source in enumerate((count, damaged)):
        delayed[:, :, 2:, i] = np.take_along_axis(source[:, :, :-2], selected, axis=-1)[
            ..., 0
        ]
    return delayed


def track(delayed):
    if delayed.shape != (2, 128, 64, 2) or not np.all(delayed[:, :, :2] == -1):
        raise ValueError("Unexpected early feedback")
    if not (
        np.isin(delayed[:, :, 2:, 0], np.arange(17)).all()
        and np.isin(delayed[:, :, 2:, 1], [0, 1]).all()
    ):
        raise ValueError("Invalid verified observation")
    prior = np.log(0.02 / 0.98)
    log_odds = np.full((2, 128), prior)
    history = []
    online = np.empty((2, 128, 64))
    short = np.empty_like(online)
    for t in range(64):
        if t >= 2:
            k, wrong = np.moveaxis(delayed[:, :, t], -1, 0)
            u = normal_risk(k)
            lr = np.where(wrong, np.log((0.5 - u) / u), np.log((0.5 + u) / (1 - u)))
            history.append(lr)
            log_odds += lr
        # log_odds includes the transition to the observation being processed.
        post = 1 / (1 + np.exp(-log_odds))
        if t >= 2:
            step = 0.04 + 0.92 * post
            log_odds = np.log(step / (1 - step))
            online[:, :, t] = 0.04 + 0.92 * step
        else:
            online[:, :, t] = 0.02 if t == 0 else 0.04 + 0.92 * 0.02
        short[:, :, t] = 1 / (1 + np.exp(-(prior + sum(history[-8:]))))
    return online, short


def two(scores):
    chosen = np.zeros_like(scores, dtype=bool)
    selected = np.argsort(-scores, axis=-1, kind="stable")[..., :2]
    np.put_along_axis(chosen, selected, True, axis=-1)
    return chosen


def risk(public, p):
    normal = normal_risk(public["count"])
    return normal + p[..., None] * (0.5 - 2 * normal)


def benefit(public, p):
    move = public["prior"] != public["current"]
    return (risk(public, p) - 0.2) * np.where(move[..., 0] == move[..., 1], 1.0, 0.1)


def select(public, delayed):
    online, short = track(delayed)
    score = benefit(public, online)
    random = np.random.default_rng(867702).random(score.shape[1:])
    masks = np.stack(
        [
            two(score),
            two(benefit(public, np.zeros_like(online))),
            two(benefit(public, short)),
            two(np.broadcast_to(random, score.shape)),
            two(risk(public, online)),
            np.zeros_like(score, dtype=bool),
        ]
    )
    return {"posterior": online, "window": short, "mask": masks}


def report():
    public, private = generate(data.SEED)
    delayed = release(public["count"], private["damaged"], private["audit"])
    return {
        "run": 8677,
        "registration": data.REG,
        "sources": [data.PINS[8667]],
        "arms": data.ARMS[:6],
        "seed": data.SEED,
        "random": 867702,
        "layout": "Masks before rechecks. No current outcomes, regime, change points or unreleased feedback. Paired worlds share random priorities.",
    }, {**public, "delayed": delayed, **select(public, delayed)}


if __name__ == "__main__":
    data.io.save(data.file(8677, "policy"), *report())
