"""R9293. Paired full-state down projection throughput and equivalence."""

import numpy as np
import rtm_repair_memodayfocuslayout_measure as m

PATHS = [0, 1, 6, 7, 8, 9, 0, 0, 0]


def rules(stable, ci, elapsed):
    return {
        "superior": np.asarray(stable and (ci[2:6, 0] > 1).all()),
        "reduced": np.asarray(
            stable and ci[0, 0] > 0 and elapsed[8] * 10 <= elapsed[0] * 9
        ),
    }


def contrasts(t, hits):
    rates = hits / t
    return np.concatenate(
        [
            1 - t[..., 8:9] / t[..., :1],
            1 - t[..., 7:8] / t[..., :1],
            rates[..., 8:9] / rates[..., 2:6],
            1 - t[..., 6:7] / t[..., 8:9],
        ],
        axis=-1,
    )


def grade(panel, policy, prior, raw, resample=929301):
    phase = [0] * 24 + [1, 2]
    expected = policy["scores"][phase][:, PATHS]
    error = np.abs(raw["scores"] - expected).max((0, 2, 3, 4))
    state_error = np.abs(raw["states"].astype(float) - panel["h"]).max((1, 2, 3, 4))
    stable = bool(
        (state_error <= 1e-4).all()
        and (error <= 1e-4).all()
        and np.array_equal(raw["scores"][0], raw["scores"][-1])
        and np.array_equal(raw["pred"], expected > 0)
        and np.array_equal(raw["pred"], raw["scores"] > 0)
    )
    hits = prior["hits"][0, PATHS]
    wall = raw["wall"]
    if np.any(wall <= 0) or np.any(raw["cpu"] <= 0):
        raise ValueError("Invalid reader timing")
    dt = wall.mean(0)
    ids = np.random.default_rng(resample).integers(24, size=(4096, 24))
    ci = np.quantile(contrasts(wall[ids].mean(1), hits), [0.025, 0.975], axis=0).T
    return {
        "stateError": state_error,
        "hits": hits,
        "medianMs": np.median(wall, axis=0) / 1e6,
        "p95Ms": np.quantile(wall, 0.95, axis=0) / 1e6,
        "cpuMs": raw["cpu"].mean(0) / 1e6,
        "rate": hits * 1e9 / dt,
        "effect": contrasts(dt, hits),
        "ci": ci,
        "maxError": error,
        "stable": np.asarray(stable),
        **rules(stable, ci, wall.sum(0)),
    }


def report():
    return {
        "run": 9293,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9270, 9271, 9272, 9292)],
        "seed": 929301,
        "arms": m.ARMS,
        "layout": "Correct per second using mean elapsed ns per 512 decisions. First two contrasts are savings of split and flat over unmodified projection. Then split/direct rates and savings of binary relative to split. Intervals only resample timing repetitions.",
    }, grade(m.focus.read(9270), m.focus.read(9271), m.focus.read(9272), m.read(9292))


if __name__ == "__main__":
    m.io.save(m.file(9293, "score"), *report())
