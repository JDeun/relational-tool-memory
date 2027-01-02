"""R9302. Gross GPU mJ for repeated decisions over sufficiently long intervals."""

import numpy as np
import rtm_repair_memodayfocusenergy_measure as m


def grade(policy, prior, raw):
    readers = [6, 8, 7, 0, 0]
    hits = prior["hits"][0, readers]
    expected = policy["scores"][0, readers]
    errors = np.abs(raw["scores"] - expected).max((0, 2, 3, 4))
    ok = (raw["pred"] == policy["pred"][0, readers]).all((0, 2, 3, 4))
    energy = np.diff(raw["counter"], axis=-1)[..., 0]
    valid = (
        (energy > 0).all(0)
        & (raw["wall"] >= 2_000_000_000).all(0)
        & ok
        & (errors <= 1e-4)
    )
    readings = np.where(valid, energy / raw["repeats"], 0.0)
    batch = readings.mean(0)
    per = readings / hits
    span = np.stack([per.min(0), per.max(0)], axis=1)
    consistent = valid[[0, 1, 3, 4]].all() and span[:2, 1].max() < span[3:, 0].min()
    return {
        "hits": hits,
        "maxError": errors,
        "valid": valid,
        "batchMj": batch,
        "energyMj": batch / hits,
        "span": span,
        "consistent": np.asarray(consistent),
    }


def report():
    return {
        "run": 9302,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9271, 9272, 9301)],
        "layout": "Valid only for positive deltas, at least two seconds of synchronized work and original decisions. Energy intervals summarized separately from R9298.",
    }, grade(m.focus.read(9271), m.focus.read(9272), m.read(9301))


if __name__ == "__main__":
    m.io.save(m.file(9302, "score"), *report())
