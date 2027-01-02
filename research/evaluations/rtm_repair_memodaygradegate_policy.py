"""R9529. Retain the magnitude of the memory response by interpolating scores."""

import numpy as np
import rtm_repair_memodayearlygate_data as e
import rtm_repair_memodaygradegate_measure as m
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayreflect_linear import predict


def interpolate(base, delta, weight):
    if (
        base.shape != (16, 16)
        or delta.shape != (9, 16, 16)
        or not np.isfinite(delta).all()
        or not np.isfinite(base).all()
        or not np.all((weight >= 0) & (weight <= 1))
    ):
        raise ValueError("Invalid alternative predictions")
    active = (delta != 0) & (np.arange(9)[:, None, None] != 4)
    return np.where(active, (1 - weight) * base + weight * delta, base)


def decode(raw, head, prior, margin):
    def score(rows):
        return np.stack([predict(x, head, "avgZ") for x in rows]).reshape(-1, 16, 16)

    neutral = score(raw["z"]).mean(0)
    delta = score(raw["shifted"][0]) - neutral
    base = prior[2, 4]
    q = np.clip((1 + margin) * 0.5, 0.0, 1.0)
    gates = (margin > 0).astype(float)
    out = np.empty_like(prior)
    out[0] = interpolate(base, delta, q)
    out[1] = interpolate(base, delta, gates)
    np.testing.assert_array_equal(out[1], prior[0])
    out[2] = base
    for j in (3, 4):
        direct = prior[j + 2]
        change = direct - direct[4]
        np.testing.assert_array_equal(interpolate(base, change, gates), prior[j])
        out[j] = interpolate(base, change, q)
        out[j + 2] = direct
    out[7] = interpolate(base, delta, 0.5)
    out[8] = out[0, ::-1]
    out[9] = out[0]
    return out, q


def report():
    prior = e.read(9523)
    fitted = pair.read(9486)
    scores, weight = zip(
        *(
            decode(
                e.read(9521 + i),
                heads(fitted, i),
                prior["scores"][i],
                prior["margin"][i],
            )
            for i in (0, 1)
        ),
        strict=True,
    )
    return {
        "run": 9529,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9486, 9521, 9522, 9523)],
        "arms": m.ARMS,
        "layout": "Early score change vs neutral x, interpolated by clipped relevance weight. Compare direct and hard routes with the same FP64 readers. Weights are not calibrated probabilities. No labels or histories.",
    }, {"scores": np.stack(scores), "weight": np.stack(weight)}


if __name__ == "__main__":
    m.io.save(m.file(9529, "policy"), *report())
