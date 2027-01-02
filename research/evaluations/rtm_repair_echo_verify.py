"""R6929. Check intervention laws and predictions from conditional sign moments."""

import numpy as np
import rtm_repair_echo_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6929, "verify")
CONTEXT = (4, 2, 2, 5, 2, 2, 2, 64)
SWITCH = (0.0, 0.25, 0.5, 1.0)


def analytic():
    """Normalize the current strong observation to +1 and the weak one to -1."""
    # Given both observations, L has a single latent sign. E cannot copy
    # in a disagreement, so its two targets are conditionally independent.
    mu = np.array([[0.5, 0.5], [0.8, -5 / 6]])
    agreement = np.array([[13 / 14, 13 / 14], [0.8, 5 / 14]])
    signal = np.array([-1.0, 1.0])
    plus = np.empty((2, 10))
    # No call, duplicate, old agreement and old disagreement cache flips.
    # Under E, 2/5 of all pairs copy and 7/10 agree.
    plus[:, :4] = [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 3 / 7, 0.0]]
    plus[:, 4:6] = 0.5 + agreement / 4
    plus[:, 6:8] = 0.5 + mu / 4
    plus[:, 8:] = 0.5 + mu / 4
    mass = np.stack((1 - plus, plus), axis=-1)
    # Only the last two actions remeasure the current latent signs.
    # E[Y_j 1(Z=z)] = (E[Y_j] + z E[Y_j Y_i]/2)/2.
    first = mass[..., None] * mu[:, None, None, :]
    cross = np.ones((2, 2, 2))
    cross[1, 0, 1] = cross[1, 1, 0] = mu[1].prod()
    first[:, 8:] = (
        mu[:, None, None, :] / 2
        + signal[None, None, :, None] * cross[:, :, None, :] / 4
    )
    return {"mass": mass, "first": first, "mu": mu}


def coefficients(law, switch):
    # Equal starting cause priors are unchanged by passive conditioning.
    prior = law["mu"]
    future = (1 - switch) * prior + switch * prior[::-1]
    now = law["first"].mean(0)
    later = (law["mass"][..., None] * future[:, None, None, :]).mean(0)
    return np.stack((now, later), axis=-1).transpose(2, 0, 1, 3)


def optimal(weak):
    """Recover the best answer and both action budgets from model beliefs."""
    if weak.shape != CONTEXT[2:] or not ((0 <= weak) & (weak <= 1)).all():
        raise ValueError("Invalid probability of selecting the weak tool")
    law = analytic()
    weights = np.stack((1 - weak, weak), axis=-1)
    value = np.empty((*CONTEXT, 10))
    answer = np.empty((*CONTEXT, 10, 2, 2), dtype=np.int8)
    for i, switch in enumerate(SWITCH):
        signed = np.einsum("...j,jazp->...azp", weights, coefficients(law, switch))
        answer[i] = np.where(signed < -1e-12, -1, 1)
        certainty = abs(signed).sum(axis=-2)
        hits = (1 + certainty) / 2
        value[i, 0] = hits[..., 0]
        value[i, 1] = hits[..., 0] + 7 * hits[..., 1]

    def earliest(x):
        best = x.max(axis=-1, keepdims=True)
        return (x >= best - 1e-12).argmax(axis=-1)

    forced = 1 + earliest(value[..., 1:])
    optional = earliest(value - 0.05 * (np.arange(10) > 0))
    return answer, value, np.stack([forced, optional], axis=-1)


def rates(answer, which, side):
    if (
        answer.shape != (*CONTEXT, 10, 2, 2)
        or not np.isin(answer, (-1, 1)).all()
        or which.shape != (*CONTEXT, 2)
        or which.dtype.kind not in "iu"
        or not np.isin(which, np.arange(10)).all()
        or (which[..., 0] == 0).any()
        or side.shape != (64,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, (0, 1)).all()
    ):
        raise ValueError("Bad normalized prediction, action or requested side")
    law = analytic()
    # Strong assignment and requested side index the same canonical tool pair.
    roles = (np.arange(2)[:, None] != side).astype(int)
    duration = np.array([[1.0, 0.0], [1 / 8, 7 / 8]])
    fixed = np.empty((*CONTEXT, 10))
    informed = np.empty_like(fixed)
    for i, switch in enumerate(SWITCH):
        coef = coefficients(law, switch)[roles]
        for dst, assumed in ((fixed, 0), (informed, i)):
            agreement = np.einsum(
                "hmrositazp,stazp,hp->hmrosita", answer[assumed], coef, duration
            )
            dst[i] = 0.5 + 0.5 * agreement
    chosen = np.take_along_axis(fixed, which[0][None], axis=-1)
    return {"fixed": fixed, "informed": informed, "chosen": chosen}


def verify(law, policy, score):
    def error(source, k, replay):
        saved = source[k]
        if saved.shape != replay.shape or not np.isfinite(saved).all():
            raise ValueError(f"Incomplete {k} values")
        return abs(saved - replay).max()

    expected = rates(policy["answer"], policy["which"], score["side"])
    answer, value, which = optimal(policy["weak"])
    # No future prediction contributes to the one-event horizon.
    if (
        not np.array_equal(answer[..., 0], policy["answer"][..., 0])
        or not np.array_equal(answer[:, 1, ..., 1], policy["answer"][:, 1, ..., 1])
        or not np.array_equal(which, policy["which"])
    ):
        raise ValueError("Nonoptimal answer or incorrect action tie break")
    value_error = error(policy, "value", value)
    law_error = np.array([error(law, k, v) for k, v in analytic().items()])
    score_error = np.array([error(score, k, v) for k, v in expected.items()])
    worst = max(law_error.max(), score_error.max(), value_error)
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Analytic intervention or prediction mismatch")
    return {
        "valueError": np.asarray(value_error),
        "lawError": law_error,
        "rateError": score_error,
        "maxError": np.asarray(worst),
        "checked": np.asarray(sum(v.size for v in expected.values())),
        "passed": np.asarray(True),
    }


def report():
    law = io.load(src.file(6926, "law"), PINS[6926])
    policy = io.load(src.file(6927, "policy"), PINS[6927])
    score = io.load(src.file(6928, "score"), PINS[6928])
    return {
        "run": 6929,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6927, 6928)],
        "layout": "Maximum error for signal masses, current signed joint moments and conditional means. Verify answer signs, action ties and total values. Gross hit errors for fixed, informed and chosen actions. Checked counts score entries only.",
    }, verify(law, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
