"""R6924. Recover the wording pairs and replay both families of decisions."""

import numpy as np
import rtm_repair_dispatchgate_verify as moments
import rtm_repair_slotrepeat_data as src
import rtm_repair_slottrust_verify as prior

io, PINS = src.io, src.PINS
DEST = src.file(6924, "verify")
BASE = (2, 10, 2, 2, 64, 4)
GATED = (2, 5, 2, 2, 2, 4, 2, 21, 64)


def requested(data):
    """Read requests directly, without the assignment seed or scoring routine."""
    from rtm_repair_slotrepeat_en import EN
    from rtm_repair_slotrepeat_ko import KO
    from rtm_repair_slotrepeat_tools import DESCRIPTIONS

    lookup = {
        prefix + text: (tool, lang, version)
        for lang, (prefix, queries) in enumerate((("Request: ", EN), ("요청: ", KO)))
        for tool, rows in enumerate(queries)
        for version, text in enumerate(rows)
    }
    prompts, pair, route = data["prompt"], data["pair"], data["route"]
    if (
        len(lookup) != 64
        or prompts.shape != (64, 2)
        or pair.shape != (64, 2)
        or route.shape != (64, 2)
        or pair.dtype.kind not in "iu"
        or not np.isin(pair, np.arange(8)).all()
        or np.any(pair[:, 0] == pair[:, 1])
    ):
        raise ValueError("Incomplete or ambiguous candidates")
    side = []
    versions = []
    distractors = np.full((8, 2, 4), -1)
    for tools, displays, routes in zip(pair, prompts, route, strict=True):
        direct, reverse = (p.splitlines() for p in displays)
        if len(direct) < 3 or direct[2:] != reverse[2:]:
            raise ValueError("Mismatched requests")
        for order, row, r in zip(
            (tools, tools[::-1]), (direct, reverse), routes, strict=True
        ):
            x, y = (DESCRIPTIONS[i] for i in order)
            if row[:2] != [
                f"Option: {desc}. State: pending" for desc in (x, y)
            ] or r.splitlines()[:3] != [f"A. {x}", f"B. {y}", row[2]]:
                raise ValueError("Mismatched candidates or display order")
        key = lookup.pop(direct[2], None)
        if key is None or key[0] not in tools:
            raise ValueError("Unknown, repeated or missing requested tool")
        target, lang, version = key
        which = int(target == tools[1])
        side.append(which)
        versions.append(version)
        distractors[target, lang, version] = tools[1 - which]
    if (
        lookup
        or (distractors < 0).any()
        or not np.array_equal(distractors[:, :, :2], distractors[:, :, 2:])
    ):
        raise ValueError("Direct and indirect distractors differ")
    return np.asarray(side), np.asarray(versions)


def base_rates(flip, choice, side):
    if choice.shape != BASE or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Bad base decisions")
    if choice[:, 9].any() or not (choice[:, 6] == moments.SIGNS.T[:, None, :]).all():
        raise ValueError("Unexpected oracle placeholder or strong control")
    weak = moments.moments(flip)
    actions = choice.copy()
    actions[:, 9] = moments.SIGNS[:, side].T
    return np.stack(
        [
            moments.by_moment(actions[:, :, order], side, weak, size=64)
            for order in (0, 1)
        ],
        axis=2,
    )


def gated_rates(flip, gated, side):
    if gated.shape != GATED or not np.isin(gated, [-1, 1]).all():
        raise ValueError("Bad gated decisions")
    mass = prior.joint_mass(flip)
    rates = np.zeros((*GATED[:4], 3, 3, 64))
    for target, values in enumerate(prior.probe.STATES):
        hit = gated == np.asarray(values)[side]
        rates += np.einsum(
            "mrvosafkt,chsafk->mrvocht", hit, mass[:, :, target], optimize=True
        )
    return rates


def verify(data, policy, score):
    side, version = requested(data)
    if not np.array_equal(side, score["side"]) or not np.array_equal(
        version, score["version"]
    ):
        raise ValueError("Mismatch in reconstructed request or wording")
    outputs = data["outputs"]
    if outputs.shape != (8, 3, 2) or np.any(outputs[..., 0] == outputs[..., 1]):
        raise ValueError("Non-identifying returns")
    base = base_rates(data["flip"], policy["choice"], side)
    gated = gated_rates(data["flip"], policy["gated"], side)

    def error(key, values):
        measured = score[key]
        if measured.shape != values.shape or not np.isfinite(measured).all():
            raise ValueError(f"Malformed {key} rates")
        return abs(measured - values).max(axis=(-3, -2, -1))

    basic = error("base", base)
    rates = error("rate", gated)
    worst = max(basic.max(), rates.max())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Latent replay mismatch")
    return {
        "baseError": basic,
        "rateError": rates,
        "maxError": np.asarray(worst),
        "checked": np.asarray(base.size + gated.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[6919])
    policy = io.load(src.file(6922, "policy"), PINS[6922])
    score = io.load(src.file(6923, "score"), PINS[6923])
    return {
        "run": 6924,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6919, 6922, 6923)],
        "layout": "Recover tool and wording from each request and validate both display orders and distractors. Maximum ticket errors for base signed moments and gated latent enumeration, by model, method, optional variant and order.",
    }, verify(data, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
