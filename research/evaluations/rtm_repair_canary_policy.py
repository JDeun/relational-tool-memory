"""R6936. Replay a three-position write and freeze all causal decisions."""

import numpy as np
import rtm_repair_canary_data as src
import rtm_repair_canary_layer as layer
import rtm_repair_dispatch_policy as text
import rtm_repair_echo_data as echo
import rtm_repair_echo_policy as semantics
import rtm_repair_slotread_data as archive
import rtm_repair_slotread_policy as base
import rtm_repair_slottrust_policy as trust

io, PINS = src.io, src.PINS
DEST = src.file(6936, "policy")


def unpack(flat):
    # The first displayed sign d equals u iff that tool is strong.
    a = flat.reshape(64, 2, 2, 2, 2)
    result = np.empty((2, 2, 2, 64, 2))
    for order, s, pos in np.ndindex(2, 2, 2):
        result[order, s, pos] = a[:, order, pos ^ order ^ s, pos]
    return result


def diagnostics(run):
    z = run["physicalScore"]
    states = run["physicalState"]
    if (
        z.shape != (3, 64)
        or states.shape != (3, 64, 3)
        or run["ordinaryError"].shape != (6,)
    ):
        raise ValueError("Missing physical replay")
    i = np.arange(64)
    selected = i * 16 + i % 8
    table = run["cueScore"]
    target = layer.rows(64)[selected]
    for j, idx in enumerate((selected, selected ^ 1, selected)):
        np.testing.assert_array_equal(states[j], layer.rows(64)[idx])
    np.testing.assert_array_equal(states[2], target)
    matched = np.stack((table[selected], table[selected ^ 1], table[selected]))
    return np.array(
        [
            abs(z[0] - z[2]).max(),
            np.sum(base.vote(z[0]) != base.vote(z[2])),
            run["ordinaryError"].max(),
            np.sum(run["ordinaryFirst"] != run["ordinaryLast"]),
            abs(z - matched).max(),
            np.sum(base.vote(z) != base.vote(matched)),
            np.sum(base.vote(z[0]) != base.vote(z[1])),
        ]
    )


def predict(run, data, weights, acc, lexacc, law):
    target = data["train"]
    conditional = data["mean"]
    params = tuple(run["cue" + k] for k in ("Center", "Scale", "Weight"))
    for x, y in zip(
        params, layer.fit(run["cueTrain"], target, conditional), strict=True
    ):
        np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(
        layer.apply(run["cue"], params), run["cueScore"], rtol=0, atol=1e-9
    )
    cue = unpack(run["cueScore"])
    removed = unpack(layer.apply(layer.expand(run["inside"]), params))
    explicit = []
    for k in ("inside", "direct"):
        coeff = layer.fit(layer.expand(weights[k][:48]), target, conditional, True)
        explicit.append(unpack(layer.apply(layer.expand(run[k]), coeff, True)))
    scores = base.apply_frozen(data, run, weights, 0, 64)
    votes = base.vote(scores[:4, :, 0, :, 1:3]) * np.array([-1, 1])
    lex = base.vote(text.lexical(data["route"][:, 0]))
    p = trust.posterior(votes, lex, acc[[0, 1, 2, 0]], lexacc)
    weak = semantics.weaker(np.stack([p, p]))[0]
    u = np.array([-1.0, 1.0])[None, None, :, None, None]
    zmeans = conditional[:, 0] + weak[..., None] * (
        conditional[:, 1] - conditional[:, 0]
    )
    direct = zmeans * u
    mu = law["mu"].mean(0)
    passive = (mu[0] + weak[0, ..., None] * (mu[1] - mu[0])) * u
    all_scores = np.stack(
        [
            cue,
            removed,
            *explicit,
            *direct,
            np.broadcast_to(u, cue.shape),
            np.broadcast_to(passive, cue.shape),
            cue[..., ::-1],
            np.zeros_like(cue),
        ]
    )
    if all_scores.shape != (13, 2, 2, 2, 64, 2) or not np.isfinite(all_scores).all():
        raise ValueError("Missing counterfactuals")
    return all_scores, diagnostics(run)


def report():
    data = io.load(src.DEST, PINS[6933])
    law = io.load(echo.file(6926, "law"), PINS[6926])
    cal = io.load(trust.DEST, PINS[6916])
    values = []
    for j, name in enumerate(src.MODELS):
        run = io.load(src.file(6934 + j, name), PINS[6934 + j])
        weights = io.load(archive.file(6911 + j, name), PINS[6911 + j])
        values.append(
            predict(run, data, weights, cal["accuracy"][j], cal["lexAccuracy"], law)
        )
    scores, checks = (np.stack(x) for x in zip(*values, strict=True))
    passed = (checks[:, [0, 2]].max(-1) <= 0.002) & (checks[:, [1, 3]].sum(-1) == 0)
    return {
        "run": 6936,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6911, 6912, 6916, 6926, 6933, 6934, 6935)],
        "methods": src.METHODS,
        "layout": "Predictions by backbone, reader, display, strong location, actual strong polarity, request and intervention receipt (-,+). Oracle empty. Checks are restored error and answer changes, bypass error and changes, batched table difference and changes, damage changes.",
    }, {
        "score": scores,
        "choice": base.vote(scores),
        "checks": checks,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
