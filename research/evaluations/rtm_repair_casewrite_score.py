"""R7055. Factor map uncertainty and unreliable case labels for fixed predictions."""

import numpy as np
import rtm_repair_aliasbind_score as prior
import rtm_repair_casewrite_policy as policy

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(7055, "score")
COMMIT = "af156cb051366341390f859449ec929c495fad5b"
LOCK = "67b38f286108b6c44fa10e88798e3853d4cd65a48ff4c4349498c2fc7a1404a9"
CORRUPTION = np.array([0.0, 0.1, 0.3, 0.5, 1.0])


def evaluate(choice, index, joint, miss):
    if choice.shape != (2, 2, 9, 64) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Expected fixed case votes")
    if index.shape != (64, 4) or not np.isin(index[:, 2], (0, 1)).all():
        raise ValueError("Expected two operation roles")
    sign = np.array([1, -1])
    alignment = sign @ joint @ sign
    np.testing.assert_allclose(alignment, 1 - 2 * miss, atol=1e-12, rtol=0)
    p = CORRUPTION[:, None, None, None]
    votes = (1 - p) * choice[None, :, 0] + p * choice[None, :, 1]
    truth = 1 - 2 * index[:, 2]
    return (
        0.5 + 0.5 * alignment[:, :, None, None, None, None] * votes[None, None] * truth
    )


def compare(rate, index, passed):
    def gap(avg):
        return np.stack(
            (avg[..., 0] - avg[..., 2], avg[..., 0] - avg[..., 2:].max(-1)), axis=-1
        )

    main = rate[1, 1]
    gaps = gap(main.mean(-1))
    delta = gaps[0]
    leave = np.stack([gap(main[0][..., index[:, 0] != g].mean(-1)) for g in range(8)])
    accepted = (
        passed[:, None]
        & (delta >= np.array([0.02, 0.01]) - 1e-12)
        & (leave.min(0) > 1e-12)
    )
    return {
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "useful": accepted[:, 0].all(),
        "unique": accepted[:, 1].all(),
        "byCorruption": gaps,
        "byLanguage": np.stack(
            [main[..., index[:, 1] == lidx].mean(-1) for lidx in range(2)]
        ),
    }


def report():
    if PINS[7054] != LOCK:
        raise ValueError("Decisions changed")
    old = io.load(prior.DEST, PINS[7040])
    data = io.load(src.DEST, PINS[7051])
    fixed = io.load(policy.DEST, LOCK)
    rate = evaluate(fixed["choice"], data["index"], old["joint"], old["miss"])
    out = {
        "rate": rate,
        "mean": rate.mean(-1),
        "corruption": CORRUPTION,
        **compare(rate, data["index"], fixed["passed"]),
    }
    return {
        "run": 7055,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7040, 7051, 7054)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": policy.NAMES,
        "rules": prior.RULES,
        "layout": "Rate axes are R7040 q, rule, independent label inversion probability, model, reader, ticket. Primary q=.05 with conflict inspection and clean cases. Delta columns compare caseLex with blankLex and best of readers 2 to 8. Leave omits one operation pair. Languages are English then Korean.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
