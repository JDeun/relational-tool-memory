"""R6436. Check individual tickets, paired rewards and direction factorization."""

import numpy as np
import rtm_repair_priority_compare as compare
import rtm_repair_reweight_proof as proof

score = compare.score
opposite = score.opposite
io = score.io
PINS = score.PINS
DEST = score.data.file(6436, "verify")


def direct_scores(text, topic, direction):
    alignment = (np.sign(text) * (1 - 2 * topic)).mean(-1)
    return 0.61375 + 0.4275 * alignment[..., None] * (direction - 0.5)


def report():
    _, z, q, _, d, v, _, _ = score.score.inputs()
    y = io.load(score.DEST, PINS[6434])
    p = io.load(score.policy.DEST, PINS[6433])
    orig = io.load(opposite.DEST, PINS[6425])
    baseline = io.load(opposite.cluster.DEST, PINS[6423])
    direct = io.load(score.score.direct.DEST, PINS[6410])
    check = io.load(compare.DEST, PINS[6435])
    values, wrong = proof.outcomes(p["choice"], y["pairs"], orig["mass"])
    expected = direct_scores(p["text"], y["topic"], direct["direction"][1])
    tickets = [baseline["values"][:, :, :11, 1, 1]]
    for j in range(2):
        by_ticket = opposite.cluster.ticket_values(
            z, q, d, v, {"choice": p["choice"][:, :, j]}, y["topic"]
        )
        tickets.append(by_ticket[:, :, :, 1, 1])
    tickets = np.stack(tickets, 2)
    language = np.stack([tickets[..., y["language"] == j].mean(-1) for j in (0, 1)], -1)
    mass = opposite.group(z, d, v, q)
    errors = np.array(
        [
            abs(values - y["pair"][:, :, 1:]).max(),
            abs(wrong - y["wrong"][:, :, 1:]).max(),
            abs(expected[:, None] - y["base"][:, :, 1:, 2:7]).max(),
            abs(tickets.mean(-1) - y["avg"].mean(1)).max(),
            abs(language.mean(-1) - y["avg"].mean(1)).max(),
            abs(mass - orig["mass"]).max(),
            abs(
                check["gain"].mean(1) - np.diff(tickets[:, :, :, 0].mean(-1), axis=-1)
            ).max(),
        ]
    )
    np.testing.assert_allclose(errors, 0, atol=1e-12, rtol=0)
    return {
        "run": 6436,
        "registration": score.data.REG,
        "sources": [
            PINS[n]
            for n in (6378, 6401, 6407, 6410, 6412, 6423, 6425, 6433, 6434, 6435)
        ],
        "layout": "Residuals for paired rewards, wrong alignment, five direct readers, average ticket, language, observation mass and gains. Ticket values by model, environment group, method, reader, ticket. Language order English, Korean.",
    }, {"errors": errors, "tickets": tickets, "language": language}


if __name__ == "__main__":
    io.save(DEST, *report())
