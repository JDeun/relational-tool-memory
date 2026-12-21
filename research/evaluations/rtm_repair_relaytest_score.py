"""R6952. Conflict-conditional accuracy with the frozen two-block reader."""

import numpy as np
import rtm_repair_canaryjoint_score as reference
import rtm_repair_echo_data as echo
import rtm_repair_readback_policy as read
import rtm_repair_relaytest_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6952, "score")
LOCK = "e42ca323998781bce913c0886e19473c77599e13be09683840fb005a67bbf007"
COMMIT = "d3bbb6aecdc47cebcf424e4390f7b042cae7a480"


def grade(policy, side, law):
    choice = policy["choice"]
    if choice.shape != (2, 13, 2, 2, 2, 64, 2) or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Incomplete decisions")
    # Integrate over the intervention signal separately for each latent cause.
    hits = np.empty_like(choice, dtype=float)
    for s, c in np.ndindex(2, 2):
        role = (side != s).astype(int)
        estimate = choice[:, :, :, s] @ law["mass"][c, 2]
        hits[:, :, :, s, :, :, c] = (
            0.5 + 0.5 * estimate * law["mu"][c, role] * np.array([-1.0, 1.0])[:, None]
        )
    np.testing.assert_allclose(
        hits[:, :3], reference.grade(law, choice[:, :3], side), rtol=0, atol=1e-14
    )
    truth = read.targets(side)
    bit = 0.5 + 0.5 * (policy["sign"] * truth[:, :2]).mean(2)
    route = 0.5 + 0.5 * (np.sign(policy["route"]) * truth[:, 2]).mean(-1)
    return hits, bit, route


def screen(hits, pair, passed):
    tickets = hits.mean((2, 3, 4, 6))

    def margin(scores):
        avg = scores.mean(-1)
        return avg[:, 0] - np.delete(avg, [0, 5], axis=1).max(1)

    gap = margin(tickets)
    leave = np.stack([margin(tickets[:, :, (pair != j).all(-1)]) for j in range(8)])
    mean = tickets.mean(-1)
    return {
        "mean": mean,
        "leave": leave,
        "gap": gap,
        "gain": mean[:, 0] - mean[:, 6],
        "damage": mean[:, 0] - mean[:, 5],
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12) & passed,
    }


def report():
    if LOCK != PINS[6951]:
        raise ValueError("Wrong forecasts")
    policy = io.load(src.file(6951, "policy"), LOCK)
    data = io.load(src.DEST, PINS[6948])
    law = io.load(echo.file(6926, "law"), PINS[6926])
    pair, side, lang, version = src.keys()
    np.testing.assert_array_equal(pair, data["pair"])
    rate, bit, route = grade(policy, side, law)
    return {
        "run": 6952,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6948, 6951)],
        "methods": src.METHODS,
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R6937 rates and R6943 unweighted sign accuracy. Gain is over R6945 reference replay. Damage is the hit loss from corrupting the receipt. All 12 alternatives except damage enter the primary gap.",
    }, {
        "rate": rate,
        "side": side,
        "lang": lang,
        "version": version,
        "bit": bit,
        "route": route,
        **screen(rate, pair, policy["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
