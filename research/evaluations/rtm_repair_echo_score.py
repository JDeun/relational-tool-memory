"""R6928. Grade each policy on the requested tool, including post-probe drift."""

import numpy as np
import rtm_repair_echo_data as src
import rtm_repair_slotrepeat_data as old

io, PINS = src.io, src.PINS
DEST = src.file(6928, "score")
LOCK = "cc41320b3547181b4d0616dcc3e78bb0a24e78580cf9c67d7619dfd8117ea8a6"
COMMIT = "c051d811504ab2a5fadb99e17e029f5349c517dd"


def rates(law, answers, side):
    # Convert each unnormalized moment into P(signal, target sign) and
    # sum the mass of the signs matched by the first and later answers.
    first = law["first"].mean(0)
    receipt = law["mass"].mean(0)
    fixed = []
    informed = []
    for i, r in enumerate(src.DRIFT):
        remaining = np.array([[1 - r, r], [r, 1 - r]]) @ law["mu"]
        later = (law["mass"].reshape(2, -1).T @ remaining / 2).reshape(10, 2, 2)
        for j, out in ((0, fixed), (i, informed)):
            total = np.zeros(answers[j].shape[:-2])
            for phase, signal in enumerate((first, later)):
                for s in range(2):
                    target = (side != s).astype(int)
                    hit = np.zeros_like(total[:, :, :, :, s])
                    for sign in (-1, 1):
                        prob = ((receipt[:, :, None] + sign * signal) / 2).transpose(
                            2, 0, 1
                        )[target]
                        right = answers[j, :, :, :, :, s, ..., phase] == sign
                        hit += (right * prob).sum(-1)
                    for k, n in enumerate(src.HORIZON):
                        total[k, :, :, :, s] += hit[k] * ((n - 1) if phase else 1) / n
            out.append(total)
    return np.stack(fixed), np.stack(informed)


def summary(fixed, chosen, pair):
    # Average displays, assignments and first polarities. Remove either
    # endpoint before recomputing the best competing action and reader.
    stable = fixed[0, 1].mean((2, 3, 4))
    adaptive = chosen[0, 1, ..., 0].mean((2, 3, 4))
    base = stable[:, 0, :, 0]
    comparison = np.concatenate(
        [stable[:, 1:, :, 1:], adaptive[:, 1:, :, None]], axis=-1
    )

    def gap(mask):
        return adaptive[:, 0, mask].mean(1) - comparison[:, :, mask].mean(2).max((1, 2))

    overall = gap(np.ones(64, dtype=bool))
    leave = np.stack([gap((pair != k).all(1)) for k in range(8)])
    delta = adaptive[:, 0].mean(1) - base.mean(1)
    return {
        "gain": delta,
        "gap": overall,
        "leave": leave,
        "unique": (overall >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if LOCK != PINS[6927]:
        raise ValueError("Unexpected policy")
    data = io.load(old.DEST, PINS[6919])
    side = io.load(old.file(6923, "score"), PINS[6923])["side"]
    law = io.load(src.file(6926, "law"), PINS[6926])
    plan = io.load(src.file(6927, "policy"), LOCK)
    fixed, informed = rates(law, plan["answer"], side)
    chosen = np.take_along_axis(fixed, plan["which"][0][None], axis=-1)
    aware = np.take_along_axis(informed, plan["which"], axis=-1)
    prob = (plan["which"] != 0).mean(axis=(4, 5, 6, 7))
    gross = chosen.mean(axis=(4, 5, 6, 7))
    net = (
        gross
        - src.FEE * prob[0][None] / np.array(src.HORIZON)[None, :, None, None, None]
    )
    return {
        "run": 6928,
        "registration": src.REG,
        "sources": [PINS[i] for i in (6919, 6923, 6926, 6927)],
        "freeze": LOCK,
        "commit": COMMIT,
        "actions": src.ACTIONS,
        "drift": src.DRIFT,
        "horizon": src.HORIZON,
        "layout": "Gross per-conflict hit by actual switch, duration, model, reader, display, strong side, polarity, ticket, action. Fixed and chosen assume stability. Informed and aware know switch probability. Net subtracts 0.05 per probe per block. Primary comparison uses stable eight-conflict blocks and exactly one call.",
    }, {
        "side": side,
        "fixed": fixed,
        "informed": informed,
        "chosen": chosen,
        "aware": aware,
        "calls": prob,
        "gross": gross,
        "net": net,
        **summary(fixed, chosen, data["pair"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
