"""R6955. Compare order reversal with equal-direction and direct readouts."""

import numpy as np
import rtm_repair_echo_data as echo
import rtm_repair_readback_score as base
import rtm_repair_relayflip_policy as src

io, PINS = src.io, src.PINS
LOCK = "14685459cffcaa5246c387f59b2e208afbacb867af5db89b58c9873223532469"
COMMIT = "ff372bc4f97b82bc6dd0514b3dd75d3db39ee93a"
DEST = src.file(6955, "score")


def compare(rate, prior, pair):
    new = rate.mean((2, 3, 4, 6))
    before = prior.mean((2, 3, 4, 6))
    candidates = np.concatenate(
        [np.delete(a, 5, axis=1) for a in (new, before)], axis=1
    )

    def margin(x):
        y = x.mean(-1)
        return y[:, 0] - y[:, 1:].max(1)

    leave = np.stack([margin(candidates[:, :, (pair != j).all(-1)]) for j in range(8)])
    diff = margin(candidates)
    mean = new.mean(-1)
    return {
        "mean": mean,
        "leave": leave,
        "gap": diff,
        "gain": mean[:, 0] - before[:, 2].mean(-1),
        "toExplicit": mean[:, 0] - mean[:, 6],
        "candidate": (diff >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6954] != LOCK:
        raise ValueError("Wrong forecasts")
    p = io.load(src.DEST, LOCK)
    prior = io.load(src.data.file(6952, "score"), PINS[6952])
    law = io.load(echo.file(6926, "law"), PINS[6926])
    pair = io.load(src.data.DEST, PINS[6948])["pair"]
    rate = base.grade(law, p["choice"], prior["side"])
    target = src.read.targets(prior["side"])
    bit = 0.5 + 0.5 * (p["sign"] * target[:, :2]).mean(2)
    role = 0.5 + 0.5 * (np.sign(p["route"]) * target[:, 2]).mean(-1)
    return {
        "run": 6955,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6948, 6952, 6954)],
        "methods": src.METHODS,
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R6952 expectations. Gain over additive with no sign reversal and gap against controls across R6952 and R6955. Both damaged receipts excluded.",
    }, {"rate": rate, "bit": bit, "route": role, **compare(rate, prior["rate"], pair)}


if __name__ == "__main__":
    io.save(DEST, *report())
