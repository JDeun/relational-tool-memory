"""R7184. Re-evaluate late fusion with access-matched external controls."""

import numpy as np
import rtm_repair_widefusion_policy as p
from rtm_repair_causeuse_score import expectations

io, PINS = p.io, p.PINS
DEST = p.file(7184, "score")
LOCK = "05b97c34c48a0119dbc1852eaa5b6357bd515f564d0ce7dc09706eb345186f29"
COMMIT = "26c22c5a94940b72a0ac6afd6c08234a665f9223"
GAPS = ("lateU", "queryPlusU", "bestDirectSame", "bestDirectAll", "bestOtherInternal")


def evaluate(bank, state, mass, index, passed):
    rows, _ = expectations(bank, state, mass, index, passed, 44)

    def differences(keep):
        pooled = rows[keep].mean((0, 2))
        direct = pooled[..., p.DIRECT]
        best = np.stack(
            [
                pooled[..., 6, 24],
                pooled[..., 6, 23],
                direct[..., 6, :].max(-1),
                direct.max((-1, -2)),
                pooled[..., 23:25].max((-1, -2)),
            ],
            axis=-1,
        )
        return pooled[..., 6, 0, None] - best

    delta = differences(np.ones(16, bool))
    leave = np.stack([differences(np.arange(16) // 2 != i) for i in range(8)])
    accepted = (
        (delta[0] >= 0.01 - 1e-12) & (leave[:, 0].min(0) > 1e-12) & passed[:, None]
    )
    return {
        "mean": rows.mean(0),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7183] != LOCK:
        raise ValueError("Control bank changed")
    f = io.load(p.DEST, LOCK)
    state = io.load(p.prior.DEST, PINS[7174])["state"]
    index = io.load(p.panel.src.DEST, PINS[7168])["index"]
    passed = io.load(p.panel.src.file(7173, "verify"), PINS[7173])["passed"]
    mass = io.load(p.prior.old.cal.file(7160, "score"), PINS[7160])["mass"]
    prior = io.load(p.prior.file(7175, "score"), PINS[7175])
    result = evaluate(f["bank"], state, mass, index, passed)
    if not np.allclose(result["mean"][..., :25], prior["mean"], atol=1e-12, rtol=0):
        raise ValueError("R7175 changed")
    return {
        "run": 7184,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7168, 7173, 7174, 7175, 7183)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.prior.POLICIES,
        "readers": p.READERS,
        "gaps": GAPS,
        "layout": "Late fusion with the verified monitor minus each comparator on the same R7175 data. Prior regimes and error-persistence grid unchanged. This is an expanded diagnostic comparison.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
