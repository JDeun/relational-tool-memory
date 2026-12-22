"""R8156. Test contrarian evidence and shifted historical frequencies."""

import rtm_repair_memolinkchallenge_policy as p
from rtm_repair_memolinkchallenge_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "a71177f87b62d070c41e8c452fc398a2bdf513adc693a0c67b1a40a0cac16e90"
COMMIT = "1b0be405901edd0239299a17ff02160c40017488"
DEST = p.file(8156, "score")


def report():
    if PINS[8155] != LOCK:
        raise ValueError("Expected frozen decisions")
    h = io.load(p.DEST, LOCK)
    (_, _, bits, code), _, high, flipped = p.world()
    state = 2 * bits[:, 0] + bits[:, 1]
    nxt = p.old.future(p.SEED)
    return {
        "run": 8156,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "policies": p.POLICIES,
        "layout": "Fresh state and rule draws. Score the current and the previously unseen next situation. Reversal labels are used only for diagnostic slices. Detection strata are post-selection.",
    }, dict(
        state=state,
        code=code,
        nextState=nxt,
        high=high,
        flipped=flipped,
        **metrics(state, code, nxt, flipped, h),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
