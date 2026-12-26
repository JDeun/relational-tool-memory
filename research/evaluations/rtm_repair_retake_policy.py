"""R7267. Condition marginalization on observable edits and their confidence."""

import numpy as np
import rtm_repair_softread_policy as soft

PINS, io, dev = soft.PINS, soft.io, soft.dev
REG = "c2b65ce74e112fd8040bb123c897d0e79ac66c1c"
SOURCES = (7195, 7210, 7231, 7264)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-retake-{label}.json"


DEST = file(7267, "policy")


def rules(changed, confidence):
    if (
        changed.shape != confidence.shape
        or changed.dtype.kind != "b"
        or not ((confidence >= 0) & (confidence <= 1)).all()
    ):
        raise ValueError("Invalid observable edit")
    low = confidence < 0.75 - 1e-12
    return np.stack((~changed & low, ~changed, low), axis=-1)


def decide(slot, prob, state, v):
    if (
        slot.shape != (128,)
        or not np.isin(slot, range(16)).all()
        or state.shape != soft.PATH
        or prob.shape != (*soft.PATH, 4)
        or not np.isin(state, range(4)).all()
        or not (prob >= 0).all()
        or not np.allclose(prob.sum(-1), 1, atol=1e-12, rtol=0)
        or v.shape != (2, *soft.PATH[:-1], 128, 310)
        or v.min() < -1
        or v.max() > 1
    ):
        raise ValueError("Malformed orientation panel")
    c = np.take_along_axis(prob, state[..., None], -1)[..., 0]
    changed = state != np.arange(4)[None, :, None, None, None, None]
    actions = rules(changed, c)
    select = actions[..., slot, :]
    own = np.where(select, v[..., 0:1], v[..., 4:5])
    match = np.where(select[..., :1], v[..., 5:86], v[..., 229:310])
    return actions, np.concatenate([own, match], -1).astype(np.int8)


def inputs():
    b = io.load(soft.DEST, PINS[7264])
    for n, stop, pr, v in zip(
        soft.PANELS, (dev.first, dev.second, None), b["prob"], b["votes"], strict=True
    ):
        src = stop.src.panel.src if stop else soft.last.src
        idx = io.load(src.DEST, PINS[n])["index"]
        a = (
            io.load(stop.DEST, PINS[n + 9])
            if stop
            else io.load(soft.last.DEST, PINS[7231])
        )
        state = a["state" if stop else "stopState"][..., 1, :]
        yield idx[:, :2] @ [2, 1], pr, state, v


def report():
    result = [decide(*x) for x in inputs()]
    return {
        "run": 7267,
        "registration": REG,
        "sources": [PINS[n] for n in (*soft.PANELS, *SOURCES)],
        "layout": "Combine four hypotheses only if no edit AND low confidence, if no edit, if low confidence, then 81 matched direct controls. True means use all hypotheses.",
    }, {
        "actions": np.stack([r[0] for r in result]),
        "votes": np.stack([r[1] for r in result]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
