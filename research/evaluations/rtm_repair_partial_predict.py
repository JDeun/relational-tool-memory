"""R6761. Freeze six answers per request and replay an isolated bad receipt."""

import numpy as np
import rtm_repair_fanout_predict as legacy
import rtm_repair_partial_data as src
import rtm_repair_partial_filter as renewal

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6761, "predict")
TIME = 42


def predict(w):
    u = legacy.policy.policy(w["seen"], src.receipt.observer(w, w["book"]))
    # Freeze one information-based purchase stream and pass no private state.
    flip = u["flip"][2]
    reply = u["reply"][2]
    large, _, _ = legacy.replay(w["seen"], flip, reply, legacy.prior())
    new, last = renewal.replay(w["seen"], flip, reply)
    wrong = reply.copy()
    wrong[..., TIME] ^= 1
    bad, invalid = renewal.replay(w["seen"], flip, wrong)
    answers = w["book"][np.arange(6)[:, None], w["variant"][..., TIME], 2 + TIME % 2]
    raw = u["raw"][2, ..., TIME]
    if not ((raw[..., None] == answers).sum(-1) == 1).all():
        raise ValueError("Ambiguous probe")
    wrong[..., TIME] = raw == answers[..., 1]
    np.testing.assert_array_equal(wrong, reply)
    fixed, repaired = renewal.replay(w["seen"], flip, wrong)
    np.testing.assert_array_equal(bad[..., : TIME + 1, :], new[..., : TIME + 1, :])
    restored = np.array_equal(fixed, new) and np.array_equal(last, repaired)
    np.testing.assert_allclose(last.sum(-1), 1.0, atol=1e-12, rtol=0)
    return {
        **u,
        "prior": renewal.prior(),
        "large": large,
        "new": new,
        "last": last,
        "fixed": fixed,
        "bad": bad,
        "restored": np.asarray(restored),
        "badDistance": abs(invalid - last).sum(-1),
        "repairDistance": abs(repaired - last).sum(-1),
    }


def report():
    w = io.load(src.DEST, PINS[6760])
    return {
        "run": 6761,
        "registration": REG,
        "sources": [PINS[k] for k in (6722, 6730, 6760)],
        "readers": src.READERS,
        "time": TIME,
        "paidPerMethod": int(np.prod(w["route"].shape[:-1])),
        "layout": "Only receipts from R6722 policy index 2 enter any comparison. Three 625-state methods precede old independent, uniform and structured 257. New, fixed, bad have axes method, environment, library, path, request, service. Flip at zero-based index 42, restoration from raw answer. All read before update.",
    }, predict(w)


if __name__ == "__main__":
    io.save(DEST, *report())
