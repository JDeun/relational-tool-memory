"""R5828. Unmask a shared check only for buyers and lock their individual checks."""

import numpy as np
import rtm_failure_log_mixture as mix
import rtm_failure_log_probes as probes

io = probes.io
REG = mix.REG
LOCK = "f5fb66facf048fcdc50bb74a03bfba8eb0f56f8a"
INPUT = "9015b4c97eb849bd0f4b7f310b81cb279331c77a9e31a5af77dd55250f2db9fb"
DEST = io.ROOT / "rtm-autoresearch-5828-failure-log-mixture-probes.json"


def read():
    v = io.load(mix.DEST, INPUT)
    x, h = mix.plan.blind.generate(mix.SEED)
    for key in x:
        np.testing.assert_array_equal(x[key], v[key])
    np.testing.assert_array_equal(v["pay"], v["checkRisk"] < v["skipRisk"])
    messages = io.load(mix.plan.packed.source.DEST, mix.plan.packed.LABELS)["messages"]
    return x, h, v, messages


def after(c, answer):
    if (
        not np.array_equal(c["pay"], answer != 2)
        or not np.isin(answer, [0, 1, 2]).all()
    ):
        raise ValueError("Forbidden order probe")
    forecast = c["mixed"].copy()
    for b, key in ((0, "no"), (1, "yes")):
        mask = answer == b
        forecast[mask] = c[key][mask]
    return forecast


def reapply(x, v, answers):
    for i, c in mix.policies(x, mix.plan.read()):
        for key in ("posterior", "pay", "skipRisk", "checkRisk"):
            np.testing.assert_array_equal(c[key], v[key][i])
        yield i, after(c, answers[i])


def report():
    x, h, v, messages = read()
    reply = probes.intervene(x, h["order"], v["pay"], messages)
    checks = np.empty((*reply.shape, 8), np.uint8)
    for i, p in reapply(x, v, reply):
        checks[i] = probes.cause.choose(p)
    observations, branches = probes.item_replies(x, checks, messages)
    np.testing.assert_array_equal(
        observations == 2, np.broadcast_to((checks == 0)[..., None], observations.shape)
    )
    return (
        {
            "run": 5828,
            "registration": REG,
            "lock": LOCK,
            "source": INPUT,
            "actualShared": int(v["pay"].any((0, 1)).sum()),
            "actualItemBranches": int((branches != 2).sum()),
            "axes": "reply=model,arm,batch with 2 if unpaid; checks adds item; observed adds cause; branches=batch,item,check,setting",
        },
        {
            "reply": reply,
            "checks": checks,
            "observed": observations,
            "branches": branches,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
