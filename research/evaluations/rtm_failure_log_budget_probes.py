"""R5831. Obtain purchased evidence for matched constrained and unrestricted methods."""

import numpy as np
import rtm_failure_log_budget as task
import rtm_failure_log_probes as probes

mix, io = task.mix, task.io
REG = task.REG
LOCK = "712f1f1ce68b7902529b09cf7313e8cb1049c8aa"
INPUT = "35f4619b28d1d644a388680c8f45b668f90c99ccfc08bb346c22d03729808fc0"
DEST = io.ROOT / "rtm-autoresearch-5831-failure-log-budget-probes.json"


def read():
    x, h = mix.plan.blind.generate(task.SEED)
    v = io.load(task.DEST, INPUT)
    for k, a in x.items():
        np.testing.assert_array_equal(v[k], a)
    if not (v["penalty"] <= v["limit"] + 1e-12).all():
        raise ValueError("Unverified constraints")
    messages = io.load(mix.plan.packed.source.DEST, mix.plan.packed.LABELS)["messages"]
    return x, h, v, messages


def reapply(x, v, reply):
    if not np.array_equal(reply != 2, v["pay"]):
        raise ValueError("Missing or unexpected reply")
    prior = probes.cause.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    for (j, a), c in mix.policies(x, mix.plan.read()):
        result = task.optimize(prior, c)
        for name, value in result.items():
            np.testing.assert_array_equal(value, v[name][j, a])
        np.testing.assert_array_equal(v["pay"][j, a + len(mix.ARMS)], c["pay"])
        for k in (a, a + len(mix.ARMS)):
            yield (j, k), task.after(prior, c, v["weight"][j, k], reply[j, k])


def report():
    x, h, v, messages = read()
    answer = probes.intervene(x, h["order"], v["pay"], messages)
    checks = np.empty((*answer.shape, 8), np.uint8)
    for i, p in reapply(x, v, answer):
        checks[i] = probes.cause.choose(p)
    observed, branches = probes.item_replies(x, checks, messages)
    return (
        {
            "run": 5831,
            "registration": REG,
            "lock": LOCK,
            "source": INPUT,
            "shared": int(v["pay"].any((0, 1)).sum()),
            "itemBranches": int((branches != 2).sum()),
            "axes": "reply=model,arm,batch, 2 only if ignored; checks adds item; observed adds cause; branches=batch,item,check,setting",
        },
        {"reply": answer, "checks": checks, "observed": observed, "branches": branches},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
