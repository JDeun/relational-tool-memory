"""R5835. Obtain purchased evidence for matched constrained and unrestricted methods."""

import numpy as np
import rtm_failure_log_adjusted as task
import rtm_failure_log_probes as probes

mix, io = task.mix, task.io
REG = task.REG
LOCK = "a512858ca163809437135858a2e4c3151b6ece79"
INPUT = "2cccc47a8896576966afed4fb04e45c5b4d871a33c949e81eb13d4b9549f7e7c"
DEST = io.ROOT / "rtm-autoresearch-5835-failure-log-adjusted-probes.json"


def read():
    x, h = mix.plan.blind.generate(task.SEED)
    v = io.load(task.DEST, INPUT)
    for k, a in x.items():
        np.testing.assert_array_equal(v[k], a)
    messages = io.load(mix.plan.packed.source.DEST, mix.plan.packed.LABELS)["messages"]
    return x, h, v, messages


def reapply(x, v, reply):
    if not np.array_equal(reply != 2, v["pay"]):
        raise ValueError("Missing or unexpected reply")
    prior = probes.cause.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    for idx, c, buy, weight in task.options(x, mix.plan.read(), task.prices()):
        np.testing.assert_array_equal(c["posterior"], v["posterior"][idx])
        np.testing.assert_array_equal(buy, v["pay"][idx])
        np.testing.assert_array_equal(weight, v["weight"][idx])
        yield idx, task.penalty.budget.after(prior, c, weight, reply[idx])


def report():
    x, h, v, messages = read()
    answer = probes.intervene(x, h["order"], v["pay"], messages)
    checks = np.empty((*answer.shape, 8), np.uint8)
    for i, p in reapply(x, v, answer):
        checks[i] = probes.cause.choose(p)
    observed, branches = probes.item_replies(x, checks, messages)
    return (
        {
            "run": 5835,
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
