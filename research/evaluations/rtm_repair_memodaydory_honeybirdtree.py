"""Wrong priors and the price of a correction after actual utterance."""

import json

import rtm_repair_memodaydory_bellfinch as b


def trial(n, q):
    best = b.run(n, q)
    control = b.run(n, q, 1)
    skip = b.run(n, q, available=False)
    actions = {
        k: b.run(n, q, force=k)["loss"]
        for k in ("answer", "hold", "verify", "calibrate")
    }
    assert best["loss"] == min(actions.values()) <= min(control["loss"], skip["loss"])
    audit = []
    for k in (0, 1):
        phases = []
        for s in (1 - k, k, 1 - k, k):
            p = b.update(b.HALF, b.cal(q), s)[1]
            phases.append((p, int(p >= b.HALF), b.plan(n, p, False, q, 1)[1]))
        assert phases[:2] == phases[2:]
        audit.append(phases)
    history = {
        mode: b.run(n, q, repair=mode, force="calibrate")
        for mode in ("now", "late", "never")
    }
    assert all(v["stats"][3] == 1 for v in history.values())
    return {
        "n": n,
        "q": q,
        "best": best,
        "fixed": control,
        "skip": skip,
        "forced": actions,
        "ledger": audit,
        "repair": history,
    }


def study():
    return [trial(n, b.Q(i, 4)) for i in range(5) for n in (1, 2, 3, 6, 12)]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
