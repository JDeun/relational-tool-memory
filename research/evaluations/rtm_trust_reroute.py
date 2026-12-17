"""R1308. Close the feedback loop after one high-reliability execution check."""

import numpy as np
import rtm_trust_reserve as reserve
import torch

b, choice, plan, digest = reserve.b, reserve.choice, reserve.plan, reserve.digest
policy = plan.policy
age = policy.age
PATH = reserve.win.root / "rtm-autoresearch-1308-reroute.json.gz"
LOCK = "2079a63949159f1132bc8e6754e5f2e9d66d9dea607f31e44a47c92ef1e05ba3"
NAMES = ("conflict", "risk_25")
MODES = {
    "stale": (False, 8),
    "feedback": (True, 8),
    "budget": (False, 7),
    "both": (True, 7),
}


def select(args, h, fixed, stop, budget, read, price):
    # R1206 forward equations. Freeze all actions up to and including the check.
    first, prior, rows, error = args
    assert budget in (7, 8)
    n, k = len(rows), len(first)
    assert n == 64 and h.shape == (2, n)
    before = first.copy()
    recovered = np.zeros(k)
    temp = np.zeros((n, k))
    change = np.zeros_like(temp)
    fault = np.zeros_like(temp)
    result = np.empty((n, 4, 2))
    ledger, j = {}, 0
    for t, row in enumerate(rows):
        obs, base, same = age.decode(row, None, error)
        pred = temp @ obs
        evidence = pred.sum(-1)
        fault_weight = evidence @ fault
        changed = change.sum(1) @ pred

        def joint(
            base,
            same,
            old=before @ obs,
            new=changed,
            weight=fault_weight,
            restored=recovered @ obs,
        ):
            return np.stack((same * old, same * new, weight @ base, same * restored))

        current = joint(base, same)
        if row[3] is not None:
            options = [age.decode(row, r, error) for r in (0, 1)]
            table = np.stack([joint(b, s) for _, b, s in options], 1)
            assert np.max(abs(table.sum(1) - current)) < 1e-12
            score = policy.scores(table / current.sum())
            if t <= stop:
                take = t in fixed
            elif len(ledger) == 7:
                take = False
            else:
                take = policy.choose(
                    "active", j, budget - len(ledger), set(), t, price, score
                )
            j += 1
            if take:
                answer = read(t)
                assert answer in (0, 1)
                answer = int(answer)
                ledger[t] = answer
                _, base, same = options[answer]
                current = table[:, answer]
        norm = current.sum()
        assert norm > 0
        result[t] = current / norm
        prob = obs.sum(1)
        before *= same * prob / norm
        recovered *= same * prob / norm
        change *= same * evidence[:, None] / norm
        fault *= evidence[:, None] * base.sum(1) / norm
        temp *= prob
        np.divide(temp, evidence[:, None], out=temp, where=evidence[:, None] > 0)
        recovered += ((change + fault) * h[1, :, None]).sum(0)
        for branch in (change, fault):
            branch[1:] = branch[:-1] * (1 - h[1, :-1, None])
            branch[0] = 0.5 * h[0, t] * before
        temp[1:] = temp[:-1].copy()
        temp[0] = prior
        before *= 1 - h[0, t]
        assert (
            abs(before.sum() + recovered.sum() + change.sum() + fault.sum() - 1) < 1e-10
        )

    assert j == 32 and len(ledger) == 7 and {t for t in ledger if t <= stop} == fixed
    replay = choice.prefix(args, h, ledger, 64)[0]
    np.testing.assert_allclose(replay, result, atol=1e-10, rtol=0)
    return ledger, replay


def run(args, h, prices, base, source, name, mode):
    read_confirm, budget = MODES[mode]
    k = base["pick"][name]
    stop = base["steps"][k]
    bit = base["answers"][k]
    own = choice.add(args, stop, bit)
    fixed = set(base["steps"][: min(k + 1, 7)])
    calls = []

    def read(t):
        assert len(calls) < 7 and (not calls or t > calls[-1])
        calls.append(t)
        return source[t]

    ledger, replay = select(
        own if read_confirm else args, h, fixed, stop, budget, read, prices
    )
    assert calls == list(ledger)
    target = replay if read_confirm else choice.prefix(own, h, ledger, 64)[0]
    before = np.asarray(base["post"][k])
    np.testing.assert_allclose(
        target[: stop + 1], before[: stop + 1], rtol=0, atol=1e-10
    )
    if mode == "stale" or k >= 6:
        assert calls == base["steps"][:7] and list(ledger.values()) == base["replies"]
        np.testing.assert_allclose(target, before, rtol=0, atol=1e-10)
    return {
        "stop": stop,
        "answer": bit,
        "steps": calls,
        "replies": list(ledger.values()),
        "joint": target.tolist(),
    }


def verify(left, right):
    def events(v):
        return sorted(
            [(s, 0, r) for s, r in zip(v["steps"], v["replies"], strict=True)]
            + [(v["stop"], 1, v["answer"])]
        )

    stop = 64
    for (t, i, r), (s, j, u) in zip(events(left), events(right), strict=True):
        assert (t, i) == (s, j)
        if r != u:
            stop = t
            break
    np.testing.assert_allclose(
        left["joint"][:stop], right["joint"][:stop], rtol=0, atol=1e-10
    )
    return stop


def prepare():
    data = b.fresh.read(reserve.PATH)
    orig = b.fresh.read(plan.PATH)
    info = b.fresh.read(plan.price.PATH)
    assert digest(data) == LOCK and digest(orig) == data["source"] == choice.old.LOCK
    assert digest(info) == plan.PRICES
    prices = {k: np.array(v) for k, v in info["prices"].items()}
    rows = [None] * 128
    for i, _, _, _, _, args, h, _ in choice.paths(orig):
        all_checks = orig["paths"][i]["all"]
        source = dict(zip(all_checks["steps"], all_checks["replies"], strict=True))
        assert len(source) == 32
        rows[i] = {
            name + "_" + mode: run(
                args, h, prices, data["entries"][i], source, name, mode
            )
            for name in NAMES
            for mode in MODES
        }
    cuts = {
        key: [
            verify(a[key], c[key]) for a, c in zip(rows[::2], rows[1::2], strict=True)
        ]
        for key in rows[0]
    }
    return {"run": 1308, "source": LOCK, "paths": rows, "cut": cuts}


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, data)
    assert b.fresh.read(PATH) == data
    print(digest(data))
