"""R1251. Decide when to spend one additional execution check before seeing its result."""

import numpy as np
import rtm_age_condition as condition
import rtm_trust_adapt_score as old
import torch

plan, b, root = old.plan, old.b, old.root
digest = plan.digest
PATH = root / "rtm-autoresearch-1251-options.json.gz"


def choices(conflict, risk, value):
    assert len(conflict) == len(risk) == len(value) == 8

    def stop(x):
        return next((i for i, v in enumerate(x) if v), 7)

    return {
        "conflict": stop(conflict),
        "value": stop(value >= 0.0005),
        **{f"risk_{n}": stop(risk >= n / 100) for n in (10, 25, 50)},
        **{f"fixed_{i + 1}": i for i in range(8)},
    }


def prefix(args, h, ledger, n):
    first, prior, rows, error = args
    scale = np.empty((1, n))
    z = plan.policy.age.filter_age(
        first, prior, rows[:n], ledger, error, h[None], evidence_out=scale
    )[0]
    return z, scale[0]


def add(args, step, bit, error=0.001):
    first, prior, rows, rate = args
    more = rows.copy()
    more[step] = condition.condition(rows[step], bit, error)
    return first, prior, more, rate


def options(args, h, ref):
    steps = ref["steps"]
    ledger = dict(zip(steps, ref["replies"], strict=True))
    z, e = prefix(args, h, ledger, 64)
    np.testing.assert_allclose(z, ref["joint"], rtol=0, atol=1e-10)
    chances = np.zeros((8, 2))
    proposed = np.zeros((8, 2, 4, 2))
    conflict = []
    for j, t in enumerate(steps):
        past = {s: v for s, v in ledger.items() if s <= t}
        conflict.append(int(args[2][t][3] != ledger[t]))
        for bit in (0, 1):
            q, f = prefix(add(args, t, bit), h, past, t + 1)
            np.testing.assert_array_equal(q[:t], z[:t])
            chances[j, bit] = f[t] / e[t]
            proposed[j, bit] = q[t]
    assert chances.min() > 0
    np.testing.assert_allclose(chances.sum(1), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        np.einsum("ij,ijkl->ikl", chances, proposed), z[steps], rtol=0, atol=1e-10
    )
    risk = chances[np.arange(8), 1 - np.asarray(ref["replies"])]
    p = proposed[:, :, :, 1].sum(-1)
    value = chances.prod(1) * (p[:, 1] - p[:, 0]) ** 2
    return {
        "steps": steps,
        "degraded": ref["replies"],
        "prob": chances.tolist(),
        "joint": proposed.tolist(),
        "conflict": conflict,
        "risk": risk.tolist(),
        "value": value.tolist(),
        "pick": choices(conflict, risk, value),
    }


def paths(original):
    records, key = plan.more.trial.load()
    assert key == plan.more.SOURCE
    rates, _ = plan.price.base.learn()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    for i, v in enumerate(plan.more.trial.versions):
        group, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with plan.more.trial.rep.active(v):
            for j, (g, args, _) in enumerate(
                plan.price.paths(weights, records[str(v)], family, 1)
            ):
                idx = ((group * 4 + family) * 8 + j) * 2 + side
                yield idx, i, v, j, g, args, rates[3], original["paths"][idx]["active"]
        print(v, flush=True)


def prepare():
    original = b.fresh.read(plan.PATH)
    assert digest(original) == old.LOCK
    out = [None] * 128
    for idx, i, v, j, g, args, h, ref in paths(original):
        assert out[idx] is None
        out[idx] = options(args, h, ref) | {
            "cohort": i,
            "version": v,
            "group": g,
            "matched": j,
        }
    for i, t in enumerate(original["firstDifference"]["active"]):
        a, c = out[2 * i : 2 * i + 2]
        count = sum(s < t for s in a["steps"])
        for key in ("steps", "degraded", "conflict", "risk", "value", "prob", "joint"):
            np.testing.assert_allclose(
                a[key][:count], c[key][:count], atol=1e-12, rtol=0
            )
        for name, k in a["pick"].items():
            l = c["pick"][name]
            assert k == l or min(k, l) >= count
    return {"run": 1251, "source": old.LOCK, "entries": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
