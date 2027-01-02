"""R1317. Jointly price active-state and tool variance before signed confirmation."""

import numpy as np
import rtm_trust_reserve as original
import torch

plan, choice, b, digest = original.plan, original.choice, original.b, original.digest
root = original.win.root
PATH = root / "rtm-autoresearch-1317-sites.json.gz"
MIX = {"q25": 0.25, "q50": 0.5, "q75": 0.75}
ARMS = ("active", *MIX, "value")
GATES = ("risk", "conflict")
PRIMARY = "q50_risk"


def blend(a, v, means):
    return {k: (1 - f) * a / means[0] + f * v / means[1] for k, f in MIX.items()}


def prices():
    data = b.fresh.read(plan.price.PATH)
    assert digest(data) == plan.PRICES
    a, v = [
        np.array([[z[k] for z in row] for row in data["scores"]])
        for k in ("active", "value")
    ]
    means = [float(a.mean()), float(v.mean())]
    assert min(means) > 0
    table = {k: plan.price.old.prices(x) for k, x in blend(a, v, means).items()}
    for key, x in (("active", a), ("value", v)):
        table[key] = plan.price.old.prices(x)
        np.testing.assert_array_equal(table[key], data["prices"][key])
    return table, means


def schedule(args, h, lookup, name, table, means, tail=None):
    def extra(joint, *unused):
        s = plan.policy.scores(joint / joint.sum())
        return blend(s["active"], s["value"], means)

    calls = []

    def read(t):
        if len(calls) == 7 and tail is not None:
            return tail
        calls.append(t)
        return lookup[t]

    used, z, _ = plan.policy.trace(*args, h, set(), read, name, table, extra=extra)
    assert len(calls) == (8 if tail is None else 7)
    return used, z


def prior(args, h, steps, replies):
    assert len(replies) == 7 and len(steps) == 8
    ledger = dict(zip(steps[:7], replies, strict=True))
    before, mass = choice.prefix(args, h, ledger, 64)
    picks = {k: 7 for k in GATES}
    risk = []
    for j, t in enumerate(steps[:7]):
        opposite = 1 - replies[j]
        _, other = choice.prefix(
            choice.add(args, t, opposite),
            h,
            {s: r for s, r in ledger.items() if s <= t},
            t + 1,
        )
        p = float(other[t] / mass[t])
        assert 0 <= p <= 1
        risk.append(p)
        if p >= 0.25 and picks["risk"] == 7:
            picks["risk"] = j
        if args[2][t][3] != replies[j] and picks["conflict"] == 7:
            picks["conflict"] = j
    return {"seven": before.tolist(), "picks": picks, "risk": risk}


def prepare():
    table, means = prices()
    orig = b.fresh.read(plan.PATH)
    old = b.fresh.read(choice.PATH)
    assert digest(orig) == choice.old.LOCK and digest(old) == original.win.signed.LOCK
    out = [None] * 128
    for i, _, v, _, g, args, h, _ in choice.paths(orig):
        checks = orig["paths"][i]["all"]
        lookup = dict(zip(checks["steps"], checks["replies"], strict=True))
        rows = {}
        for name in ARMS:
            used, z = schedule(args, h, lookup, name, table, means)
            steps = list(used)
            replies = list(used.values())
            fake, other = schedule(args, h, lookup, name, table, means, 1 - replies[-1])
            assert list(fake) == steps
            np.testing.assert_array_equal(z[: steps[-1]], other[: steps[-1]])
            data = prior(args, h, steps, replies[:7])
            np.testing.assert_allclose(
                data["seven"][: steps[-1]], z[: steps[-1]], atol=1e-10, rtol=0
            )
            rows[name] = data | {
                "steps": steps,
                "replies": replies,
                "joint": z.tolist(),
            }
            if name in ("active", "value"):
                ref = orig["paths"][i][name]
                assert steps == ref["steps"] and replies == ref["replies"]
                np.testing.assert_allclose(z, ref["joint"], atol=1e-10, rtol=0)
            if name == "active":
                ref = old["entries"][i]
                np.testing.assert_allclose(
                    data["risk"], ref["risk"][:7], atol=1e-10, rtol=0
                )
                assert data["picks"] == {
                    "risk": ref["pick"]["risk_25"],
                    "conflict": ref["pick"]["conflict"],
                }
        wanted = sorted(
            {r["steps"][j] for r in rows.values() for j in r["picks"].values()}
        )
        out[i] = {"version": v, "group": g, "arms": rows, "wanted": wanted}
    for left, right in zip(out[::2], out[1::2], strict=True):
        for name in ARMS:
            plan.verify(left["arms"][name], right["arms"][name])
    return {
        "run": 1317,
        "source": choice.old.LOCK,
        "training": plan.PRICES,
        "means": means,
        "prices": {k: v.tolist() for k, v in table.items()},
        "entries": out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), doc["means"], sum(len(r["wanted"]) for r in doc["entries"]))
