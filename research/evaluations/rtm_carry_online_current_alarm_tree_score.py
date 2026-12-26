"""R2350–2351. Test all nonnegative subunit mixtures against frozen controls."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_bound as previous
import rtm_carry_online_current_alarm_tree as tree
import rtm_carry_online_current_alarm_value_score as score
import torch

test = score.test
old = test.old
INPUT = "6fcadc87701d6f703abd93ac78b6d9d8f4644743b72404b24ba2d0340817c4d3"
LOCK = "4694c3355baf3eebbac025328eec0bd8d1a790f52d7fef488003a6d2b3c90c66"
REF = "710593e2fa6e72bee2867adb5314b71a09744ad9b090bab89de275409dc0715b"
PHASES = tuple(dict.fromkeys((*test.dev.PHASES, *test.dev.PROTECTED)))


def controls(ctx):
    z, _ = old.verified(test.PATHS["0.8B"], "0.8B", test.LOCKS[0], ctx[0])
    outcomes = previous.controls(ctx, z)
    extra, _ = score.make_rule(ctx, LOCK, INPUT)(z, ctx[5]["direct"])
    for k, j in extra.items():
        if k in outcomes:
            np.testing.assert_array_equal(outcomes[k], np.eye(4)[j])
        outcomes[k] = np.eye(4)[j]
    return outcomes


def permissions(offset):
    opts = {}
    for name, path in (("causes", score.prior.fit.PATH), ("value", score.train.PATH)):
        with np.load(path) as f:
            assert f["names"][0] == "internal"
            v = f["tokens"][0]
            opts[name] = tree.allowed(v, offset)
    opts["union"] = tuple(
        a | b for a, b in zip(opts["causes"], opts["value"], strict=True)
    )
    opts["offset"] = (offset + 2 >= 0, offset - 2 < 0)
    return opts


def lower(c, flips, fire, wait):
    ok = previous.attainable(fire, wait)
    free = np.stack([previous.best(q, fire, wait, ok) @ test.W for q in c], -1)
    results = [
        tree.solve(c[:, i].transpose(1, 2, 0), flips[i], fire[i], wait[i], test.W)
        for i in range(len(flips))
    ]
    constrained = np.stack([v[0] for v in results])
    counts = np.array([v[1] for v in results])
    assert (constrained >= free - 1e-13).all()
    return {"path": free, "prefix": constrained}, {
        "flexible": float(((ok.sum(-1) > 1) @ test.W).mean()),
        "histories": int((counts > 1).sum()),
        "maxPolicies": int(counts.max()),
    }


def report(replay):
    path = score.train.PATH.with_name("rtm-autoresearch-2347-value.json")
    assert score.train.fit.model.sha(path) == REF
    reference = json.loads(path.read_text())["profiles"]["0.8B"]["brier"]
    ctx = test.prepare(replay)
    options = permissions(ctx[5]["relationOff"])
    probs = controls(ctx)
    assert set(probs) | {"none"} == set(reference)
    loss, base, masks = previous.costs(replay)
    costs = np.stack(
        [
            np.moveaxis((loss * masks[k].reshape(384, 1, 64)).sum(-1), 0, -1)
            for k in PHASES
        ]
    )
    scores = {k: (costs * p).sum(-1) @ test.W for k, p in probs.items()}
    none = np.stack(
        [(base * masks[k].reshape(384, 1, 64)).sum(-1) @ test.W for k in PHASES]
    )
    for k, v in {**scores, "none": none}.items():
        assert abs(v[0].sum() / masks["all"].sum() - reference[k]) < 1e-13
    bounds = {}
    meta = {}
    for name, (fire, wait) in options.items():
        vals, meta[name] = lower(costs, ctx[2], fire, wait)
        for mode, v in vals.items():
            for k in ("relationOff", "causes_internal", "value_internal"):
                if (
                    k == "relationOff"
                    or name in ("union", "offset")
                    or k.startswith(name + "_")
                ):
                    assert (v.T <= scores[k] + 1e-13).all()
            bounds[name, mode] = v.T
    for mode in ("path", "prefix"):
        for name in ("causes", "value"):
            assert (bounds["union", mode] <= bounds[name, mode] + 1e-13).all()
        assert (bounds["offset", mode] <= bounds["union", mode] + 1e-13).all()
    rows = {
        name: {mode: {"protect": {}} for mode in ("path", "prefix")} for name in options
    }
    for i, k in enumerate(PHASES):
        sums = {}
        for (name, mode), low in bounds.items():
            if k in test.dev.PHASES:
                for control, s in scores.items():
                    sums[name, mode, control] = s[i] - low[i]
            if k in test.dev.PROTECTED:
                sums[name, mode, "none"] = none[i] - low[i]
        summary = previous.summarize(sums, masks[k], ctx[-1])
        for (name, mode, control), v in summary.items():
            r = rows[name][mode]
            if control == "none":
                r["protect"][k] = v
            else:
                r.setdefault(k, {})[control] = v
    for pair in rows.values():
        for r in pair.values():
            r["excludedBy"] = [
                f"{k}/{name}"
                for k in test.dev.PHASES
                for name, v in r[k].items()
                if v["bounds"][0] <= 0
            ]
            r["excludedBy"] += [
                f"protect/{k}"
                for k, v in r["protect"].items()
                if min(v["panelMeans"]) < 0
            ]
    return {
        "run": 2351,
        "source": REF,
        "draws": len(ctx[-1]),
        "counts": meta,
        "bounds": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
