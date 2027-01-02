"""FAIRLEAD. Store every measurement, gate only its use in the last write."""

from itertools import product

import rtm_repair_memodaydory_cutwater as cw
import torch

SEEDS = range(1495101, 1495109)


def enter(hard):
    return (hard > 0).all(1)


def apply(hard, original, observed):
    """Both tables come from interventions. The gate cannot see true signs."""
    if not torch.equal(original[:, :, :3], observed[:, :, :3]):
        raise ArithmeticError("Only the 11 entry may change")
    return torch.where(enter(hard)[:, None, None], observed, original)


def training_tables(t, e, hard):
    prior = cw.infer(e.original)[t.tools]
    observed = cw.infer(e.measured)[t.tools]
    writes = torch.cat((prior, apply(hard, prior, observed)))
    # The forced outcomes for each time use its desired relation even when
    # the estimate would close the gate and miss an appropriate update.
    labels = cw.target(t.forced.repeat(2, 1), torch.cat((prior, observed)))
    return writes, labels


def heads(net, t, e, hard, soft):
    writes, labels = training_tables(t, e, hard)
    code = cw.memory(cw.probabilities(hard).repeat(2, 1), writes)
    x = t.x.repeat(2, 1, 1)
    h = cw.layer(net, x, code)
    clean = net.layer(x, 0)[:, None, -1].expand(-1, 2, -1)

    def fit(value):
        return cw.b.train_read(cw.feature(value), labels)

    return {
        "internal": fit(h[:, :, -1]),
        "pre": fit(code),
        "output": fit(clean + code),
        "clean": fit(clean),
        "ungated": cw.heads(net, t, e, hard)["internal"],
        "soft": cw.heads(net, t, e, soft)["internal"],
    }


def endpoint(net, triangle, x, hard, soft, prior, observed, w):
    table = apply(hard, prior, observed)
    code, h, pred, err = cw.endpoint(net, triangle, x, hard, hard, table, w)
    # CUTWATER's first logit input is now hard. Name the duplicated direct
    # controls by their table rather than by their position estimator.
    del pred["hardProduct"], pred["hardBinary"]
    for key, logits in (("ungated", hard), ("soft", soft)):
        raw = cw.memory(cw.probabilities(logits), observed)
        state = cw.layer(net, x, raw)
        pred[key] = cw.feature(state[:, :, -1]) @ w[key]
        pred[key + "Product"] = raw[:, :, 4:].sum(2)
        pred[key + "Binary"] = cw.target(logits, observed)
    # In the exact two-bit lookup, 11 matters only when both signs are
    # positive anyway. This invariant does not apply to product scores.
    if not torch.equal(pred["binary"], pred["ungatedBinary"]):
        raise ArithmeticError("A disabled entry affected direct lookup")
    if not all(
        z.shape == table.shape[:2] and z.isfinite().all() for z in pred.values()
    ):
        raise ArithmeticError("Invalid scores")
    return code, h, pred, err


def replay(net, v, e, hard, head, initial, final):
    """Replace one history at a time, even when its inferred table agrees."""
    prior = cw.infer(e.original)[v.tools]
    probs = cw.probabilities(hard)

    def run(events):
        stored = cw.infer(events)[v.tools]
        code = cw.memory(probs, apply(hard, prior, stored))
        h = cw.layer(net, v.x, code)
        return stored, code, h, cw.feature(h[:, :, -1]) @ head

    base = run(e.original)
    end = (cw.infer(e.measured)[v.tools], *final[:2], final[2]["internal"])
    for a, b in zip(base, (prior, *initial[:2], initial[2]["internal"]), strict=True):
        if not cw.b.identical(a, b):
            raise ArithmeticError("Initial replay mismatch")
    changes = {}
    visits = torch.zeros_like(base[-1], dtype=torch.long)
    for tool, mode in product(range(8), range(2)):
        scope = (v.tools[:, None] == tool) & (torch.arange(2) == mode)
        if not scope.any():
            raise ArithmeticError("Empty intervention")
        visits += scope
        events = cw.replace(e, tool, mode)
        new, undo, redo = run(events), run(e.original), run(events)
        changed = (new[0] != base[0]).any(2)
        active = scope & enter(hard)[:, None] & changed
        update = {"requests": int(scope.sum()), "active": int(active.sum())}
        for key, a, z, old, again, expected in zip(
            ("stored", "writes", "states", "scores"),
            base,
            new,
            undo,
            redo,
            end,
            strict=True,
        ):
            allowed = scope if key == "stored" else active
            if not (
                cw.b.identical(a, old)
                and cw.b.identical(z, again)
                and cw.b.identical(a[~allowed], z[~allowed])
                and cw.b.identical(z[scope], expected[scope])
            ):
                raise ArithmeticError("Unrelated, gated or restored state changed")
            if key == "states" and not cw.b.identical(a[:, :, :-1], z[:, :, :-1]):
                raise ArithmeticError("Earlier position changed")
            update[key] = int(
                (a[scope] != z[scope]).reshape(int(scope.sum()), -1).any(1).sum()
            )
        changes[f"{tool}-{mode}"] = update
    if not torch.all(visits == 1):
        raise ArithmeticError("Incomplete intervention coverage")
    return changes


def diagnostics(v, hard, prior, observed, before, after):
    """Count gate decisions per expression and actual answer changes per mode."""
    true11 = enter(v.forced)
    chosen = enter(hard)
    revised = prior[:, :, 3] != observed[:, :, 3]
    delta = (before > 0) != (after > 0)
    required = revised & true11[:, None]
    actual = cw.target(v.forced, observed) > 0
    if torch.any(delta & ~(chosen[:, None] & revised)):
        raise ArithmeticError("Inactive correction changed a prediction")
    out = {}
    for key, mask in {
        "all": torch.ones_like(chosen),
        "forced": v.correction >= 2,
        "ordinary": v.correction < 2,
        "long": v.gap > 2,
        "short": v.gap <= 2,
    }.items():
        rows = mask[:, None]
        missed = required & ~delta
        unwanted = ~required & delta
        out[key] = {
            "expressions": int(mask.sum()),
            "entered": int((mask & chosen).sum()),
            "true11": int((mask & true11).sum()),
            "falsePositive": int((mask & chosen & ~true11).sum()),
            "falseNegative": int((mask & ~chosen & true11).sum()),
            "requiredMissed": int((rows & missed).sum()),
            "missedDespiteEntry": int((rows & missed & chosen[:, None]).sum()),
            "unwanted": int((rows & unwanted).sum()),
            "wrongTransition": int((rows & (delta != required)).sum()),
            "wrongFinal": int((rows & ((after > 0) != actual)).sum()),
        }
    return out


def criteria(changes):
    a, b = (changes["all"][key] for key in ("internal", "ungated"))
    checks = {
        "fewerUnwanted": a["unwanted"] < b["unwanted"],
        "fewerLost": a["lost"] < b["lost"],
        "preserveRequired": a["movedRequired"] >= b["movedRequired"],
        "preserveHits": a["newHits"] >= b["newHits"],
    }
    return {
        **checks,
        "pass": all(checks.values()),
        "fewerOffTargetLost": a["lost"] - a["lostRequired"]
        < b["lost"] - b["lostRequired"],
        "preserveFixedRequired": a["fixedRequired"] >= b["fixedRequired"],
    }


def trial(seed):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    triangle = cw.Dory(cfg, w, cw.parallel)
    t, v = cw.ss.scene(seed, 0), cw.ss.scene(seed, 1)
    n = len(t.x)
    fit = cw.g.fit(torch.cat((t.x, v.x)), t.forced, t.tools)
    read = heads(net, t, cw.evidence(t), fit.hard_logits[:n], fit.logits[:n])
    e = cw.evidence(v)
    prior, confirmed = cw.infer(e.original), cw.infer(e.measured)
    original, observed = prior[v.tools], confirmed[v.tools]
    hard, soft = fit.hard_logits[n:], fit.logits[n:]
    initial, final = (
        endpoint(net, triangle, v.x, hard, soft, original, table, read)
        for table in (original, observed)
    )
    restored = replay(net, v, e, hard, read["internal"], initial, final)
    # Validation truth is accessed only after predictions and replays.
    if not torch.equal(confirmed, e.truth):
        raise ArithmeticError("Intervention did not identify the relation")
    result = cw.compare(v, initial[2], final[2], original, e.truth[v.tools])
    gate = diagnostics(
        v, hard, original, observed, initial[2]["internal"], final[2]["internal"]
    )
    result.update(
        replay=restored,
        restored=True,
        gate=gate,
        criteria=criteria(result["changes"]),
        maxError=max(initial[3], final[3]),
    )
    return result


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = {str(seed): trial(seed) for seed in SEEDS}
    total = {}
    for row in rows.values():
        for key in ("before", "measures", "changes", "gate", "criteria", "wins"):
            cw.ss.add_counts(total.setdefault(key, {}), row[key])
        for updates in row["replay"].values():
            cw.ss.add_counts(total.setdefault("moved", {}), updates)
    return {
        **total,
        "seeds": rows,
        "maxError": max(r["maxError"] for r in rows.values()),
        "gatePass": all(r["criteria"]["pass"] for r in rows.values()),
        "strictPass": all(r["strictPass"] for r in rows.values()),
        "otherControlsPass": all(r["otherControlsPass"] for r in rows.values()),
    }


if __name__ == "__main__":
    print(cw.ss.display(report()))
