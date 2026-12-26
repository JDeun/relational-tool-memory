"""R5746. Replay only the prefix needed for the held-out capability."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_score as previous
import torch

from rtm_model.axis_memory import AxisMemory

run, score = previous.run, previous.score
REG = "93acd7d3fedead1d51f36013d284a3edc0a78bac"
LOCK = "eeab65076d77b68c1ab4c537ea85b908a33f136aad03394ea0c911a67390c619"
DEST = score.path(5746, "scope_stop")
ARMS = ("early", "two", "axis", "noRelation", "direct", "selected", "old", "all")
KEYS = ("run", "registration", "forecasts", "scoring", "arms", "fields", "fee")


def decision(study, ledger):
    survivors = study.survivors(ledger)
    possible = {"T" in run.SCOPES[run.CAUSES.index(name)] for name, _ in survivors}
    if len(possible) != 1:
        return None
    return possible.pop()


def prefix(history, responses, layout, *, force=False):
    """Only request the next receipt if the target's scope is still ambiguous."""
    old, probes, queries = run.tools.descriptors(*layout)
    initial = tuple(
        run.record(j, d, y)
        for j, (d, y) in enumerate(zip(old, history[:9], strict=True))
    )
    records = (*initial, run.record(9, probes[0], history[9]))
    study = run.study(probes, initial)
    changed = None
    epoch = object()
    for j in range(2):
        plan = study.plan(j, study.survivors(records), [None] * 3, epoch=epoch)
        action, bit = next(responses)
        if plan is None or plan.descriptor != probes[action]:
            raise ValueError("Unplanned probe")
        records = (*records, run.record(10 + j, probes[action], bit))
        changed = decision(study, records)
        if changed is not None and not force:
            break
    if changed is None:
        return None, (), queries, len(records) - 10
    if changed:
        cause, kept = run.selected(records, study)
        if cause < 0:
            raise ValueError("Shared change without identifiable scope")
    else:
        kept = initial
    return changed, kept, queries, len(records) - 10


def stream(v, i):
    for j in (0, 1):
        yield int(v["actions"][i, j]), int(v["evidence"][i, 10 + j])


@torch.no_grad()
def predict(v):
    torch.set_num_threads(1)
    m = run.make_memory()
    projector = AxisMemory(m, run.LOCK)
    output = []
    for i in range(len(v["ids"])):
        layout = tuple(map(int, v["layout"][i]))
        history = v["evidence"][i, :10]
        change, rows, queries, calls = prefix(history, stream(v, i), layout)
        full = prefix(history, stream(v, i), layout, force=True)
        if full[:3] != (change, rows, queries) or full[3] != 2:
            raise ValueError("Early stop changed the evidence")
        if change is None:
            raise ValueError("Unresolved scope in registered complete design")
        m.replace_observations(rows)
        pred, support = run.view(m, queries)
        ablated, _ = run.view(m, queries, remove=True)
        _, prob, ready = projector.project(rows).scores(queries)
        axis = torch.where(ready, prob, 0.5).double().numpy()
        # The direct rule needs only the original observations and a scope bit.
        nine = tuple(
            run.record(j, d, y)
            for j, (d, y) in enumerate(
                zip(run.tools.descriptors(*layout)[0], history[:9], strict=True)
            )
        )
        reference = np.array([run.direct(nine, 3 if change else 0) for _ in range(16)])
        direct = reference.mean(0)
        np.testing.assert_array_equal(direct, reference[0])
        base = v["predictions"][i]
        np.testing.assert_allclose(pred, base[0 if change else 1], rtol=0, atol=1e-7)
        np.testing.assert_array_equal(direct, base[-1])
        out = np.stack([pred, pred, axis, ablated, direct, *base[:3]])
        output.append(
            (out, calls, change, len(rows), np.stack([support, ready.numpy()]))
        )
    return {
        k: np.stack(arr)
        for k, arr in zip(
            ("predictions", "probes", "changed", "retained", "supported"),
            zip(*output, strict=True),
            strict=True,
        )
    }


def summarize(d, target, mechanism, policies):
    p = d["predictions"]
    calls = np.stack([d["probes"]] * len(ARMS), -1)
    calls[:, [1, 5, 7]] = 2
    calls[:, 6] = 0
    loss = ((p - target[:, None]) ** 2).mean(-1)
    accuracy = np.where(p == 0.5, 0.5, (p > 0.5) == target[:, None]).mean(-1)
    values = np.stack([loss, accuracy, loss + run.metrics.FEE * calls, calls], -1)
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite scope results")
    costs = values[:, :, 2]
    # Positive values favor early over selected and axis over early.
    delta = np.column_stack((costs[:, 5] - costs[:, 0], costs[:, 0] - costs[:, 2]))
    per_policy = np.zeros((64, 2))
    np.add.at(per_policy, policies, delta)
    np.testing.assert_array_equal(np.bincount(policies, minlength=64), 32)
    per_policy /= 32
    rng = np.random.Generator(np.random.PCG64(run.metrics.SEED))
    boot = per_policy[rng.integers(64, size=(5000, 64))].mean(1)
    ci = np.quantile(boot, [0.025, 0.975], axis=0).T
    winner = (delta.mean(0) >= 0.001) & (ci[:, 0] > 0)
    first = int(np.count_nonzero(calls[:, 0] == 1))
    stop_ok = np.array_equal(p[:, 0], p[:, 1]) and first >= len(p) / 4
    bycause = np.stack([values[mechanism == k].mean(0) for k in range(4)])
    return {
        "means": values.mean(0).tolist(),
        "byCause": bycause.tolist(),
        "difference": delta.mean(0).tolist(),
        "interval": ci.tolist(),
        "stopPass": bool(stop_ok),
        "earlyPass": bool(winner[0]),
        "axisPass": bool(winner[1]),
        "firstStop": first,
        "probes": int(calls[:, 0].sum()),
        "totalOriginal": int(calls[:, 1].sum()),
        "abstentions": (~d["supported"]).sum((0, 2)).tolist(),
    }, {
        "values": values,
        "byCause": bycause,
        "delta": delta,
        "policyDelta": per_policy,
        "bootstrap": boot,
    }


def report():
    score.source.prev.verify(run.DEST, previous.FORECAST)
    with np.load(run.DEST.with_suffix(".npz")) as f:
        v = {k: f[k] for k in ("ids", "actions", "evidence", "layout", "predictions")}
    d = predict(v)
    score.source.prev.verify(previous.DEST, LOCK)
    with np.load(previous.DEST.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(v["ids"], f["ids"])
        doc, raw = summarize(d, f["target"], f["mechanism"], f["policies"])
    doc.update(
        run=5746,
        registration=REG,
        forecasts=previous.FORECAST,
        scoring=LOCK,
        arms=ARMS,
        fields=run.metrics.FIELDS,
        fee=run.metrics.FEE,
        comparisons=["selected minus early", "early minus axis"],
        axes={
            "predictions": "episode, arm, target",
            "values": "episode, arm, field",
            "supported": "episode, single or axis, target",
            "byCause": "cause, arm, field",
            "delta": "episode, comparison",
        },
    )
    return doc, {**raw, **d, "ids": v["ids"]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
