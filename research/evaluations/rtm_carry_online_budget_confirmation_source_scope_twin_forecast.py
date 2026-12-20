"""R5748. Blind paired forecasts with a one-probe intervention on C or T."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_run as memory
import rtm_carry_online_budget_confirmation_source_scope_twins as tools
import torch

score = memory.score
REG = "21a750210a4a3bd2c9ab1298922a2f3529c26bc1"
DEST = score.path(5748, "twin_predictions")
ARMS = (
    "c",
    "t",
    "both",
    "cOff",
    "tOff",
    "bothOff",
    "cDirect",
    "tDirect",
    "bothDirect",
    "old",
    "abstain",
)
KEYS = ("run", "registration", "weights", "arms")


def branch(m, old, queries, receipts):
    """Only the supplied probes can determine which records to project."""
    if tuple(receipts) not in ((2,), (3,), (2, 3)):
        raise ValueError("Expected C, T or both in order")
    old_effect = old[0].rejected ^ old[4].rejected
    effect = {j: old[j].rejected ^ r.rejected for j, r in receipts.items()}
    inferred = effect[3] if 3 in effect else effect[2]
    changed = inferred != old_effect
    records = old
    if changed:
        records = (
            *old[:4],
            *old[7:],
            *(r for j, r in receipts.items() if effect[j] == inferred),
        )
    m.replace_observations(records)
    prob, support = memory.view(m, queries)
    no_relation, _ = memory.view(m, queries, remove=True)
    y = old[3].rejected ^ inferred
    direct = np.array([y, y ^ old[0].rejected ^ old[7].rejected], dtype=float)
    outside = len(set(effect.values())) > 1
    return prob, no_relation, direct, support, changed, len(records), outside


@torch.no_grad()
def forecast(m, layout, history, c, t):
    # The three independent branches start from the same original observations.
    rows, probes, queries = tools.descriptors(*layout)
    old = tuple(
        memory.record(i, d, y)
        for i, (d, y) in enumerate(zip(rows, history, strict=True))
    )
    m.replace_observations(old)
    base, base_support = memory.view(m, queries)
    rc = memory.record(10, probes[2], c)
    rt = memory.record(11, queries[0], t)
    groups = [
        branch(m, old, queries, one) for one in ({2: rc}, {3: rt}, {2: rc, 3: rt})
    ]
    return {
        "predictions": np.stack(
            [g[k] for k in range(3) for g in groups] + [base, np.full(2, 0.5)]
        ),
        "support": np.stack([*(g[3] for g in groups), base_support]),
        "changed": [g[4] for g in groups],
        "retained": [g[5] for g in groups],
        "outside": groups[2][6],
    }


def run(saved=None):
    torch.set_num_threads(1)
    m = memory.make_memory()
    provider = tools.Provider() if saved is None else None
    data = []
    for i in range(tools.EPISODES):
        if provider is not None:
            layout = tools.layout(i)
            answers = (
                *provider.history(i),
                provider.alert(i),
                provider.probe(i, 2),
                provider.probe(i, 3),
            )
        else:
            layout = tuple(map(int, saved["layout"][i]))
            answers = tuple(map(int, saved["answers"][i]))
        if len(answers) != 12 or answers[9] == answers[4]:
            raise ValueError("Incomplete historical evidence")
        result = forecast(m, layout, answers[:9], answers[10], answers[11])
        data.append({**result, "layout": layout, "answers": answers})
    return {
        **{k: np.stack([r[k] for r in data]) for k in data[0]},
        "ids": np.arange(len(data)),
    }


def report(acquire):
    raw = DEST.with_suffix(".npz")
    if acquire:
        if raw.exists() or DEST.exists():
            raise FileExistsError("Use archived receipts")
        d = run()
    else:
        score.verify_pair(DEST)
        with np.load(raw) as saved:
            d = run(saved)
    return {
        "run": 5748,
        "registration": REG,
        "weights": memory.LOCK,
        "arms": ARMS,
        "count": len(d["ids"]),
        "executions": d["answers"].size,
        "axes": {
            "answers": "history nine, alert, C, T (both source parser calls)",
            "layout": "S, axis",
            "predictions": "episode arm target",
            "changed/retained": "episode then C-only T-only both",
            "support": "episode, C-only T-only both old, target",
            "outside": "C and T effects disagree",
        },
    }, d


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    score.source.store_results(*report(parser.parse_args().acquire), DEST, KEYS)
