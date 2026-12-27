"""LOBSTER. Revise a committed early write with an action-indexed paid ledger.

The fixed trace can reconsider b but cannot fabricate an answer for a changed
choice. The defer trace stops before the feedback token on a changed a. Only
the fresh trace can purchase an outcome, once per newly selected test. BZ
does not depend on a or its noisy observation, so the same already selected
b is still valid for this event. Retracting a revision does not erase a bill.
"""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_orca as o
import torch

MASTERS = tuple(2002001 + 100 * j for j in range(4))
POLICIES = ("replay", "defer", "fresh")
TOL = 1e-8


def audit_seeds(masters):
    names = ("network", "train", "selection", "test", "parameters", "fresh")
    plan = [{name: key + i for i, name in enumerate(names)} for key in masters]
    flat = [v for row in plan for v in row.values()]
    if len(set(flat)) != len(flat) or not all(2002001 <= x <= 2002999 for x in flat):
        raise ValueError("seed collision or out of range")
    return plan


def draw(seed, n, lo, polarity, training=False):
    rng = torch.Generator().manual_seed(seed)

    def rand(k, *shape):
        return torch.randint(k, (n, *shape), generator=rng)

    def sign():
        return 2 * rand(2) - 1

    a, beta, z, y = (sign() for _ in range(4))
    reports = torch.stack([a, beta], 1) * torch.tensor(polarity)
    reports *= torch.where(rand(16, 2) < torch.tensor([15, 13]), 1, -1)
    x = o.Inputs(lo + rand(4), reports.to(o.DT))
    labels = o.Labels(a, beta * z, y)
    return o.Trial(
        x, labels, o.Device(labels, z, rand(16, 2)), sign() if training else None
    )


def fresh_oracle(device, seed):
    """One new draw per event and stage. Only requested rows are revealed."""
    noise = torch.randint(
        16, device.noise.shape, generator=torch.Generator().manual_seed(seed)
    )
    used = torch.zeros_like(noise, dtype=torch.bool)

    def ask(stage, idx, actions):
        if used[idx, stage].any() or idx.unique().numel() != len(idx):
            raise ValueError("repeated purchase")
        used[idx, stage] = True
        correct = device.labels[stage]
        truth = device.z if stage == 0 else device.labels.answer
        return o.Device.emit(actions, correct[idx], truth[idx], noise[idx, stage])

    return ask


class Ledger:
    """Original and new receipts stay separate. Zero means no selection."""

    def __init__(self, old):
        self.old = old
        self.new = o.Observation(*(torch.zeros_like(v) for v in old))

    def resolve(self, stage, choice, ask=None):
        if (
            stage not in (0, 1)
            or choice.shape != self.old.a.shape
            or (choice.abs() > 1).any()
        ):
            raise ValueError("invalid stage or action")
        old_action, old_report = self.old[2 * stage : 2 * stage + 2]
        new_action, new_report = self.new[2 * stage : 2 * stage + 2]
        idx = (
            ((choice != 0) & (choice != old_action) & (choice != new_action))
            .nonzero()
            .flatten()
        )
        if ask is not None and len(idx):
            response = ask(stage, idx, choice[idx])
            if response.shape != idx.shape or not (response.abs() == 1).all():
                raise ValueError("missing paid observation")
            new_action[idx] = choice[idx]
            new_report[idx] = response
        return torch.where(
            choice == old_action,
            old_report,
            torch.where(choice == new_action, new_report, 0),
        )

    def bill(self):
        return [int(q.count_nonzero()) for q in (self.new.a, self.new.b)]


def edit(state, fit, prior, revised):
    """Change the write checkpoint in place logically, before its dependent suffix."""
    delta = o.write(fit, revised - prior)
    if state.residual is not None:
        return state._replace(residual=state.residual + delta)
    lo, mid, hi = state.caches
    return o.State((lo._replace(state=lo.state + delta), mid, hi), None)


def subset(state, mask):
    caches = tuple(o.g.cache.Cache(c.tail[mask], c.state[mask]) for c in state.caches)
    return o.State(caches, None if state.residual is None else state.residual[mask])


class Path(NamedTuple):
    proposed: torch.Tensor
    obs: o.Observation
    first: o.Record
    second: o.Record | None


def follow(stack, fit, start, ledger, policy, ask=None):
    if policy not in POLICIES or (
        policy != "fresh" and (ask is not None or any(ledger.bill()))
    ):
        raise ValueError("invalid feedback source")
    old = ledger.old
    first = o.tick(stack, fit, start, o.decision_token(len(old.a)), 0)
    proposed = o.b.classify(first.logit)
    a = old.a if policy == "replay" else proposed
    z = ledger.resolve(0, a, ask)
    # No feedback token or second state exists after deferral on the first test.
    active = z != 0
    if policy == "fresh" and not active.all():
        raise ValueError("unpaid first observation")
    b = torch.zeros_like(a)
    second = None
    if active.any():
        second = o.tick(
            stack, fit, subset(first.next, active), o.token(a[active], z[active]), 1
        )
        b[active] = o.b.classify(second.logit)
    y = ledger.resolve(1, b, ask)
    if policy == "fresh" and not (y != 0).all():
        raise ValueError("unpaid second observation")
    return Path(proposed, o.Observation(a, z, b, y), first, second)


def metrics(path, old, labels):
    a, z, b, y = path.obs
    answered = y != 0
    first = z != 0
    return {
        "proposed_change": int((path.proposed != old.a).sum()),
        "proposed_hits": int((path.proposed == labels.first).sum()),
        "first_change": int((first & (a != old.a)).sum()),
        "z_change": int((first & (z != old.z)).sum()),
        "second_change": int((first & (b != old.b)).sum()),
        "second_hits": int((b == labels.second).sum()),
        "defer_first": int((~first).sum()),
        "defer_second": int((first & ~answered).sum()),
        "answered": int(answered.sum()),
        "answer_change": int((answered & (y != old.y)).sum()),
        "answer_hits": int((y == labels.answer).sum()),
        "fixed": int(((y == labels.answer) & (old.y != labels.answer)).sum()),
        "lost": int((answered & (y != labels.answer) & (old.y == labels.answer)).sum()),
    }


def compare(left, right):
    mismatch = int((left.proposed != right.proposed).sum())
    mismatch += sum(
        int((x != y).sum()) for x, y in zip(left.obs, right.obs, strict=True)
    )
    records = [o.difference(left.first, right.first)]
    if left.second is not None and torch.equal(left.obs.z != 0, right.obs.z != 0):
        records.append(o.difference(left.second, right.second))
    return {
        "mismatch": mismatch,
        "maximum": max(e["maximum"] for d in records for e in d.values()),
    }


def shortcut(stack, fit, old, corrected):
    """At first decision restore only layer 0, keep stale upper caches."""
    right, stale = corrected.first.next, old.first.next
    mixed = o.State((right.caches[0], *stale.caches[1:]), right.residual)
    later = o.tick(stack, fit, mixed, o.token(old.obs.a, old.obs.z), 1)
    diffs = o.difference(later, corrected.second)
    return {
        "choice_change": int((o.b.classify(later.logit) != corrected.obs.b).sum()),
        "maximum": max(e["maximum"] for e in diffs.values()),
        "changed": {
            k: e["changed"]
            for k, e in diffs.items()
            if k.startswith(("matrix", "tail", "logit"))
        },
    }


def merge(rows, key=""):
    if isinstance(rows[0], dict):
        return {k: merge([r[k] for r in rows], k) for k in rows[0]}
    return max(rows) if key == "maximum" else sum(rows)


def track(stack, fit, test, seed, mode):
    clean = test.x
    bad = clean._replace(reports=clean.reports * torch.tensor([-1, 1]))
    prefix = o.setup(stack, bad)
    origin = o.begin(prefix, fit, bad.reports, mode)
    obs, records = o.policy(
        stack, fit, prefix, bad, test.device.first, test.device.second, mode
    )
    initial = Path(obs.a, obs, *records)
    # Sequential correction, withdrawal and reapplication at the write checkpoint.
    fixed = edit(origin, fit, bad.reports, clean.reports)
    undo = edit(fixed, fit, clean.reports, bad.reports)
    redo = edit(undo, fit, bad.reports, clean.reports)
    # Independent reconstruction from unchanged prefix tokens, no edited cache.
    cold = o.begin(o.setup(stack, clean), fit, clean.reports, mode)
    paths = {"original": initial}
    scores = {"original": metrics(initial, obs, test.labels)}
    checks = {}
    for policy in POLICIES:
        ledger = Ledger(obs)
        ask = fresh_oracle(test.device, seed) if policy == "fresh" else None
        corrected = follow(stack, fit, fixed, ledger, policy, ask)
        paid = ledger.bill()
        paths[policy] = corrected
        scores[policy] = metrics(corrected, obs, test.labels)
        scores[policy].update(extra_first=paid[0], extra_second=paid[1])
        checks[policy] = {
            "cold": compare(corrected, follow(stack, fit, cold, ledger, policy)),
            "withdraw": compare(initial, follow(stack, fit, undo, ledger, policy)),
            "reapply": compare(corrected, follow(stack, fit, redo, ledger, policy)),
        }
        if ledger.bill() != paid:
            raise AssertionError("new purchase during restoration")
    return paths, scores, checks


@torch.no_grad()
def evaluate(stack, fit, test, seed):
    paths, scores, checks = track(stack, fit, test, seed, "literal")
    direct, controls, other = track(stack, fit, test, seed, "direct")
    return {
        "events": len(test.x.prefix),
        "initial_tests": 2 * len(test.x.prefix),
        "literal": scores,
        "direct": controls,
        "restoration": {"literal": checks, "direct": other},
        "expansion": {k: compare(paths[k], direct[k]) for k in paths},
        "lower_only": shortcut(stack, fit, paths["original"], paths["replay"]),
    }


def run(plan, index):
    polarity = (1 if index < 2 else -1, 1 if index % 2 == 0 else -1)
    stack = o.t.make(plan["network"])
    train = draw(plan["train"], 512, 16, polarity, True)
    valid = draw(plan["selection"], 128, 20, polarity)
    feedback = train.device.first(train.logged)
    fit, decision = o.learn(
        stack, o.initialize(plan["parameters"]), train, valid, feedback, True
    )
    test = draw(plan["test"], 256, 24, polarity)
    result = evaluate(stack, fit, test, plan["fresh"])
    return {
        "seeds": plan,
        "polarity": polarity,
        "chosen": decision["chosen"],
        "hits": {k: v["answer_hits"] for k, v in result["literal"].items()},
    }, result


def summarize(rows):
    total = merge(rows)
    checks = [
        check
        for mode in total["restoration"].values()
        for policy in mode.values()
        for check in policy.values()
    ]
    total["restored"] = all(not d["mismatch"] and d["maximum"] <= TOL for d in checks)
    total["expanded_ok"] = total["literal"] == total["direct"] and all(
        not d["mismatch"] and d["maximum"] <= TOL for d in total["expansion"].values()
    )
    return total


if __name__ == "__main__":
    table = audit_seeds(MASTERS)
    o.t.setup()
    rows, results = zip(*(run(row, i) for i, row in enumerate(table)), strict=True)
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize(results),
                "tol": TOL,
                "accounting": "Two original tests per event per carrier. Alternatives start with only their own receipts. First and second changes separately charged in fresh. Reuse unchanged b because BZ and Y are fixed. No additional purchases for rollback or audits. Hits exclude deferrals.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
