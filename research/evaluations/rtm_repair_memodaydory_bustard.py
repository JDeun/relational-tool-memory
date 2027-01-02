"""BUSTARD: learn whether changing the diagnostic setting changes authority.

Independent toy Dory weights. Historical pairs identify the reliability
of a future probe, not its outcome. No test-time target, post-probe bit
or potential response is used in the choice or branch tables.
"""

import json
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

D = torch.float64
PRICE = 1 / 64
PROJECTIONS = ("internal", "zero", "raw", "hard", "removed", "opposite", "fold")
POLICIES = ("paired", "passive", "always", "assumeSame", "independent", "oracle")


class Visible(NamedTuple):
    vectors: torch.Tensor
    group: torch.Tensor
    passive: torch.Tensor


class Episode(NamedTuple):
    visible: Visible
    order: torch.Tensor
    authority: torch.Tensor
    probe: torch.Tensor


def draw(seed, axis, prob, n):
    g = torch.Generator().manual_seed(seed)
    group = torch.randperm(n, generator=g) % 4
    order = 2 * torch.randint(2, (n, 2), generator=g) - 1
    x = torch.randn((n, 2, 8), generator=g, dtype=D) + 1.25 * order[:, :, None] * axis
    r = torch.randint(2, (n,), generator=g)
    passive = r ^ (torch.randint(4, (n,), generator=g) == 0).long()
    s = r ^ (torch.rand(n, generator=g, dtype=D) >= prob[group]).long()
    return Episode(Visible(x, group, passive), order, r, s)


def labels(episodes):
    return episodes.order.gather(1, episodes.authority[:, None])[:, 0].double()


def direction(training):
    x = training.visible.vectors
    z = training.order
    return (x[z == 1].mean(0) - x[z == -1].mean(0)) / 2


def reliability(group, r, s, revise=False):
    correct = r == (s ^ (group == 0).long() if revise else s)
    total = torch.bincount(group, minlength=4)
    aligned = torch.bincount(group[correct], minlength=4)
    return (aligned.double() + 1) / (total + 2)


def mixture(pair, q):
    a, b = pair.unbind(1)
    return a + (b - a) * q


class Plan(NamedTuple):
    request: torch.Tensor
    q: torch.Tensor
    direct: torch.Tensor


def plan(v, axis, belief, mode="paired"):
    # P(R=1 | passive) under a symmetric 1/4-error passive sensor.
    prior = 0.25 + 0.5 * v.passive.double()
    reliability = belief[v.group]
    if mode == "assumeSame":
        reliability = torch.ones_like(prior)
    if mode == "independent":
        reliability = torch.full_like(prior, 0.5)
    # The two answers are conditional on possible S values, not on R.
    joint1 = prior * reliability
    joint0 = prior * (1 - reliability)
    mass1 = joint1 + (1 - prior) * (1 - reliability)
    q = torch.stack((prior, joint0 / (1 - mass1), joint1 / mass1), 1)
    order = (v.vectors @ axis).tanh()
    margins = mixture(order[:, :, None], q)
    before, if0, if1 = margins.abs().unbind(1)
    buy = ((1 - mass1) * if0 + mass1 * if1 - before) > 2 * PRICE + 1e-12
    if mode == "always":
        buy = torch.ones_like(buy)
    if mode == "passive":
        buy = torch.zeros_like(buy)
    return Plan(buy, q, margins)


def ridge(features, target):
    x = features.reshape(-1, features.size(-1))
    return torch.linalg.solve(
        x.T @ x + 0.1 * torch.eye(x.size(1), dtype=D), x.T @ target.flatten()
    )


def states(net, v, q):
    h = net.layer(v.vectors, 0)

    def blend(x, r):
        return mixture(x[:, :, None, :], r[:, :, None])

    def mlp(y):
        return net.layer(y.flatten(0, 1)[:, None], 1)[:, 0].reshape(y.shape)

    written = blend(h, q)
    return {
        "zero": written,
        "internal": mlp(written),
        "raw": mlp(blend(v.vectors, q)),
        "hard": mlp(blend(h, (q > 0.5).double())),
        "removed": mlp(blend(h, torch.full_like(q, 0.5))),
        "opposite": mlp(blend(h, 1 - q)),
    }


def choose(x, buy, s):
    index = buy.long() * (s + 1)
    return x[torch.arange(len(s)), index]


def train(net, history):
    v = history.visible
    axis = direction(history)
    belief = reliability(v.group, history.authority, history.probe)
    q = plan(v, axis, belief).q
    # Pair the passive state and the state for the historically sensed bit.
    asked = choose(q, torch.ones_like(history.probe), history.probe)
    hidden = states(net, v, torch.stack((q[:, 0], asked), 1))
    target = labels(history)[:, None].expand(-1, 2)
    head = {k: ridge(hidden[k], target) for k in ("internal", "zero", "raw", "hard")}
    return axis, head


def folded(net, y, head):
    path = "model.layers.1."
    mix = path + "mixer."
    x = net.norm(y) * net.w[path + "norm.weight"]
    feat = net.linear(mix + "up_proj", x).relu().square()
    weight = net.w[mix + "down_proj.weight"].T @ head
    bias = net.w.get(mix + "down_proj.bias")
    return y @ head + feat @ weight + (0 if bias is None else bias @ head)


class Prepared(NamedTuple):
    reliability: torch.Tensor
    request: torch.Tensor
    q: torch.Tensor
    written: torch.Tensor
    hidden: torch.Tensor
    direct: torch.Tensor
    scores: dict


def commit(net, visible, history, axis, head, revise=False):
    belief = reliability(
        history.visible.group, history.authority, history.probe, revise
    )
    policy = plan(visible, axis, belief)
    states_by_arm = states(net, visible, policy.q)
    scores = {k: h @ head.get(k, head["internal"]) for k, h in states_by_arm.items()}
    scores["fold"] = folded(net, states_by_arm["zero"], head["internal"])
    if not all(torch.isfinite(x).all() for x in scores.values()):
        raise ArithmeticError("nonfinite branch")
    return Prepared(
        belief,
        policy.request,
        policy.q,
        states_by_arm["zero"],
        states_by_arm["internal"],
        policy.direct,
        scores,
    )


def select(prep, signal):
    # The only signal-dependent operation. Skipped rows always use column zero.
    return {
        k: choose(scores, prep.request, signal) for k, scores in prep.scores.items()
    }


def identical(x, y):
    return (
        x.shape == y.shape
        and x.dtype == y.dtype
        and x.contiguous().numpy().tobytes() == y.contiguous().numpy().tobytes()
    )


def sequence(p):
    return (p.request, p.q, p.written, p.hidden, p.direct, *p.scores.values())


def equal(x, y):
    return identical(x.reliability, y.reliability) and all(
        identical(a, b) for a, b in zip(sequence(x), sequence(y), strict=True)
    )


def revision(before, new, undo, again, test):
    mask = test.visible.group == 0
    if not equal(before, undo) or not equal(new, again):
        raise ArithmeticError("rollback or reapplication")
    if not identical(before.reliability[1:], new.reliability[1:]) or any(
        not identical(a[~mask], b[~mask])
        for a, b in zip(sequence(before), sequence(new), strict=True)
    ):
        raise ArithmeticError("unrelated change")

    def changed(a, b):
        return (
            int((a != b).flatten(1).any(1).sum()) if a.ndim > 1 else int((a != b).sum())
        )

    def selected(prep, attr):
        return choose(getattr(prep, attr), prep.request, test.probe)

    x, y = (select(p, test.probe)["internal"] for p in (before, new))
    return {
        "affected": int(mask.sum()),
        "belief": int(before.reliability[0] != new.reliability[0]),
        "plannedRequest": changed(before.request, new.request),
        "allBranchWrite": changed(before.written, new.written),
        "selectedWrite": changed(selected(before, "written"), selected(new, "written")),
        "selectedHidden": changed(selected(before, "hidden"), selected(new, "hidden")),
        "selectedScores": changed(x, y),
        "selectedBits": changed(x > 0, y > 0),
        "directBits": changed(
            selected(before, "direct") > 0, selected(new, "direct") > 0
        ),
    }


def count(hits, buy, mask, reference):
    return {
        "n": int(mask.sum()),
        "hits": int((hits & mask).sum()),
        "calls": int((buy & mask).sum()),
        "utility64": int(((64 * hits.long() - buy.long()) * mask).sum()),
        "fix": int((reference & ~hits & mask).sum()),
        "loss": int((hits & ~reference & mask).sum()),
    }


def score(test, prob, plans, prep):
    truth = labels(test) > 0
    z = select(prep, test.probe)
    reference = (z["internal"] > 0) == truth
    values = {k: (v, prep.request) for k, v in z.items()}
    for k, p in plans.items():
        values[k] = (choose(p.direct, p.request, test.probe), p.request)
    if not identical(
        choose(prep.direct, prep.request, test.probe), values["paired"][0]
    ):
        raise ArithmeticError("conflicting plans")
    hidden = prob[test.visible.group]
    strong = (hidden - 0.5).abs() > 0.25
    same = hidden > 0.5
    masks = {
        "all": torch.ones_like(truth),
        "strong": strong,
        "weak": ~strong,
        "positive": same,
        "negative": ~same,
        "orderedSame": test.order[:, 0] == test.order[:, 1],
        "orderedDifferent": test.order[:, 0] != test.order[:, 1],
        "probeMatches": test.authority == test.probe,
        "probeOpposes": test.authority != test.probe,
        "checked": prep.request,
        "skipped": ~prep.request,
    }
    tables = {
        k: {
            m: count((v > 0) == truth, buy, mask, reference)
            for m, mask in masks.items()
        }
        for k, (v, buy) in values.items()
    }
    error = float((prep.scores["internal"] - prep.scores["fold"]).abs().max())
    if error > 1e-9:
        raise ArithmeticError("projection identity")
    return {
        "maxError": error,
        "disagreements": int(((z["internal"] > 0) != (z["fold"] > 0)).sum()),
        "arms": tables,
    }


@torch.inference_mode()
def trial(seed):
    cfg, weights, _ = fixture(seed, rows=1, length=2)
    net = Dory(cfg, weights, recurrent)
    rng = torch.Generator().manual_seed(seed + 100)
    axis = torch.randn(8, generator=rng, dtype=D)
    axis /= axis.norm()
    prob = torch.tensor([15, 1, 9, 7], dtype=D)[torch.randperm(4, generator=rng)] / 16
    history = draw(seed + 200, axis, prob, 512)
    u, head = train(net, history)
    test = draw(seed + 300, axis, prob, 1024)
    prep = [
        commit(net, test.visible, history, u, head, edit)
        for edit in (False, True, False, True)
    ]
    control = {
        k: plan(test.visible, u, prep[0].reliability, k)
        for k in POLICIES
        if k != "oracle"
    }
    control["oracle"] = plan(test.visible, 1.25 * axis, prob)
    return {
        "seed": seed,
        "trueAgreement": prob.tolist(),
        "estimate": prep[0].reliability.tolist(),
        "revision": revision(*prep, test),
        **score(test, prob, control, prep[0]),
    }


def summary(rows):
    names = rows[0]["arms"]
    combined = {}
    for name, masks in names.items():
        combined[name] = {}
        for mask, fields in masks.items():
            result = {k: sum(r["arms"][name][mask][k] for r in rows) for k in fields}
            if mask == "all":
                for key in ("hits", "utility64"):
                    diff = [
                        r["arms"]["internal"][mask][key] - r["arms"][name][mask][key]
                        for r in rows
                    ]
                    result[key + "MinLeave"] = sum(diff) - max(diff)
            combined[name][mask] = result
    rev = {k: sum(r["revision"][k] for r in rows) for k in rows[0]["revision"]}
    return {
        "arms": combined,
        "revision": rev,
        "restored": True,
        "unrelatedPreserved": True,
        "maxError": max(r["maxError"] for r in rows),
        "disagreements": sum(r["disagreements"] for r in rows),
        "fixReference": "fix is internal right and other wrong, loss is the opposite",
        "strictGate": all(
            combined["internal"]["all"]["hits"] > combined[k]["all"]["hits"]
            and combined[k]["all"]["hitsMinLeave"] > 0
            for k in (*PROJECTIONS, *POLICIES)
            if k not in ("internal", "oracle")
        ),
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [trial(seed) for seed in range(3201001, 3201009)]
    print(
        json.dumps(
            {"trials": rows, "summary": summary(rows)},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
