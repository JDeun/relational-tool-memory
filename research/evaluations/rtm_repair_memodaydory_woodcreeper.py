"""WOODCREEPER: selective checks of an unreliable actuator before the first MLP."""

import json
from itertools import product
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_flyrobin import g, s, t, w

SEEDS = range(7101001, 7101009)
LAWS = tuple(product((1, -1), repeat=3))
LABELS = tuple("".join("+" if i > 0 else "-" for i in law) for law in LAWS)
PRIOR = torch.tensor([3 ** law.count(1) for law in LAWS], dtype=g.D) / 64
K = torch.tensor([k for _, _, k in LAWS], dtype=g.D)
# Zero denotes no query, columns 1 and 2 denote the two possible readings.
LIKE = torch.stack((torch.ones_like(K), (4 - 3 * K) / 8, (4 + 3 * K) / 8), 1)
PRICE = 1 / 32
VARIANTS = ("write", "removed", "reverse", "output", "prem")
CONTROLS = (
    "never",
    "always",
    "identify",
    "trust",
    "direct",
    "same",
    "removed",
    "reverse",
    "output",
    "prem",
    "expanded",
)


class Receipt:
    def __init__(self, values):
        self._values = values

    def __call__(self, buy):
        assert buy.dtype == torch.bool and buy.shape == self._values.shape
        reply = torch.zeros_like(self._values)
        reply[buy] = self._values[buy]
        assert torch.equal(reply > 0, buy)
        return reply


class Episode(NamedTuple):
    data: w.a.Inputs
    ask: Receipt
    ordinary: torch.Tensor
    requested: torch.Tensor


def episode(seed, index, axes, frame, table, training, n):
    c, e, k = LAWS[index]
    base = seed + 1100000 + index * 40000 + (20000 if training else 0)
    assignment = axes if c * e > 0 else axes.flip(0)
    plain, _, _ = t.world(base, 48, assignment)
    act = s.forced(axes, e * k, base + 2000, 16)
    # Each record contributes a log likelihood. K affects requests only.
    left, right = s.evidence(plain, act, frame, table)
    ordinary = left.repeat_interleave(2, 1)
    requested = right[:, [int(e * k < 0) for _, e, k in LAWS]]
    data, _, truth = t.world(base + 4000, n, assignment, paired=not training)
    if c < 0:
        truth = truth._replace(y=truth.y ^ truth.conflict, source=-truth.source)
    rng = torch.Generator().manual_seed(base + 6000)
    ok = torch.randint(8, (n,), generator=rng) > 0
    receipt = 1 + (ok == (k > 0)).long()
    if not training:
        receipt = receipt.repeat_interleave(2)
    return Episode(data, Receipt(receipt), ordinary, requested), truth


class Plan(NamedTuple):
    mass: torch.Tensor
    vote: torch.Tensor
    gain: torch.Tensor
    identify: torch.Tensor


class Reading(NamedTuple):
    score: torch.Tensor
    source: torch.Tensor
    means: torch.Tensor


def adapt(ep, prior=PRIOR):
    return s.posterior(torch.cat((ep.ordinary, ep.requested)), prior)


def decision(data, frame, table, belief):
    # Distinct model axis and source axis. No access to a probe's actual reading.
    like, z = w.evidence(data, frame)
    mean = table[1][w.a.cell(data.history), 0, 0]
    base = torch.stack((1 - mean, 1 + mean), 1) / 2
    weights = []
    signals = []
    for j, (c, e, _) in enumerate(LAWS):
        p = (base if c > 0 else base.flip(1)) * belief[j]
        weights.append(p * (like if e > 0 else like.flip(1)))
        signals.append((z if e > 0 else z.flip(2)).diagonal(dim1=1, dim2=2))
    bylaw = torch.stack(weights, 1)
    total = bylaw.sum((1, 2))
    bylaw = bylaw / total[:, None, None]
    weighted = bylaw * torch.stack(signals, 1)
    mass = torch.einsum("njs,jr->nrs", bylaw, LIKE)
    vote = torch.einsum("njs,jr->nrs", weighted, LIKE)
    laws = torch.einsum("nj,jr->nrj", bylaw.sum(2), LIKE).reshape(-1, 3, 4, 2).sum(3)
    signed = vote.sum(2)
    gain = (signed[:, 1:].abs().sum(1) - signed[:, 0].abs()) / 2
    best = laws.amax(2)
    id_gain = best[:, 1:].sum(1) - best[:, 0]
    assert (gain >= -g.TOL).all() and (id_gain >= -g.TOL).all()
    return Plan(mass, vote, gain, id_gain)


def read(plan, reply):
    rows = torch.arange(len(reply))
    m = plan.mass[rows, reply]
    v = plan.vote[rows, reply]
    norm = m.sum(1)
    return Reading(v.sum(1) / norm, (m[:, 1] - m[:, 0]) / norm, v / m)


def check(plan, frame, table, data, belief):
    # Update over K first, marginalize it, then enumerate O under each (C,E).
    err = 0.0
    for i in range(3):
        prior = (belief * LIKE[:, i]).reshape(4, 2).sum(1)
        if prior.sum() == 0:
            continue
        m, v = s.possibilities(frame, table, data, prior / prior.sum())
        branch = torch.full((len(data.x),), i)
        ref = w.read(m, v, branch * 0, branch * 0)
        reading = read(plan, branch)
        err = max(
            err,
            (ref.score - reading.score).abs().max().item(),
            (ref.source - reading.source).abs().max().item(),
        )
    assert err < g.TOL
    return err


class Prefix(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor
    gate: torch.Tensor


def prefix(net, frame, data, plan, backend=g.mat_step):
    preliminary = read(plan, torch.zeros(len(data.x), dtype=torch.long))
    coords = torch.atanh(preliminary.means) / 1.25
    assert coords.isfinite().all()
    d = frame.shared
    x = data.x + (coords - g.dot(data.x, d))[:, :, None] * d
    first, past = g.step(net, x[:, 0], backend, 4)
    second, _ = g.step(net, x[:, 1], backend, 4, past)
    pair = torch.stack((preliminary.score, preliminary.source), 1)
    features = torch.cat((first, second, first * second, pair, pair.abs()), 1)
    return Prefix(first, second, features)


def update(net, frame, state, reading, buy, variant):
    # Only the queried subset gets another write and a post-write read.
    h = state.second[buy]
    d = frame.shared
    score = reading.score[buy]
    src = reading.source[buy]
    if variant in ("write", "prem", "reverse"):
        coord = (2 * score + src) * (-1 if variant == "reverse" else 1)
        h = h + (coord - g.dot(h, d))[:, None] * d
    assert variant in VARIANTS
    if variant == "prem" or not len(h):
        return h, h if variant != "output" else torch.cat(
            (h, score[:, None], src[:, None]), 1
        )
    last = net.layer(h[:, None], 1)[:, 0]
    if variant == "output":
        last = torch.cat((last, score[:, None], src[:, None]), 1)
    return h, last


def ridge(features, target):
    h = w.b.design(features)
    return torch.linalg.solve(h.T @ h + torch.eye(h.size(1), dtype=g.D), h.T @ target)


def train(seed, axes, frame, table):
    net = g.Dory(*g.fixture(seed, rows=1, length=2)[:2], g.recurrent)
    targets = []
    gains = []
    hidden = []
    features = {key: [] for key in VARIANTS}
    for j in range(8):
        ep, truth = episode(seed, j, axes, frame, table, True, 512)
        plan = decision(ep.data, frame, table, adapt(ep))
        state = prefix(net, frame, ep.data, plan)
        rng = torch.Generator().manual_seed(seed + 1500000 + j * 250)
        buy = torch.randint(2, (len(ep.data.x),), generator=rng).bool()
        reading = read(plan, ep.ask(buy))
        targets.append(2 * truth.y[buy].double() - 1 - reading.score[buy])
        gains.append(plan.gain)
        hidden.append(state.gate)
        for key, blocks in features.items():
            blocks.append(update(net, frame, state, reading, buy, key)[1])
    weights = {
        key: ridge(torch.cat(h), torch.cat(targets)) for key, h in features.items()
    }
    weights["gate"] = ridge(torch.cat(hidden), torch.cat(gains))
    return net, weights


class Trace(NamedTuple):
    selected: torch.Tensor
    receipt: torch.Tensor
    write: torch.Tensor
    last: torch.Tensor
    score: torch.Tensor


def apply(net, frame, state, plan, weights, reply, key="write"):
    mask = reply != 0
    reading = read(plan, reply)
    before, after = update(net, frame, state, reading, mask, key)
    score = reading.score.clone()
    score[mask] += w.b.design(after) @ weights[key]
    return Trace(mask, reply, before, after, score)


def replay(net, frame, ep, table, weights, original, trace, selector):
    # Check withdrawal against a clean prefix, and reapply the same receipts.
    plan = decision(ep.data, frame, table, adapt(ep))
    state = prefix(net, frame, ep.data, plan)
    assert w.b.restored(state, original)
    buy = selector(plan, state)
    assert torch.equal(buy, trace.selected)
    empty = apply(net, frame, state, plan, weights, torch.zeros_like(trace.receipt))
    assert not empty.selected.any() and not len(empty.last)
    assert torch.equal(empty.score, read(plan, empty.receipt).score)
    again = apply(net, frame, state, plan, weights, trace.receipt)
    assert w.b.restored(again, trace)
    return int(((empty.score > 0) != (again.score > 0)).sum())


def evaluate(ep, frame, table, net, weights):
    belief = adapt(ep)
    plan = decision(ep.data, frame, table, belief)
    err = check(plan, frame, table, ep.data, belief)
    state = prefix(net, frame, ep.data, plan)
    independent = prefix(net, frame, ep.data, plan, g.expansion)

    def exact(p, h):
        return p.gain > PRICE

    def fit(p, h):
        return w.b.design(h.gate) @ weights["gate"] > PRICE

    def direct(pl, buy):
        return read(pl, ep.ask(buy)).score, buy

    stop = torch.zeros_like(plan.gain, dtype=torch.bool)
    pick = exact(plan, state)
    learned = fit(plan, state)
    arms = {
        "never": direct(plan, stop),
        "always": direct(plan, ~stop),
        "identify": direct(plan, plan.identify > PRICE),
        "direct": direct(plan, pick),
        "same": direct(plan, learned),
    }
    trusted = decision(ep.data, frame, table, adapt(ep, PRIOR * (K > 0)))
    arms["trust"] = direct(trusted, stop)
    changes = {}
    trials = {}
    for key in (*VARIANTS, "learned", "expanded", "expand_learned"):
        variant = key if key in VARIANTS else "write"
        branch = independent if key.startswith("expand") else state
        choose = fit if key.endswith("learned") else exact
        trace = apply(
            net, frame, branch, plan, weights, ep.ask(choose(plan, branch)), variant
        )
        arms[key] = trace.score, trace.selected
        trials[key] = trace
        if key in ("write", "learned"):
            changes[key] = replay(net, frame, ep, table, weights, state, trace, choose)
    for key, ref in [("write", "expanded"), ("learned", "expand_learned")]:
        m, n = trials[key], trials[ref]
        assert torch.equal(m.selected, n.selected) and torch.equal(m.receipt, n.receipt)
        assert torch.equal(m.score > 0, n.score > 0)
        for l, r in zip((*state, *m[2:]), (*independent, *n[2:]), strict=True):
            if l.numel():
                err = max(err, (l - r).abs().max().item())
    assert err < g.TOL
    return arms, changes, err


def metrics(item, base, truth):
    score, buy = item
    guess = score > 0
    reference = base > 0
    ok = guess == truth.y
    diff = (ok.long() - (reference == truth.y).long()).reshape(-1, 2).sum(1)
    masks = {
        "all": torch.ones_like(ok),
        "agree": ~truth.conflict,
        "conflict": truth.conflict,
        "true": truth.correction,
        "false": ~truth.correction,
        "switch": truth.switch,
        "stable": ~truth.switch,
    }
    return {
        "correct": int(ok.sum()),
        "pairs": int(ok.reshape(-1, 2).all(1).sum()),
        "queries": int(buy.sum()),
        "net": float(ok.sum() - PRICE * buy.double().sum()),
        "brier": float((((score.clamp(-1, 1) + 1) / 2 - truth.y.double()) ** 2).sum()),
        "best_delta": int(diff.max()),
        "groups": {
            k: w.b.contrast(reference, guess, truth.y, v) for k, v in masks.items()
        },
    }


def aggregate(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if isinstance(values[0], dict):
            result[key] = aggregate(values)
        elif key in ("max_error", "best_delta"):
            result[key] = max(values)
        else:
            result[key] = sum(values)
    return result


def summarize(worlds):
    out = aggregate(worlds)
    for arm in (*out["arms"].values(), out["matched"]):
        all_row = arm["groups"]["all"]
        arm["min_leave_one_out"] = (
            all_row["fixed"] - all_row["lost"] - arm["best_delta"]
        )
        assert all_row["after"] == arm["correct"]
    return out


def combine(summary, weights):
    results = {}
    for arm in summary["+++"]["arms"]:
        results[arm] = {
            k: sum(
                float(p) * summary[name]["arms"][arm][k]
                for p, name in zip(weights, LABELS, strict=True)
            )
            for k in ("correct", "queries", "net", "pairs", "brier")
        }
    return results


def study(seeds=SEEDS):
    raw = {name: [] for name in LABELS}
    for seed in seeds:
        axes, frame, table, _ = w.train(seed, 35)
        net, weights = train(seed, axes, frame, table)
        for j, label in enumerate(LABELS):
            ep, truth = episode(seed, j, axes, frame, table, False, 256)
            arms, changes, err = evaluate(ep, frame, table, net, weights)
            informed = decision(ep.data, frame, table, torch.eye(8, dtype=g.D)[j])
            null = torch.zeros_like(truth.y, dtype=torch.long)
            arms["informed"] = read(informed, null).score, null.bool()
            graded = {
                key: metrics(item, arms["direct"][0], truth)
                for key, item in arms.items()
            }
            same = metrics(arms["learned"], arms["same"][0], truth)
            raw[label].append(
                {"max_error": err, "changed": changes, "arms": graded, "matched": same}
            )
    summary = {k: summarize(v) for k, v in raw.items()}
    weighted = combine(summary, PRIOR)
    failure = combine(summary, PRIOR * (K < 0) * 4)
    gate = {
        a: all(
            weighted[a]["correct"] > weighted[k]["correct"]
            for k in (*CONTROLS, "expand_learned")
        )
        and all(row["arms"][a]["min_leave_one_out"] > 0 for row in summary.values())
        for a in ("write", "learned")
    }
    return {
        "seeds": list(seeds),
        "n": len(seeds) * 512,
        "by_law": summary,
        "weighted": weighted,
        "failure": failure,
        "restored": True,
        "gate": gate,
        "per_wiring": {
            k: [
                {arm: [a["correct"], a["queries"]] for arm, a in r["arms"].items()}
                for r in v
            ]
            for k, v in raw.items()
        },
        "utility_pass": all(
            weighted["direct"]["net"] > weighted[k]["net"]
            for k in ("never", "always", "identify")
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
