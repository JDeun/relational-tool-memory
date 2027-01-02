"""OYSTER. Estimate delayed reward interactions, then pay for an adaptive check.

Actions in the log are randomized. No latent label is used for model selection.
Bits 0..5 of each table address correspond to x,w,c,a,z,b. Fees are in 32nds.
An emitted first action is visible to all decoders and is charged once.
"""

import json
from itertools import combinations, product
from typing import NamedTuple

import rtm_repair_memodaydory_nautilus as n
import torch

DT = n.DT
S = (-1, 1)
COEFF = (18, 2, 8, 2)
FEES = (2, 10)
SIZES = (0, 1, 2, 4, 6, 8, 9, 12, 16, 24, 32, 63)
PAIRS = tuple(product((1, -1), repeat=2))
CODES = torch.arange(64)
VALUES = 2 * ((CODES[:, None] >> torch.arange(6)) & 1) - 1
BASIS = torch.where(VALUES[None, :, :] > 0, VALUES[:, None, :], 1).prod(-1)


def families():
    out = {"dev": [], "test": []}
    for h, s, t, d in product(S, S, S, (0, 1)):
        out["dev" if h * s * t == (-1) ** d else "test"].append((h, s, t, d))
    return out


def seeds(masters):
    plan = [
        {name: m + i for i, name in enumerate(("past", "inner", "trial"))}
        for m in masters
    ]
    vs = [v for row in plan for v in row.values()]
    if len(set(vs)) != len(vs) or not all(2101001 <= v < 2102000 for v in vs):
        raise ValueError("duplicate seed or out of range")
    return plan


def rate(r, a, z, b, wire, coeff):
    h, s, t, d = wire
    x, w, c = r.long().T
    u = h * c * a
    v = torch.where(z < 0, s * x, t * w)
    p, q, g, k = coeff
    return p + q * u + (g + k * u) * b * (a**d) * v


class Device(NamedTuple):
    r: torch.Tensor
    wire: tuple
    coeff: tuple
    signal: torch.Tensor
    uniform: torch.Tensor

    def check(self, a):
        if a.shape != self.signal.shape or not (a.abs() == 1).all():
            raise ValueError("one action per row required")

    def ask(self, a):
        self.check(a)
        return self.signal.clone()

    def finish(self, a, b):
        self.check(a)
        self.check(b)
        limit = rate(self.r, a, self.signal, b, self.wire, self.coeff)
        if not ((0 <= limit) & (limit <= 32)).all():
            raise ValueError("invalid probability")
        return torch.where(self.uniform < limit, 1, -1)


class Log(NamedTuple):
    r: torch.Tensor
    a: torch.Tensor
    z: torch.Tensor
    b: torch.Tensor
    reward: torch.Tensor


def simulate(g, size, wire, coeff):
    r = torch.stack([n.signs(size, g) for _ in range(3)], 1)
    return r, Device(
        r, wire, coeff, n.signs(size, g), torch.randint(32, (size,), generator=g)
    )


def draw(seed, n, wire, coeff=COEFF):
    return simulate(torch.Generator().manual_seed(seed), n, wire, coeff)


def history(seed, n, wire, coeff=COEFF):
    g = torch.Generator().manual_seed(seed)
    r, env = simulate(g, n, wire, coeff)
    a, b = (2 * torch.randint(2, (n,), generator=g) - 1 for _ in range(2))
    return Log(r, a, env.ask(a), b, env.finish(a, b))


def indices(log):
    return n.address(*log.r.T, log.a, log.z, log.b)


def fit(train, valid):
    i = indices(train)
    j = indices(valid)
    hits = torch.zeros(64, dtype=torch.long).scatter_add_(0, i, train.reward.long())
    coeff = BASIS.T @ hits
    masks = sorted(range(1, 64), key=lambda m: (-abs(int(coeff[m])), m))
    tables = {}
    losses = {}
    for size in SIZES:
        active = [0, *masks[:size]]
        pred = BASIS[:, active] @ coeff[active]
        losses[size] = int((pred[j] - valid.reward * len(i)).square().sum())
        tables[size] = pred.to(DT) / len(i)
    size = min(SIZES, key=lambda k: (losses[k], k))
    counts = torch.bincount(i, minlength=64)
    cells = hits.to(DT) / counts.clamp(min=1)
    return (
        tables[size],
        tables[2],
        cells,
        {
            "k": size,
            "masks": masks[:size],
            "mse": losses[size] / (len(j) * len(i) ** 2),
            "empty": int((counts == 0).sum()),
        },
    )


def positive(neg, pos, fee):
    return ((pos - neg) > fee / 16) | (((pos - neg) == fee / 16) & (pos > neg))


def first(q, r, fee):
    scores = q.reshape(2, 2, 2, 8).amax(0).mean(0)
    return torch.where(positive(scores[0], scores[1], fee), 1, -1)[n.address(*r.T)]


def second(q, r, a, z):
    i = n.address(*r.T, a, z)
    return torch.where(q[i + 32] >= q[i], 1, -1)


def true_score(wire, coeff=COEFF):
    a, z, b = VALUES[:, 3:].T
    return rate(VALUES[:, :3], a, z, b, wire, coeff).to(DT) / 16 - 1


class Policy(NamedTuple):
    a: torch.Tensor
    ids: torch.Tensor
    books: torch.Tensor
    counts: tuple
    bits: int


def compile_plan(a, pairs):
    # Minimal width for this deterministic mapping, conditional on action.
    ids = torch.zeros_like(a)
    decoder = torch.zeros(2, 4, 2, dtype=torch.long)
    counts = []
    for row, sign in enumerate(S):
        mask = a == sign
        used, code = torch.unique(pairs[mask], dim=0, sorted=True, return_inverse=True)
        counts.append(len(used))
        ids[mask] = code
        decoder[row, : len(used)] = used
    return Policy(a, ids, decoder, tuple(counts), (max(counts) - 1).bit_length())


def optimize(q, fee, bits):
    if bits not in (0, 1, 2):
        raise ValueError("unsupported size")
    # Supersets of available codewords never reduce utility.
    books = torch.tensor(list(combinations(range(4), 1 << bits)))
    pairs = torch.tensor(PAIRS)
    grid = q.reshape(2, 2, 2, 8)
    estimate = (
        grid[(pairs[:, 0] > 0).long(), 0] + grid[(pairs[:, 1] > 0).long(), 1]
    ) / 2
    vals, indices = estimate[books].max(1)
    chosen = (
        books[:, None, None, :]
        .expand(-1, 2, 8, -1)
        .gather(-1, indices[..., None])
        .squeeze(-1)
    )
    neg, pos = vals[:, 0, None, :], vals[None, :, 1, :]
    mask = positive(neg, pos, fee)
    utility = torch.where(mask, pos, neg).sum(-1)
    cost = mask.sum(-1)
    rank = (utility - cost * fee / 16).flatten().tolist()
    hit = utility.flatten().tolist()
    charged = cost.flatten().tolist()
    best = max(range(len(rank)), key=lambda j: (rank[j], hit[j], -charged[j]))
    i, j = divmod(best, len(books))
    take = mask[i, j]
    return compile_plan(
        torch.where(take, 1, -1), pairs[torch.where(take, chosen[j, 1], chosen[i, 0])]
    )


def start(policy, r):
    i = n.address(*r.T)
    return policy.a[i], policy.ids[i]


def reply(policy, a, ids, z):
    return policy.books[(a > 0).long(), ids, (z > 0).long()]


def act(policy, r, ask, finish):
    a, ids = start(policy, r)
    z = ask(a)
    b = reply(policy, a, ids, z)
    return Log(r, a, z, b, finish(a, b))


def grade(obs, ref, wire, fee):
    ok = obs.reward > 0
    prior = ref.reward > 0
    hits = int(ok.sum())
    plus = int((obs.a > 0).sum())
    expected = int(rate(obs.r, obs.a, obs.z, obs.b, wire, COEFF).sum())
    return {
        "hits": hits,
        "fee32": fee * plus,
        "net32": 32 * hits - fee * plus,
        "expected_hits32": expected,
        "expected_net32": expected - fee * plus,
        "first_changed": int((obs.a != ref.a).sum()),
        "second_changed": int((obs.b != ref.b).sum()),
        "fixed": int((prior & ~ok).sum()),
        "lost": int((~prior & ok).sum()),
    }


def run(plan, wire):
    q, top, cells, info = fit(
        history(plan["past"], 2048, wire), history(plan["inner"], 1024, wire)
    )
    truth = true_score(wire)
    r, env = draw(plan["trial"], 512, wire)
    output = {}
    for fee in FEES:
        policies = {f"bits{i}": optimize(q, fee, i) for i in range(3)}
        for tag, table in (("two_terms", top), ("cells", cells), ("ceiling", truth)):
            policies[tag] = optimize(table, fee, 2)
        actual = {k: act(p, r, env.ask, env.finish) for k, p in policies.items()}
        base = actual["bits2"]
        if not (
            torch.equal(base.a, first(q, r, fee))
            and torch.equal(base.b, second(q, r, base.a, base.z))
        ):
            raise ArithmeticError("uncompressed control mismatch")
        output[fee] = {
            k: {**grade(v, base, wire, fee), "width": policies[k].bits}
            for k, v in actual.items()
        }
    return {"wire": wire, "seeds": plan, "learned": info, "outcomes": output}


def summarize(rows):
    summary = {}
    for fee in FEES:
        sub = [r["outcomes"][fee] for r in rows]
        out = {}
        for tag in sub[0]:
            total = {
                key: sum(row[tag][key] for row in sub)
                for key in sub[0][tag]
                if key != "width"
            }
            total["widths"] = [
                sum(r[tag]["width"] == bits for r in sub) for bits in range(3)
            ]
            out[tag] = total
        summary[fee] = out
    return {
        "events_per_fee": len(rows) * 512,
        "sizes": {k: sum(r["learned"]["k"] == k for r in rows) for k in SIZES},
        "by_fee": summary,
        "beats_two": all(
            o["bits2"]["expected_net32"] > o["two_terms"]["expected_net32"]
            for o in summary.values()
        ),
    }


if __name__ == "__main__":
    plans = iter(seeds([2101001 + 10 * j for j in range(64)]))
    n.o.t.setup()
    data = {}
    for group, wires in families().items():
        rows = [run(next(plans), wire) for wire in wires for _ in range(4)]
        data[group] = {"summary": summarize(rows), "rows": rows}
    print(
        json.dumps(
            {
                "groups": data,
                "discount": "Extra fee, hit expectations and utility in 32nds. Expected hits condition on actual x,w,c,z, integrating final noise only.",
                "notes": "Fees paired. Different wiring groups have different calibration histories. Fixed and lost are relative to bits2. Ceiling knows the wiring.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
