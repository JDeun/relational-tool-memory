"""GROUPER. Transfer paired sensor evidence to two delayed continuous queries."""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_titanium as t
import torch

DT = t.DT
BASE = tuple(2302001 + 10 * j for j in range(16))
CUBE = torch.tensor(list(product((-1, 1), repeat=3)), dtype=DT)
ROLES = torch.cat(
    (torch.zeros(1, 4, dtype=DT), torch.eye(4, dtype=DT), -torch.eye(4, dtype=DT))
)
PRIOR = torch.tensor([0.2] + [0.1] * 8, dtype=DT)
SIZES = (8, 64)
ARMS = ("ignore", "common", "hard", "soft", "linear")


def audit(bases):
    blocks = [
        dict(zip(("wire", "past", "test"), range(b, b + 3), strict=True)) for b in bases
    ]
    seeds = [v for row in blocks for v in row.values()]
    if len(set(seeds)) != len(seeds) or not all(2302001 <= v < 2303000 for v in seeds):
        raise ValueError("bad seeds")
    return blocks


def wire(seed):
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 5, (2,), generator=rng)
    return torch.tensor([0, int(ids[0]), int(ids[1]) + 4])[
        torch.randperm(3, generator=rng)
    ]


class Ledger(NamedTuple):
    actions: torch.Tensor
    outcomes: torch.Tensor

    def observed(self):
        return (self.actions * self.outcomes).to(DT)

    def first(self, n):
        return Ledger(self.actions[:n], self.outcomes[:n])


def draw(seed, n, roles, past=False):
    rng = torch.Generator().manual_seed(seed)

    def roll(k, *dims):
        return torch.randint(k, (n, 3, *dims), generator=rng)

    def sign(*dims):
        return 2 * roll(2, *dims) - 1

    z = sign(4)
    use = roll(8) < 7
    b = torch.where(use & (roles != 0), (z * ROLES[roles].long()).sum(2), sign())
    truth = torch.cat((z, b[:, :, None]), 2)
    a = sign(5)
    good = torch.tensor([7, 7, 7, 7, 7 if past else 5])
    reward = truth * a * torch.where(roll(8, 5) < good, 1, -1)
    record = Ledger(a.to(torch.int8), reward.to(torch.int8))
    if past:
        return record
    questions = torch.randn((n, 2, 3), generator=rng, dtype=DT)
    return record, questions, b


def sufficient(log):
    z = log.observed()
    return (z[:, :, :4] * z[:, :, 4:]).sum(0), len(z)


def logits(stat):
    total, n = stat
    aligned = total @ ROLES.T
    active = ROLES.abs().sum(1)
    return (
        (n * active + aligned) * torch.log1p(torch.tensor(63 / 128, dtype=DT))
        + (n * active - aligned) * torch.log1p(torch.tensor(-63 / 128, dtype=DT))
    ) / 2


def posterior(stat):
    return torch.softmax(logits(stat) + PRIOR.log(), dim=1)


def coefficients(stat, mode):
    if mode == "ignore":
        return ROLES[0].expand(3, 4)
    if mode == "common":
        joint = torch.softmax(logits(stat).sum(0) + PRIOR.log(), 0)
        return (joint @ ROLES).expand(3, 4)
    p = posterior(stat)
    if mode == "hard":
        return ROLES[p.argmax(1)]
    if mode not in ("soft", "linear"):
        raise ValueError("unknown route")
    return p @ ROLES


def estimate(weights, record):
    z = record.observed()
    early = (weights * z[:, :, :4]).sum(2) * (21 / 32)
    evidence = z[:, :, 4] / 4
    return (early + evidence) / (1 + early * evidence)


def distribution(mu):
    return ((1 + mu[:, None] * CUBE[None]) / 2).prod(2)


def signed(v):
    return torch.where(v >= 0, 1, -1)


def answer(mu, x, linear=False):
    if x.shape != mu.shape or x.ndim != 2:
        raise ValueError("one live query")
    if linear:
        return signed((mu * x).sum(1))
    return signed((distribution(mu) * signed(x @ CUBE.T)).sum(1))


def predict(mu, questions, linear=False):
    return torch.stack([answer(mu, questions[:, i], linear) for i in range(2)], 1)


def grade(signs, truth, ref):
    hits = signs == truth
    baseline = ref == truth
    pair = hits.all(1)
    both = baseline.all(1)
    return {
        "first": int(hits[:, 0].sum()),
        "second": int(hits[:, 1].sum()),
        "pair": int(pair.sum()),
        "fixed": int((pair & ~both).sum()),
        "lost": int((~pair & both).sum()),
        "pair_changed": int((signs != ref).any(1).sum()),
    }


def summary(rows, focus="soft"):
    data = {}
    for arm in rows[0]:
        values = {key: sum(r[arm][key] for r in rows) for key in rows[0][arm]}
        cmp = [r[focus]["pair"] - r[arm]["pair"] for r in rows]
        data[arm] = {
            **values,
            "gap": sum(cmp),
            "loo_min": sum(cmp) - max(cmp),
            "loo_max": sum(cmp) - min(cmp),
            "wins": sum(v > 0 for v in cmp),
            "losses": sum(v < 0 for v in cmp),
        }
    return data


def run(seeds):
    h = wire(seeds["wire"])
    history = draw(seeds["past"], 64, h, True)
    params = {
        n: {m: coefficients(sufficient(history.first(n)), m) for m in ARMS}
        for n in SIZES
    }
    current, q, b = draw(seeds["test"], 512, h)
    data = {}
    for n in SIZES:
        out = {
            m: predict(estimate(w, current), q, m == "linear")
            for m, w in params[n].items()
        }
        truth = signed((b[:, None] * q).sum(2))
        best = posterior(sufficient(history.first(n))).argmax(1)
        scores = {m: grade(s, truth, out["ignore"]) for m, s in out.items()}
        data[n] = {
            "arms": scores,
            "roles": best.tolist(),
            "matched": int((best == h).sum()),
            "all": int(torch.equal(best, h)),
        }
    return {"seeds": seeds, "actual": h.tolist(), "data": data}


def combine(rows):
    total = {}
    for n in SIZES:
        parts = [r["data"][n] for r in rows]
        total[n] = {
            "matched": sum(m["matched"] for m in parts),
            "all": sum(m["all"] for m in parts),
            "arms": summary([m["arms"] for m in parts]),
        }
    return {
        "rows": rows,
        "total": total,
        "note": "Three independent conditional signs per event. Each record uses 15 randomized checks. A posterior is fit independently per channel. The comparison assumes no cross-channel role constraint. Fixed and lost count pairs relative to ignoring history. Gaps and deletion ranges favor soft over each row. Events repeat across history sizes.",
    }


if __name__ == "__main__":
    table = audit(BASE)
    t.setup()
    print(json.dumps(combine([run(s) for s in table]), sort_keys=True, allow_nan=False))
