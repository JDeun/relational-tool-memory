"""BLUEGILL. Does a native transient write discover the sign of a paired relation?"""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_titanium as t
import torch
from torch.nn import functional as F

BASE = tuple(2205001 + 100 * j for j in range(8))
STEPS = (32, 64, 96)
LEVELS = tuple(product(range(8), (-1, 1)))
M, A = torch.tensor(LEVELS, dtype=t.DT).T
M = (2 * M - 7) / 7
X = torch.tensor([-1, -1, 1, 1], dtype=t.DT)
CROSS = (M * A)[:, None] * X
DESIGN = torch.stack((M, A, torch.ones_like(M)), 1)


def audit(bases):
    rows = [
        dict(
            zip(
                ("net", "train", "choose", "test", "params"),
                range(b, b + 5),
                strict=True,
            )
        )
        for b in bases
    ]
    codes = [s for row in rows for s in row.values()]
    if len(codes) != len(set(codes)) or not all(2205001 <= s <= 2205999 for s in codes):
        raise ValueError("invalid seed")
    return rows


class Trials(NamedTuple):
    row: torch.Tensor
    target: torch.Tensor
    world: torch.Tensor | None


def episodes(seed, n, testing):
    rng = torch.Generator().manual_seed(seed)

    def rand(k, *dims):
        return torch.randint(k, (n, *dims), generator=rng)

    def sign(*dims):
        return 2 * rand(2, *dims) - 1

    def paid(y):
        choice = sign(*y.shape[1:])
        outcome = choice * y * torch.where(rand(8, *y.shape[1:]) == 0, -1, 1)
        return choice * outcome

    world = sign()
    left = sign(8)
    right = world[:, None] * left * torch.where(rand(16, 8) < 13, 1, -1)
    a = paid(left)
    k = (a[:, :7] * paid(right[:, :7]) > 0).sum(1)
    word = rand(4)
    row = (2 * k + (a[:, 7] > 0).long()) * 4 + word
    truth = X[word].long() * right[:, 7]
    return Trials(row, truth if testing else paid(truth), world if testing else None)


def counts(data):
    if data.world is not None:
        raise ValueError("evaluation cannot calibrate")
    return torch.bincount(
        2 * data.row + (data.target > 0).long(), minlength=128
    ).reshape(16, 4, 2)


def loss(logits, freq):
    terms = F.softplus(torch.stack((logits, -logits), -1))
    return (terms * freq).sum() / freq.sum()


def decision(logits):
    return torch.where(logits >= 0, 1, -1)


def features():
    m, a, x = torch.broadcast_tensors(M[:, None], A[:, None], X)
    return torch.stack((m, a, x, torch.ones_like(x)), -1)


def readout(stack, site, theta, clean, mode="write"):
    if site == "output":
        h = torch.tanh(features() @ theta[:64].reshape(4, 16))
        return h @ theta[64:80] + theta[80]
    if site == "off":
        h = clean
    else:
        design = DESIGN
        if mode == "invert":
            design = design.clone()
            design[:, 0] *= -1
        delta = (design @ theta[:72].reshape(3, 24)).reshape(-1, 4, 3, 2)
        if mode == "erase":
            delta = torch.zeros_like(delta)
        h = t.read(stack, delta, site, direct=mode == "direct")
    return h @ theta[-9:-1] + theta[-1]


def fit(init, train, valid, predict, steps=STEPS):
    freq, held = counts(train), counts(valid)
    theta = init.clone().requires_grad_()
    optim = torch.optim.Adam((theta,), lr=0.035)
    best = -1
    for i in range(1, max(steps) + 1):
        optim.zero_grad(set_to_none=True)
        loss(predict(theta), freq).backward()
        optim.step()
        if i in steps:
            with torch.no_grad():
                signs = decision(predict(theta))
                hits = int(torch.where(signs > 0, held[:, :, 1], held[:, :, 0]).sum())
                if hits > best:
                    params = theta.detach().clone()
                    best, chosen = hits, i
    return params, {"score": best, "step": chosen, "trainable": len(init)}


def evaluate(trials, logits):
    correct = {
        k: decision(v).flatten()[trials.row] == trials.target for k, v in logits.items()
    }
    native = correct["chosen"]
    return {
        k: {
            "hits": int(c.sum()),
            "normal": int((c & (trials.world == 1)).sum()),
            "swap": int((c & (trials.world == -1)).sum()),
            "fixed": int((native & ~c).sum()),
            "lost": int((~native & c).sum()),
        }
        for k, c in correct.items()
    }


def run(seeds):
    stack = t.make(seeds["net"])
    train = episodes(seeds["train"], 4096, False)
    valid = episodes(seeds["choose"], 1024, False)
    init = 0.05 * torch.randn(
        81, dtype=t.DT, generator=torch.Generator().manual_seed(seeds["params"])
    )
    clean = t.baseline(stack).unsqueeze(0).expand(16, -1, -1).detach()
    records, params, logits = {}, {}, {}
    for site in (*t.SITES, "off", "output"):

        def predict(theta, s=site):
            return readout(stack, s, theta, clean)

        params[site], records[str(site)] = fit(
            init[-9:] if site == "off" else init, train, valid, predict
        )
        logits[str(site)] = predict(params[site])
    chosen = max(t.SITES, key=lambda i: records[str(i)]["score"])
    logits["chosen"] = logits[str(chosen)]
    for mode in ("erase", "invert", "direct"):
        logits[mode] = readout(stack, chosen, params[chosen], clean, mode)
    c = decision((train.target * CROSS.flatten()[train.row]).sum())
    logits["cross"] = CROSS * c
    diff = float((logits["chosen"] - logits["direct"]).abs().max())
    if not diff <= 1e-8:
        raise ArithmeticError("contraction")
    held = episodes(seeds["test"], 1024, True)
    return {
        "seeds": seeds,
        "site": chosen,
        "fit": records,
        "cross_sign": int(c),
        "max_abs": diff,
        "normal": int((held.world > 0).sum()),
        "trial": evaluate(held, logits),
    }


def combine(rows):
    result = {}
    for name in rows[0]["trial"]:
        d = {k: sum(r["trial"][name][k] for r in rows) for k in rows[0]["trial"][name]}
        gap = [r["trial"]["chosen"]["hits"] - r["trial"][name]["hits"] for r in rows]
        result[name] = {
            **d,
            "delta": sum(gap),
            "loo_min": sum(gap) - max(gap),
            "loo_max": sum(gap) - min(gap),
        }
    return {
        "rows": rows,
        "total": result,
        "normal": sum(r["normal"] for r in rows),
        "note": "Hits are for each named route. Fixed, lost and gaps favor the validation-selected site relative to it. Each decision uses 14 old and one new observation. The direct contraction and each opposite control use that site's parameters. The crossed sign uses the randomized training log. Independent one-question forks do not test ongoing dialogue.",
    }


if __name__ == "__main__":
    table = audit(BASE)
    t.setup()
    print(json.dumps(combine([run(s) for s in table]), sort_keys=True, allow_nan=False))
