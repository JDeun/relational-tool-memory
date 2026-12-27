"""REDFISH. Train a symmetry-projected layer-four intervention and try to break it."""

import json

import rtm_repair_memodaydory_dogfish as d
import torch

b, t = d.b, d.t
BASE = tuple(2208001 + 100 * j for j in range(8))
ALIGN = (d.C * d.A)[:, None] * d.X
INDEX = torch.where(d.C > 0, d.K, 5 - d.K).long()
POOLS = torch.nn.functional.one_hot(INDEX, 6).to(t.DT)


def audit(bases):
    rows = [
        dict(
            zip(
                ("net", "train", "choose", "test", "params"),
                range(s, s + 5),
                strict=True,
            )
        )
        for s in bases
    ]
    codes = [v for r in rows for v in r.values()]
    if len(codes) != len(set(codes)) or not all(2208001 <= v <= 2208999 for v in codes):
        raise ValueError("invalid seeds")
    return rows


def generate(seed, n, broken, test):
    rng = torch.Generator().manual_seed(seed)

    def roll(k, *dims):
        return torch.randint(k, (n, *dims), generator=rng)

    def sign(*dims):
        return 2 * roll(2, *dims) - 1

    def pay(y):
        choice = sign(*y.shape[1:])
        return choice, choice * y * torch.where(roll(8, *y.shape[1:]) == 0, -1, 1)

    c = sign()
    threshold = torch.where(c > 0, 15, 8) if broken else torch.where(c > 0, 13, 3)
    h = torch.where(roll(16) < threshold, 1, -1)
    left = sign(6)
    right = h[:, None] * left * torch.where(roll(16, 6) == 0, -1, 1)
    past = torch.stack((left[:, :5], right[:, :5]), -1).flatten(1)
    log = d.Ledger(*pay(torch.cat((past, left[:, 5:]), 1)), c, roll(4))
    y = d.X[log.word].long() * right[:, 5]
    if not test:
        act, reward = pay(y)
        y = act * reward
    return b.Trials(d.retrieve(log), y, h if test else None)


def project(v):
    avg = (POOLS.T @ (ALIGN * v).sum(1)) / 16
    return ALIGN * avg[INDEX, None]


def monotone(data):
    if data.world is not None:
        raise ValueError("unseen outcomes")
    options = []
    for k in range(7):
        candidate = ALIGN * torch.where(INDEX >= k, 1, -1)[:, None]
        correct = int((candidate.flatten()[data.row] == data.target).sum())
        options.append((correct, k, candidate))
    return max(options, key=lambda item: item[0])


def run(seeds, broken):
    stack = t.make(seeds["net"])
    train = generate(seeds["train"], 1024, broken, False)
    valid = generate(seeds["choose"], 512, broken, False)
    init = 0.05 * torch.randn(
        81, dtype=t.DT, generator=torch.Generator().manual_seed(seeds["params"])
    )
    freq, held = d.counts(train), d.counts(valid)
    scores, meta = {}, {}
    _, scores["threshold"], free = d.direct(train)
    _, cut, scores["pooled_cut"] = monotone(train)
    for name, site in (("raw", 4), ("output", "output"), ("chosen", 4)):

        def predict(theta, k=site, n=name):
            v = d.logits(stack, "paired", k, theta, None)
            return v if n == "raw" else project(v)

        theta, meta[name] = d.fit(init, freq, held, predict)
        scores[name] = predict(theta)
        if name == "raw":
            scores["post"] = project(scores["raw"])
        if name == "chosen":
            for method in ("direct", "erase"):
                scores[method] = project(
                    d.logits(stack, "paired", 4, theta, None, method)
                )
    diff = float((scores["chosen"] - scores["direct"]).abs().max())
    if not diff <= 1e-8:
        raise ArithmeticError("contraction")
    test = generate(seeds["test"], 1024, broken, True)
    row = {
        "seeds": seeds,
        "cut": cut,
        "free": free,
        "max_abs": diff,
        "fit": meta,
        "normal": int((test.world > 0).sum()),
        "trial": b.evaluate(test, scores),
    }
    return row


def combine(rows):
    result = b.combine(rows)
    result["note"] = (
        "Chosen is projected during training. Post averages the logits of raw after unprojected training. Positive world is called normal. Every symmetry class has 16 cells, requiring 16 logits per query without precomputation. Each query observes 11 receipts. All paired gaps and deletion ranges favor chosen."
    )
    return result


if __name__ == "__main__":
    rows = audit(BASE)
    t.setup()
    out = {
        name: combine([run(seeds, bool(j)) for seeds in rows[4 * j : 4 * j + 4]])
        for j, name in enumerate(("symmetric", "broken"))
    }
    print(json.dumps(out, sort_keys=True, allow_nan=False))
