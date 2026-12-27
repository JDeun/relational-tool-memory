"""DOGFISH. Compare learning an interaction inside and before a native update."""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_bluegill as b
import torch

t = b.t
BASE = tuple(2207001 + 100 * j for j in range(6))
K, C, A = torch.tensor(tuple(product(range(6), (-1, 1), (-1, 1))), dtype=t.DT).T
M = (2 * K - 5) / 5
BASIS = {
    "plain": torch.stack((M, C, A), 1),
    "paired": torch.stack((M * A, C * A, A), 1),
}
X = b.X
MODES = tuple(BASIS)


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
    if len(codes) != len(set(codes)) or not all(2207001 <= v <= 2207999 for v in codes):
        raise ValueError("invalid seeds")
    return rows


class Ledger(NamedTuple):
    actions: torch.Tensor
    rewards: torch.Tensor
    context: torch.Tensor
    word: torch.Tensor


def address(k, c, a, word):
    return ((k * 2 + (c > 0).long()) * 2 + (a > 0).long()) * 4 + word


def retrieve(log):
    z = log.actions * log.rewards
    pairs = z[:, :10].reshape(-1, 5, 2).prod(2)
    return address((pairs > 0).sum(1), log.context, z[:, 10], log.word)


def generate(seed, n, test):
    rng = torch.Generator().manual_seed(seed)

    def roll(k, *dims):
        return torch.randint(k, (n, *dims), generator=rng)

    def sign(*dims):
        return 2 * roll(2, *dims) - 1

    def pay(y):
        choice = sign(*y.shape[1:])
        return choice, choice * y * torch.where(roll(8, *y.shape[1:]) == 0, -1, 1)

    c = sign()
    h = c * torch.where(roll(8) == 0, -1, 1)
    left = sign(6)
    right = h[:, None] * left * torch.where(roll(8, 6) == 0, -1, 1)
    past = torch.stack((left[:, :5], right[:, :5]), -1).flatten(1)
    log = Ledger(*pay(torch.cat((past, left[:, 5:]), 1)), c, roll(4))
    y = X[log.word].long() * right[:, 5]
    if not test:
        act, reward = pay(y)
        y = act * reward
    return b.Trials(retrieve(log), y, h if test else None), log


def counts(data):
    if data.world is not None:
        raise ValueError("test unavailable")
    return torch.bincount(
        2 * data.row + (data.target > 0).long(), minlength=192
    ).reshape(24, 4, 2)


def matrix(theta, mode):
    return (BASIS[mode] @ theta[:72].reshape(3, 24)).reshape(-1, 4, 3, 2)


def logits(stack, mode, site, theta, clean, method="native"):
    if site == "output":
        signals = BASIS[mode][:, None].expand(-1, 4, -1)
        x = X.expand(24, 4)
        v = torch.cat((signals, x[..., None], torch.ones_like(x[..., None])), -1)
        return (
            torch.tanh(v @ theta[:65].reshape(5, 13)) @ theta[65:78]
            + theta[78]
            + theta[79] * A[:, None]
            + theta[80] * x
        )
    if site == "off":
        h = clean
    else:
        delta = matrix(theta, mode)
        if method == "invert":
            delta = delta.reshape(6, 4, 4, 3, 2).flip(0).reshape_as(delta)
        elif method == "erase":
            delta = torch.zeros_like(delta)
        h = t.read(stack, delta, site, direct=method == "direct")
    return h @ theta[-9:-1] + theta[-1]


def fit(init, freq, held, predict, steps=b.STEPS):
    theta = init.clone().requires_grad_()
    optim = torch.optim.Adam((theta,), lr=0.035)
    best = -1
    for i in range(1, max(steps) + 1):
        optim.zero_grad(set_to_none=True)
        b.loss(predict(theta), freq).backward()
        optim.step()
        if i in steps:
            with torch.no_grad():
                hits = int(
                    torch.where(predict(theta) >= 0, held[:, :, 1], held[:, :, 0]).sum()
                )
                if hits > best:
                    params = theta.detach().clone()
                    best, chosen = hits, i
    return params, {"score": best, "step": chosen, "trainable": len(init)}


def direct(train):
    if train.world is not None:
        raise ValueError("unseen answers")
    design = (BASIS["paired"][:, None, :] * X[None, :, None]).reshape(96, -1)
    u = design[train.row]
    beta = torch.linalg.solve(
        u.T @ u + torch.eye(3, dtype=t.DT), u.T @ train.target.to(t.DT)
    )
    alt = torch.zeros(24, dtype=t.DT)
    cuts = []
    for context in (-1, 1):
        mask = C == context
        scores = []
        for cutoff in range(7):
            guess = torch.where(K >= cutoff, A, -A)[:, None] * X
            correct = (guess.flatten()[train.row] == train.target) & mask[
                train.row // 4
            ]
            scores.append(int(correct.sum()))
        cut = scores.index(max(scores))
        cuts.append(cut)
        alt[mask] = torch.where(K >= cut, A, -A)[mask]
    return (design @ beta).reshape(24, 4), alt[:, None] * X, cuts


def revisions(ledger, stack, theta, mode, site, answers):
    # Same action, one reward corrected. Retain a separate ledger for replay.
    state = retrieve(ledger)
    origin = state.clone()
    regs = ledger._replace(rewards=ledger.rewards.clone())
    base = stack.prev[t.SITES.index(site)].state
    writes = base + matrix(theta, mode)
    counts = {}
    for phase in ("correct", "undo", "redo"):
        old = regs.actions[:, :2] * regs.rewards[:, :2]
        delta = -old.prod(1)
        state = state + 16 * delta
        regs.rewards[:, 0] *= -1
        rebuilt = retrieve(regs)

        def same(u, v):
            return (
                u.contiguous().view(torch.uint8).reshape(len(u), -1)
                == v.contiguous().view(torch.uint8).reshape(len(u), -1)
            ).all(1)

        reference = base + matrix(theta, mode)
        full = logits(stack, mode, site, theta, None).flatten()
        exact = same(writes[state // 4], reference[rebuilt // 4])
        exact &= same(answers[state], full[rebuilt])
        if not torch.equal(state, rebuilt) or not exact.all():
            raise ArithmeticError("revision")
        if phase == "undo" and not torch.equal(state, origin):
            raise ArithmeticError("undo")
        if phase == "correct":
            first = state.clone()
        if phase == "redo" and not torch.equal(state, first):
            raise ArithmeticError("reapply")
        counts[phase] = {
            "exact": int(exact.sum()),
            "changed_from_start": int(
                (b.decision(answers[state]) != b.decision(answers[origin])).sum()
            ),
        }
    return counts


def run(seeds):
    stack = t.make(seeds["net"])
    train, _ = generate(seeds["train"], 4096, False)
    valid, _ = generate(seeds["choose"], 1024, False)
    init = 0.05 * torch.randn(
        81, dtype=t.DT, generator=torch.Generator().manual_seed(seeds["params"])
    )
    clean = t.baseline(stack).unsqueeze(0).expand(24, -1, -1).detach()
    freq, held = counts(train), counts(valid)
    score, params, fitlog = {}, {}, {}
    score["ridge"], score["threshold"], cuts = direct(train)
    choices = {}
    for mode in MODES:
        for site in (*t.SITES, "output", "off"):
            if site == "off" and mode != "plain":
                continue
            key = "off" if site == "off" else f"{mode}_{site}"

            def predict(theta, m=mode, s=site):
                return logits(stack, m, s, theta, clean)

            params[key], fitlog[key] = fit(
                init[-9:] if site == "off" else init, freq, held, predict
            )
            score[key] = predict(params[key])
        choices[mode] = max(t.SITES, key=lambda s, m=mode: fitlog[f"{m}_{s}"]["score"])
        score[mode] = score[f"{mode}_{choices[mode]}"]
    mode = max(MODES, key=lambda m: fitlog[f"{m}_{choices[m]}"]["score"])
    site = choices[mode]
    theta = params[f"{mode}_{site}"]
    score["chosen"] = score[mode]
    for method in ("invert", "erase", "direct"):
        score[method] = logits(stack, mode, site, theta, clean, method)
    gap = float((score["chosen"] - score["direct"]).abs().max())
    if not gap <= 1e-8:
        raise ArithmeticError("direct")
    test, log = generate(seeds["test"], 1024, True)
    checks = revisions(log, stack, theta, mode, site, score["chosen"].flatten())
    return {
        "seeds": seeds,
        "cuts": cuts,
        "choices": choices,
        "mode": mode,
        "fit": fitlog,
        "normal": int((test.world > 0).sum()),
        "max_abs": gap,
        "revision": checks,
        "trial": b.evaluate(test, score),
    }


def combine(rows):
    result = b.combine(rows)
    result["note"] = (
        "Each new prediction uses ten paired and one target receipt. The ledger retains 11 randomized actions and 11 outcomes plus context and word per case. Revisions concern one reward record, not a new intervention. Hidden state and logits use deterministic enumeration of the 24 summaries and four literal question tokens. Deltas and leave-one-network-out refer to chosen minus other. The positive world is counted as normal. No speed or peak memory comparison."
    )
    return result


if __name__ == "__main__":
    blocks = audit(BASE)
    t.setup()
    print(
        json.dumps(
            combine([run(row) for row in blocks]), sort_keys=True, allow_nan=False
        )
    )
