"""FURL. Train with paired polarity, read one orientation at a time.

The opposite pass is an audit. Only the two explicitly marked two-read
controls use both representations to predict the same test row.
"""

import json
import math

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(994301, 994309)
DIRECT = ("direct2", "direct4", "gateSum", "keySum")
MAIN = "replaceBoth"
BASE = "addOne"
TOL = 1e-9


def _axes():
    k = torch.tensor([1, -1] * 4, dtype=torch.float64) / math.sqrt(8)
    v = torch.tensor([1, 1, -1, -1] * 2, dtype=torch.float64) / math.sqrt(8)
    return k, v


def panel(seed):
    gen = torch.Generator(device="cpu").manual_seed(seed + 10000)

    def bit():
        return torch.randint(2, (384,), generator=gen).double()

    y = 2 * bit() - 1
    sign = 2 * bit() - 1
    m = sign / (1 + 2 * bit())
    h = torch.randn((384, 12, 8), dtype=torch.float64, generator=gen)
    h[:, :-1] += 0.2 * y[:, None, None] * _axes()[0]
    return h, y, m


def _gate(h, k):
    x = h[:, :-1]
    norm = x.norm(dim=-1)
    proj = (x @ k) / torch.where(norm > 0, norm, 1.0)
    return 0.5 * norm * torch.tanh(math.sqrt(8) * proj)


def _write(h, delta, v, replace):
    z = h.clone()
    if replace:
        z[:, :-1] -= (h[:, :-1] @ v)[..., None] * v
    z[:, :-1] += delta
    return z


def _pool(x):
    z = torch.cat((x[:, :-1].mean(1), x[:, -1]), dim=-1)
    norm = z.norm(dim=-1, keepdim=True)
    return z / torch.where(norm > 0, norm, 1.0)


def _ridge(x, y, factor=1.0):
    penalty = 0.1 * torch.eye(x.shape[1], dtype=x.dtype)
    return torch.linalg.solve(factor * (x.T @ x) + penalty, factor * (x.T @ y))


def _counts(a, b, target, odd, even):
    if not all(torch.isfinite(x).all() for x in (a, b, odd, even)):
        raise ArithmeticError("Nonfinite readout")
    first = a * target > 0
    second = b * target < 0
    opposite = (a.sign() * b.sign()) < 0
    ties = (a == 0) | (b == 0)
    dominance = odd.abs() > even.abs()
    equal = odd.abs() == even.abs()
    mismatch = (dominance != opposite) | (ties != equal)
    if (mismatch & ((odd.abs() - even.abs()).abs() > TOL)).any():
        raise ArithmeticError("Inconsistent half-sum test")
    return {
        "rows": len(target),
        "hits": int(first.sum() + second.sum()),
        "original": int(first.sum()),
        "reversed": int(second.sum()),
        "opposite": int(opposite.sum()),
        "both": int((first & second).sum()),
        "scoreTies": int(ties.sum()),
        "oddDominant": int(dominance.sum()),
        "equalMagnitude": int(equal.sum()),
        "boundaryMismatches": int(mismatch.sum()),
    }


def _paired(z, reverse, target, n):
    """Return predictions and independent parity checks, held-out rows only."""
    odd = (z - reverse) / 2
    even = (z + reverse) / 2
    labels = target[:n]
    one = _ridge(z[:n], labels)
    both = _ridge(torch.cat((z[:n], reverse[:n])), torch.cat((labels, -labels)), 0.5)
    parity = _ridge(
        torch.cat((odd[:n], even[:n])), torch.cat((labels, torch.zeros_like(labels)))
    )
    err = (parity - both).abs().max().item()
    if not math.isfinite(err) or err > TOL:
        raise ArithmeticError("Paired and parity coefficients disagree")
    readings = {}
    for name, w in (("One", one), ("Both", both)):
        readings[name] = (z[n:] @ w, reverse[n:] @ w, odd[n:] @ w, even[n:] @ w)
    for name, w in (("TwoReadBoth", both), ("TwoReadOdd", _ridge(odd[:n], labels))):
        effect = odd[n:] @ w
        readings[name] = (effect, -effect, effect, torch.zeros_like(effect))
    return readings, err


@torch.inference_mode()
def evaluate(net, h, y, m, n):
    """The hidden labels are used only for fitting or held-out scoring."""
    k, v = _axes()

    def suffix(x):
        return net.layer(net.layer(x, 3), 4)

    raw = suffix(h)
    scalar = _gate(h, k)
    delta = (m[:, None] * scalar)[..., None] * v
    target = y * m.sign()
    readings = {}
    errors = {}
    for output in (False, True):
        for replace in (False, True):
            name = ("output" if output else "") + ("Replace" if replace else "Add")
            name = name[0].lower() + name[1:]

            def feature(d, late=output, erase=replace):
                if late:
                    return _pool(_write(raw, d, v, erase))
                return _pool(suffix(_write(h, d, v, erase)))

            pair, errors[name] = _paired(feature(delta), feature(-delta), target, n)
            for tag, values in pair.items():
                readings[name + tag] = values
    for arm, x in zip(DIRECT[:2], (h, raw), strict=True):
        pooled = _pool(x)
        value = pooled[n:] @ _ridge(pooled[:n], y[:n])
        score = m[n:].sign() * value
        readings[arm] = (score, -score, score, torch.zeros_like(score))
    for arm, value in (("gateSum", scalar.sum(1)), ("keySum", (h[:, :-1] @ k).sum(1))):
        score = m[n:].sign() * value[n:]
        readings[arm] = (score, -score, score, torch.zeros_like(score))

    def group(mask):
        return {
            name: _counts(a[mask], b[mask], target[n:][mask], odd[mask], even[mask])
            for name, (a, b, odd, even) in readings.items()
        }

    strong = m[n:].abs() == 1
    return {
        "all": group(slice(None)),
        "byMagnitude": {"1": group(strong), "1/3": group(~strong)},
        "maxCoefficientError": max(errors.values()),
    }


def _pool_counts(rows):
    return {
        name: {k: sum(row[name][k] for row in rows) for k in counts}
        for name, counts in rows[0].items()
    }


def summarize(trials):
    values = list(trials.values())
    total = _pool_counts([r["all"] for r in values])
    by_magnitude = {
        group: _pool_counts([r["byMagnitude"][group] for r in values])
        for group in ("1", "1/3")
    }

    def wins(a):
        return total[MAIN]["both"] > total[a]["both"]

    flags = {
        "improvesThree": all(
            total[MAIN][k] > total[BASE][k] for k in ("hits", "opposite", "both")
        ),
        "jointBetterEachSeed": all(
            r["all"][MAIN]["both"] > r["all"][BASE]["both"] for r in values
        ),
        "jointBetterOutput": wins("outputReplaceBoth"),
        "jointBetterAllDirect": all(wins(a) for a in DIRECT),
        "parityAgreement": all(r["boundaryMismatches"] == 0 for r in total.values()),
    }
    return {
        "bySeed": trials,
        "all": total,
        "byMagnitude": by_magnitude,
        "maxCoefficientError": max(r["maxCoefficientError"] for r in values),
        "flags": flags,
    }


def report():
    trials = {}
    for seed in SEEDS:
        cfg, w, _ = fixture(seed)
        model = Dory(cfg, w, backend=recurrent)
        trials[str(seed)] = evaluate(model, *panel(seed), 128)
    return summarize(trials)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
