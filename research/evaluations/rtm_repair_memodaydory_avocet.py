"""AVOCET. Preserve conditional mass using a position inside the original bin."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_fulmar as f
import torch

s = f.s
r = s.r
l = s.l
SEEDS = (1837101, 1837102, 1837103)


class Original(NamedTuple):
    saved: r.Saved
    probabilities: torch.Tensor


class Replay(NamedTuple):
    tokens: torch.Tensor
    final: tuple
    first: torch.Tensor
    error: float


def bin_position(p, u, i):
    rows = torch.arange(len(p))
    prev = p.cumsum(1).roll(1, 1)
    prev[:, 0] = 0
    pi = p[rows, i]
    v = (u[:, 0] - prev[rows, i]) / pi
    if not bool(((v >= 0) & (v < 1)).all()):
        raise ArithmeticError("inconsistent inverse CDF")
    return pi, v


def radius(p, u, i, slopes):
    pi, v = bin_position(p, u, i)
    # Solve v < 1/(pi+(1-pi)*exp(limit)) for limit.
    log_margin = torch.log1p((1 - v) / (v * (1 - pi)))
    slope = slopes[torch.arange(len(p)), i].amax(1)
    return s.ratio(log_margin[:, None], slope[:, None])


def couple(p, q, u, i):
    pi, v = bin_position(p, u, i)
    threshold = (q[torch.arange(len(q)), i] / pi).clamp_max(1)
    word = i.clone()
    reject = v >= threshold
    if bool(reject.any()):
        excess = (q[reject] - p[reject]).clamp_min(0)
        cdf = (excess / excess.sum(1, keepdim=True)).cumsum(1)
        rem = (v[reject] - threshold[reject]) / (1 - threshold[reject])
        word[reject] = (cdf[:, :-1] <= rem[:, None]).sum(1)
        if bool((word[reject] == i[reject]).any()):
            raise ArithmeticError("rejected into the same category")
    return word


def marginal_error(p, q):
    common = torch.minimum(p, q)
    surplus = (q - p).clamp_min(0)
    rejection = (p - common).sum(1, keepdim=True)
    mass = surplus.sum(1, keepdim=True)
    corrected = common + surplus * rejection / torch.where(mass > 0, mass, 1)
    return float((corrected - q).abs().max())


def build(stack, seed, u, temp, direct):
    """The full old probabilities below belong to this reference only."""
    cache = r.prefill(stack, seed, 0, direct)
    start = cache[-1].state
    n = len(u)
    word = torch.full((n,), 3, dtype=torch.long)
    tokens, prob, limits = [], [], []
    op = torch.eye(3, dtype=l.t.DT).expand(n, 4, 3, 3)
    for j in range(s.STEPS):
        cache, frame = l.step(stack, cache, word, 2, None, direct)
        z = l.logits(stack, frame.hidden) / temp
        word = s.sample(z, u[:, j])
        p = z.softmax(1)
        op = r.z.transport(op, frame)
        limits.append(radius(p, u[:, j], word, s.slopes(stack, frame, op, temp)))
        prob.append(p)
        tokens.append(word)
    by_time = torch.stack(limits, 1)
    cuts = f.lower(torch.stack([by_time[:, b:].amin(1) for b in r.CUTS], 1))
    base = r.Saved(torch.stack(tokens, 1), cache, start, op, cuts)
    return Original(base, torch.stack(prob, 1))


def full(stack, prior, original, u, temp, direct):
    base = original.saved
    prev = prior
    word = torch.full((len(u),), 3, dtype=torch.long)
    same = torch.ones(len(u), dtype=torch.bool)
    tokens = []
    err = 0.0
    for j in range(s.STEPS):
        prev, frame = l.step(stack, prev, word, 2, None, direct)
        z = l.logits(stack, frame.hidden) / temp
        word = s.sample(z, u[:, j])
        if bool(same.any()):
            old = base.tokens[same, j]
            p = original.probabilities[same, j]
            q = z[same].softmax(1)
            err = max(err, marginal_error(p, q))
            word[same] = couple(p, q, u[same, j], old)
        same = same & (word == base.tokens[:, j])
        tokens.append(word)
    tok = torch.stack(tokens, 1)
    first = l.first(base.tokens, tok)
    norm = (prior[-1].state - base.start).flatten(1).norm(dim=-1)
    b = r.earliest(norm, base.cuts.double())
    if bool(((b <= first) & (first < s.STEPS)).any()) or err > s.EPS:
        raise ArithmeticError("invalid certificate or marginal")
    return Replay(tok, prev, first, err)


def summary(base, tokens):
    branch = l.first(base.tokens, tokens)
    if bool((branch[224:] != s.STEPS).any()):
        raise ArithmeticError("unrelated tool changed")
    return {
        "changed": int((branch[:224] < s.STEPS).sum()),
        "tokens": int((base.tokens[:224] != tokens[:224]).sum()),
        "hist": torch.bincount(branch[:224], minlength=s.STEPS + 1).tolist(),
    }


@torch.no_grad()
def evaluate():
    cases = []
    for seed in SEEDS:
        stack = l.t.make(seed)
        u = s.draws(seed, "cdf")
        for temp in s.TEMPS:
            ref = None
            for direct in (False, True):
                orig = build(stack, seed, u, temp, direct)
                base = orig.saved
                prior = r.prefill(stack, seed, 3, direct)
                a = full(stack, prior, orig, u, temp, direct)
                b = s.path(stack, prior, u, temp, direct)
                combo = (
                    (base.tokens, base.final),
                    (a.tokens, a.final),
                    (b.tokens, b.final),
                )
                same = int((a.tokens != b.tokens).any(1).sum())
                if direct:
                    err = max(r.compare(x, y) for x, y in zip(combo, ref, strict=True))
                else:
                    ref = combo
                    err = 0.0
                cases.append(
                    {
                        "seed": seed,
                        "temp": temp,
                        "direct": direct,
                        "max_abs": err,
                        "marginal_error": a.error,
                        "different_rows": same,
                        "coupled": summary(base, a.tokens),
                        "cdf": summary(base, b.tokens),
                    }
                )
    return {"cases": cases, "tol": s.EPS}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
