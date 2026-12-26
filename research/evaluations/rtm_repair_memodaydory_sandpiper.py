"""SANDPIPER. Recover the original token law with a differential read only."""

import json

import rtm_repair_memodaydory_lapwing as v
import torch

a, s, r, l, f = v.a, v.s, v.r, v.l, v.f
SEEDS = (1841101, 1841102, 1841103)


def restored_prior(prior, start):
    """No prefix re-evaluation. A single read at time 0 changed layer 4."""
    if start.shape != prior[-1].state.shape:
        raise ValueError("bad starting state")
    return (*prior[:-1], prior[-1]._replace(state=start))


def recover(stack, frame, old_minus_new):
    diff = r.z.transport(old_minus_new, frame)
    hidden = r.t.hidden(stack, frame, diff, r.t.query(frame))
    return diff, hidden


def replay(stack, base, new, u, temp, direct):
    delta = new[-1].state - base.start
    b = r.earliest(delta.flatten(1).norm(dim=-1), base.cuts.double())
    n = len(b)
    tokens = base.tokens.clone()
    steps = torch.zeros_like(b)
    aux = torch.zeros_like(b)
    rows = torch.where(b > 0)[0]
    cache = r.n.select(new, rows)
    diff = -delta[rows]
    active = rows
    split = torch.zeros_like(b, dtype=torch.bool)
    word = torch.full((n,), 3, dtype=torch.long)
    updated = tuple(
        c._replace(state=torch.empty_like(c.state), tail=torch.empty_like(c.tail))
        for c in new
    )
    for j in range(s.STEPS):
        if not len(rows):
            break
        cache, frame = l.step(stack, cache, word[rows], 2, None, direct)
        logits = l.logits(stack, frame.hidden) / temp
        out = s.sample(logits, u[rows, j])
        steps[rows] += 1
        if len(active):
            matched = torch.where(~split[rows])[0]
            if not torch.equal(rows[matched], active):
                raise ArithmeticError("mismatched histories")
            diff, hidden = recover(stack, r.n.select(frame, matched), diff)
            p = (l.logits(stack, hidden) / temp).softmax(1)
            q = logits[matched].softmax(1)
            old_word = base.tokens[active, j]
            out[matched] = a.couple(p, q, u[active, j], old_word)
            aux[active] += 1
            split[active] = out[matched] != old_word
            keep = (~split[active]) & (j + 1 < b[active])
            active = active[keep]
            diff = diff[keep]
        tokens[rows, j] = out
        word[rows] = out
        if j + 1 == s.STEPS:
            r.write_cache(updated, rows, cache)
            break
        cont = torch.where(split[rows] | (j + 1 < b[rows]))[0]
        rows = rows[cont]
        cache = r.n.select(cache, cont)
    safe = torch.where((~split) & (b < s.STEPS))[0]
    if len(safe):
        r.write_cache(updated, safe, r.endpoint(base, safe, delta))
    return (tokens, updated), b, steps, aux


def ledger(old):
    current = old["new_prefill"] + old["new"]
    return {
        "full_new": old["full_new"],
        "rebuild": old["all"],
        "replace_start": current + old["old"],
        "new_network_steps": current,
        "differential_reads": old["old"],
        "difference_transports": old["old"],
        "new_generated": old["new"],
        "splits": old["splits"],
        "endpoint_updates": old["skipped"],
    }


def check(stack, seed, u, temp, direct, refs):
    orig = a.build(stack, seed, u, temp, direct)
    base = orig.saved
    cdf = f.anchor(stack, seed, u, temp, direct)
    old = r.prefill(stack, seed, 0, direct)
    anchor = base.tokens, base.final
    peak = r.compare(anchor, (cdf.tokens, cdf.final))
    phases = {}
    for phase, changes in f.PHASES:
        new = r.prefill(stack, seed, changes, direct)
        restored = restored_prior(new, base.start)
        for x, y in zip(restored, old, strict=True):
            if not all(torch.equal(s1, s2) for s1, s2 in zip(x, y, strict=True)):
                raise ArithmeticError("prefix does not rejoin")
        pair, b, steps, aux = replay(stack, base, new, u, temp, direct)
        exact = a.full(stack, new, orig, u, temp, direct)
        peak = max(peak, r.compare(pair, (exact.tokens, exact.final)))
        costs = v.account(exact.first, b, steps, aux)
        plain, meta = f.replay(stack, new, u, temp, direct, cdf)
        trial = s.path(stack, new, u, temp, direct)
        peak = max(peak, r.compare(plain, (trial.tokens, trial.final)))
        first = l.first(cdf.tokens, trial.tokens)
        cuts = torch.tensor(meta["b"])
        ys, _ = v.counts(first, cuts)
        if int(ys.sum()) != meta["generated"]:
            raise ArithmeticError("incorrect CDF accounting")
        c = v.account(first, cuts, ys, torch.zeros_like(cuts), True)
        phases[phase] = {k: {**ledger(costs[k]), "cdf": c[k]["all"]} for k in costs}
        for label, run in (("coupled", pair), ("cdf", plain)):
            key = (label, phase)
            if direct:
                peak = max(peak, r.compare(refs[key], run))
            else:
                refs[key] = run
            if phase == "undo":
                peak = max(peak, r.compare(anchor, run))
            if phase == "redo":
                peak = max(peak, r.compare(refs[label, "edit"], run))
            held = torch.arange(224, 256)
            peak = max(peak, r.compare(r.n.select(run, held), r.n.select(anchor, held)))
    if phases["edit"] != phases["redo"]:
        raise ArithmeticError("reapplication mismatch")
    return {
        "seed": seed,
        "temp": temp,
        "direct": direct,
        "max_abs": peak,
        "phases": phases,
    }


@torch.no_grad()
def evaluate():
    cases = []
    for seed in SEEDS:
        stack = l.t.make(seed)
        u = s.draws(seed, "cdf")
        for temp in s.TEMPS:
            refs = {}
            for direct in (False, True):
                cases.append(check(stack, seed, u, temp, direct, refs))
            if cases[-1]["phases"] != cases[-2]["phases"]:
                raise ArithmeticError("internal and direct counts differ")
    return {
        "cases": cases,
        "tol": s.EPS,
        "scope": "Rebuild and replace_start are cost identities verified from split and certificate positions. The differential method and CDF are executed. No timing or RSS.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
