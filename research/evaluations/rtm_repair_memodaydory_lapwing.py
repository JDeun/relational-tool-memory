"""LAPWING. Pay for on-demand reconstruction of old probabilities during repair."""

import json

import rtm_repair_memodaydory_avocet as a
import torch

s = a.s
f = a.f
r = a.r
l = a.l
SEEDS = (1838101, 1838102, 1838103)


def prior_rows(stack, seed, rows, direct):
    ids = r.s.prefix(seed)[rows]
    effect = r.effects(seed, 0)[rows]
    cache = l.initial(stack, len(ids))
    for j, word in enumerate(ids.unbind(1)):
        cache, _ = l.step(stack, cache, word, 2, effect if j == 0 else None, direct)
    return cache


def counts(first, b):
    if first.shape != b.shape or not bool(((first >= 0) & (first <= s.STEPS)).all()):
        raise ValueError("invalid split")
    ok = (b < s.STEPS) & (first >= b)
    if bool((ok & (first < s.STEPS)).any()):
        raise ArithmeticError("split certified")
    return torch.where(ok, b, s.STEPS), torch.minimum(b, first + 1)


def repair(stack, seed, base, new, u, temp, direct):
    delta = new[-1].state - base.start
    norm = delta.flatten(1).norm(dim=-1)
    b = r.earliest(norm, base.cuts.double())
    n = len(b)
    generated = torch.zeros_like(b)
    original = torch.zeros_like(b)
    tokens = base.tokens.clone()
    # The new trajectory continues after splitting. The original stops there.
    rows = torch.where(b > 0)[0]
    following = rows.clone()
    corrected = r.n.select(new, rows)
    old = prior_rows(stack, seed, following, direct) if len(following) else None
    first = torch.full_like(b, s.STEPS)
    word = torch.full((n,), 3, dtype=torch.long)
    updated = tuple(
        c._replace(state=torch.empty_like(c.state), tail=torch.empty_like(c.tail))
        for c in new
    )
    for j in range(s.STEPS):
        if not len(rows):
            break
        corrected, frame = l.step(stack, corrected, word[rows], 2, None, direct)
        z = l.logits(stack, frame.hidden) / temp
        chosen = s.sample(z, u[rows, j])
        generated[rows] += 1
        if len(following):
            idx = torch.where(first[rows] == s.STEPS)[0]
            if not torch.equal(rows[idx], following):
                raise ArithmeticError("prefix indexing")
            old, orig = l.step(stack, old, word[following], 2, None, direct)
            p = (l.logits(stack, orig.hidden) / temp).softmax(1)
            q = z[idx].softmax(1)
            initial = base.tokens[following, j]
            original[following] += 1
            chosen[idx] = a.couple(p, q, u[following, j], initial)
            split = chosen[idx] != initial
            first[following[split]] = j
            stay = torch.where((~split) & (j + 1 < b[following]))[0]
            following = following[stay]
            old = r.n.select(old, stay)
        tokens[rows, j] = chosen
        word[rows] = chosen
        if j == s.STEPS - 1:
            r.write_cache(updated, rows, corrected)
            break
        nxt = torch.where((j + 1 < b[rows]) | (first[rows] < s.STEPS))[0]
        corrected = r.n.select(corrected, nxt)
        rows = rows[nxt]
    safe = torch.where((first == s.STEPS) & (b < s.STEPS))[0]
    if len(safe):
        r.write_cache(updated, safe, r.endpoint(base, safe, delta))
    return (tokens, updated), b, generated, original


def account(first, b, generated, old, cdf=False):
    exp_new, exp_old = counts(first, b)
    if not torch.equal(generated, exp_new):
        raise ArithmeticError("wrong generation count")
    if not torch.equal(old, torch.zeros_like(b) if cdf else exp_old):
        raise ArithmeticError("wrong old count")

    def group(rows):
        prefill = 4 * len(rows)
        rebuild = 4 * int((old[rows] > 0).sum())
        new_steps = int(generated[rows].sum())
        old_steps = int(old[rows].sum())
        return {
            "rows": len(rows),
            "new_prefill": prefill,
            "old_prefill": rebuild,
            "new": new_steps,
            "old": old_steps,
            "full_new": prefill + len(rows) * s.STEPS,
            "all": prefill + rebuild + new_steps + old_steps,
            "splits": int((first[rows] < s.STEPS).sum()),
            "skipped": int((generated[rows] < s.STEPS).sum()),
        }

    return {
        "target": group(torch.arange(224)),
        "unrelated": group(torch.arange(224, 256)),
    }


def audit(stack, seed, u, temp, direct, refs):
    original = a.build(stack, seed, u, temp, direct)
    base = original.saved
    cdf = f.anchor(stack, seed, u, temp, direct)
    anchor = (base.tokens, base.final)
    peak = r.compare(anchor, (cdf.tokens, cdf.final))
    phases = {}
    for phase, changes in f.PHASES:
        new = r.prefill(stack, seed, changes, direct)
        paired, b, y, x = repair(stack, seed, base, new, u, temp, direct)
        # Diagnostic reference alone uses the full original probabilities.
        oracle = a.full(stack, new, original, u, temp, direct)
        peak = max(peak, r.compare(paired, (oracle.tokens, oracle.final)))
        report = account(oracle.first, b, y, x)
        simple, meta = f.replay(stack, new, u, temp, direct, cdf)
        trial = s.path(stack, new, u, temp, direct)
        peak = max(peak, r.compare(simple, (trial.tokens, trial.final)))
        first = l.first(cdf.tokens, trial.tokens)
        b = torch.tensor(meta["b"])
        steps, _ = counts(first, b)
        if int(steps.sum()) != meta["generated"]:
            raise ArithmeticError("CDF generation count")
        plain = account(first, b, steps, torch.zeros_like(b), True)
        phases[phase] = {"coupled": report, "cdf": plain}
        for name, run in (("coupled", paired), ("cdf", simple)):
            key = (phase, name)
            if direct:
                peak = max(peak, r.compare(run, refs[key]))
            else:
                refs[key] = run
            held = torch.arange(224, 256)
            peak = max(peak, r.compare(r.n.select(run, held), r.n.select(anchor, held)))
            if phase == "undo":
                peak = max(peak, r.compare(run, anchor))
            if phase == "redo":
                peak = max(peak, r.compare(run, refs["edit", name]))
    if phases["edit"] != phases["redo"]:
        raise ArithmeticError("reapplication cost differs")
    return {
        "seed": seed,
        "temp": temp,
        "direct": direct,
        "phases": phases,
        "max_abs": peak,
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
                cases.append(audit(stack, seed, u, temp, direct, refs))
            if cases[-1]["phases"] != cases[-2]["phases"]:
                raise ArithmeticError("paired counts differ")
    return {
        "cases": cases,
        "per_original_row": {
            "prefill": 4,
            "generated": 16,
            "radius_steps": 16,
            "random_bytes": 16 * 8,
            "extra_bytes": 490,
            "audit_only_old_prob_bytes": 16 * 32 * 8,
        },
        "tol": s.EPS,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
