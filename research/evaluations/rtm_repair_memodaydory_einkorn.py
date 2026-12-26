"""EINKORN. Store masked observations' moments and recover a tool-only read."""

import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import rtm_repair_memodaydory_oats as o
import rtm_repair_memodaydory_rye as rye
import rtm_repair_memodaydory_sorghum as s
import torch

a = s.a


def counts(pair):
    if len(pair) != 2 or any(len(p) != 128 or set(p) - set("0123") for p in pair):
        raise ValueError("two histories of 128 pairs required")
    return tuple(z.count("0") + z.count("3") for z in pair)


def revise(pair, h, i):
    row = pair[h]
    other = row[:i] + str(int(row[i]) ^ 1) + row[i + 1 :]
    return (pair[0], other) if h else (other, pair[1])


def corrections(pair):
    original = counts(pair)
    freq = Counter()
    for h in range(2):
        for i in range(128):
            changed = revise(pair, h, i)
            undo = revise(changed, h, i)
            redo = revise(undo, h, i)
            if undo != pair or redo != changed or counts(undo) != original:
                raise ArithmeticError("edit did not round-trip")
            after = counts(changed)
            if abs(after[h] - original[h]) != 1 or after[1 - h] != original[1 - h]:
                raise ArithmeticError("wrong affected count")
            freq[after] += 1
    return freq


def words(t):
    return tuple(t.bfloat16().contiguous().flatten().view(torch.uint16).tolist())


def tensor(row):
    return torch.tensor(row, dtype=torch.uint16).view(torch.bfloat16).to(s.DT)


@cache
def packet(key):
    return (*words(s.encode([key], "center")), key[0] * 256 + key[1])


def unpack(payload):
    idx = divmod(payload[2], 256)
    if max(idx) > 128:
        raise ValueError("invalid count")
    return tensor(payload[:2]), idx


def restored(base, keys):
    frames = [rye.pack(base, packet(key)) for key in keys]
    result = []
    for frame, key in zip(frames, keys, strict=True):
        state, payload = rye.unpack(frame)
        x, count = unpack(payload)
        if state != base or count != key or payload != packet(key):
            raise ArithmeticError("payload recovery failed")
        result.append((tensor(state).reshape(4, 3, 2), x, count))
    state, values, used = zip(*result, strict=True)
    return frames, torch.stack(state), torch.stack(values), used


def changes(p, q):
    # Compare answers by response sign only if the chosen action stayed fixed.
    act = same_branch = 0
    for (a1, ids1), (a2, ids2) in zip(p, q, strict=True):
        if a1 != a2:
            act += 1
        else:
            same_branch += sum(i != j for i, j in zip(ids1, ids2, strict=True))
    return int(p != q), act, same_branch


def decode(rows, ids):
    plan = []
    for t, j in zip(rows, ids, strict=True):
        action, answers = t["choices"][j]
        plan.append((action, tuple(answers)))
    return tuple(plan)


def run(stack, site, ids, rows, record):
    pair = record["role"], record["wire"]
    original = counts(pair)
    edits = corrections(pair)
    keys = [original]
    for key in edits:
        keys.extend((key, original, key))
    caches = a.initial(stack, 1)
    for token in ids:
        _, caches = o.step(stack, caches, site, token[None])
    pos = a.t.SITES.index(site)
    base = words(caches[pos].state)
    frames, states, values, used = restored(base, keys)
    before = states.clone()
    raw, check, err = s.reader(s.design(rows), values, "center", states)
    if not torch.equal(before, states):
        raise ArithmeticError("the temporary read changed the normal state")
    chosen = s.repair(rows, used, raw, check)
    plans = [decode(rows, row) for row in chosen.tolist()]
    for key, plan in zip(keys, plans, strict=True):
        if plan != s.c.r.policy(s.c.law(*key)):
            raise ArithmeticError("direct policy disagrees")
    result = Counter(
        {
            "records": 1,
            "edits": sum(edits.values()),
            "distinct_edits": len(edits),
            "frames": len(keys),
            "compact": sum(len(f) == 24 for f in frames),
            "reads": chosen.numel(),
            "rechecks": int(check.sum()),
            "uncorrected": int((raw != chosen).sum()),
        }
    )
    for j, n in enumerate(edits.values()):
        first = 3 * j + 1
        reset = first + 1
        again = first + 2
        for items in (plans, frames):
            if items[reset] != items[0] or items[again] != items[first]:
                raise ArithmeticError("revision did not restore state and decisions")
        changed, actions, answers = changes(plans[0], plans[first])
        result.update(
            {
                "policy": changed * n,
                "action_contexts": actions * n,
                "answer_branches": answers * n,
            }
        )

    # All frame matrices were checked bitwise against base. Check all next tokens
    # with one recovered matrix versus the independent rounded control.
    def next_scores(st):
        new = list(caches)
        new[pos] = new[pos]._replace(state=st)
        return o.step(
            stack,
            a.select(new, torch.zeros(32, dtype=torch.long)),
            site,
            torch.arange(32),
        )[0]

    clean = next_scores(caches[pos].state)
    restored_scores = next_scores(states[1:2])
    o.compare(clean, restored_scores)
    result["next_inputs"] = 32
    return result, err


@torch.no_grad()
def audit(rows, records):
    if len(records) != 108:
        raise ValueError("incomplete history set")
    totals = {site: Counter() for site in a.t.SITES}
    peak = 0
    for i in range(4):
        stack = a.t.make(1785201 + i)
        gen = torch.Generator().manual_seed(1785301 + i)
        inputs = torch.randint(32, (27, 8), generator=gen)
        for ids, rec in zip(inputs, records[i::4], strict=True):
            for site in a.t.SITES:
                costs, gap = run(stack, site, ids, rows, rec)
                totals[site].update(costs)
                peak = max(peak, gap)
    return {
        "sites": totals,
        "max_score_error": peak,
        "direct_mismatches": 0,
        "different_next_logits": 0,
    }


if __name__ == "__main__":
    a.t.setup()
    rows, raw = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(
        json.dumps(
            audit(rows["contexts"], raw["records"]), sort_keys=True, allow_nan=False
        )
    )
