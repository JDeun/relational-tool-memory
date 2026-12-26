"""WATERWAY. Resolve competing explanations without peeking at unobserved 11."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_scantling as fit
import torch
from rtm_repair_memodaydory_camber import SEEDS
from rtm_repair_memodaydory_scantling import cache, cw, ff, j, law, sp, ts

MAIN = "compact"
CLASSES = {
    "XOR": cw.br.XOR,
    "OR": cw.br.OR,
    "A": cw.br.A,
    "B": cw.br.B,
    "Aonly": (0, 0, 1, 0),
    "Bonly": (0, 1, 0, 0),
}


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def sign(score):
    return torch.where(score > 0, 1, -1)


def resolve(one, two):
    return torch.where(sign(one) == sign(two), sign(one), 0)


def pending(history):
    # Never accept a fill value for an untested fourth setting.
    if any(any(x.setting == 3 for x in data) for pair in history for data, _ in pair):
        raise ValueError("Future observation in provisional set")
    base = cw.infer(history)[:, :, :3]
    return [
        torch.cat((base, base.new_full((*base.shape[:2], 1), s)), 2) for s in (-1, 1)
    ]


def recurrent(net, cue, z):
    _n, m, _ = z.shape
    pref = cue[:, None].expand(-1, m, -1, -1)
    seq = torch.cat((pref, z[:, :, None]), 2)
    return net.layer(seq.flatten(0, 1), 0)[:, -1].reshape_as(z)


def score(net, c, raw, cue, mass, tab):
    """Full recurrence reference. Unary reads bypass internal writes in every arm."""
    x = cw.memory(mass, tab)
    s = j.direct(mass, tab)
    ids = ts.group(s, tab)
    single = fit.unary(tab)
    w = c[MAIN]
    z = sp.slot(x, w)
    h = recurrent(net, cue, z)
    exact = cache.prepare(net, cue)
    st = cache.Cache(*(t.repeat_interleave(tab.size(1), 0) for t in exact))
    h2 = cache.finish(net, st, z.flatten(0, 1)).reshape_as(z)
    err = float((h - h2).abs().max())
    require(err <= 1e-9, "Compact state mismatch")
    clean = net.layer(raw, 0)[:, -1]
    scores = {"direct": s}

    def add(name, k, value):
        scores[name] = torch.where(single, s, ts.mix(s, value, c[k + "Alpha"][ids]))
        if name in (*fit.HEADS, *fit.RIDGES):
            scores[name + "Raw"] = torch.where(single, s, value)

    add(MAIN, MAIN, sp.value(z, h - z, w))
    add("exact", MAIN, sp.value(z, h2 - z, w))
    err = max(err, cw.c.equal_scores(scores[MAIN], scores["exact"]))
    add("removed", MAIN, w[48].expand_as(s))
    token = raw[:, None, -1].expand_as(z)
    add("untouched", MAIN, sp.value(token, clean[:, None] - token, w))
    reverse = sp.slot(cw.memory(mass, -tab), w)
    add("reverse", MAIN, sp.value(reverse, recurrent(net, cue, reverse) - reverse, w))
    for k in ("full", "empty", "output", "mlp"):
        w = c[k]
        slot = sp.slot(x, w)
        if k == "full":
            extra = recurrent(net, raw[:, :-1], slot) - slot
        elif k == "empty":
            extra = recurrent(net, torch.zeros_like(cue), slot) - slot
        elif k == "output":
            extra = slot * clean[:, None]
        else:
            extra = slot.tanh()
        add(k, k, sp.value(slot, extra, w))
    for k in fit.RIDGES:
        evidence = cue.repeat_interleave(tab.size(1), 0)
        value = fit.features(x[:, :, 4:].flatten(0, 1), evidence, k) @ c[k]
        add(k, k, value.reshape_as(s))
    require(all(t.isfinite().all() for t in scores.values()), "Nonfinite read")
    return scores, err


def rebuild(net, c, x, tools, history, obs):
    cue, mass = fit.held(x, tools, history, c)
    tab = cw.infer(obs)[tools]
    active = ~fit.unary(tab)
    s = j.direct(mass, tab)
    i, m = active.nonzero(as_tuple=True)
    w = c[MAIN]
    z = sp.slot(cw.memory(mass, tab)[i, m], w)
    out = ff.stream(net, cue)
    picked = cache.Cache(*(t[i] for t in out))
    h = cache.finish(net, picked, z)
    a = c[MAIN + "Alpha"][ts.group(s, tab)]
    answer = s.clone()
    answer[i, m] = ts.mix(s[i, m], sp.value(z, h - z, w), a[i, m])

    def scatter(values):
        result = values.new_zeros((*s.shape, values.shape[-1]))
        result[i, m] = values
        return result

    return {
        "cue": cue,
        "mass": mass,
        "tail": out.tail,
        "state": out.state,
        "tab": tab,
        "active": active,
        "write": scatter(z),
        "hidden": scatter(h),
        "score": answer,
        "sign": sign(answer),
    }


def revisions(net, c, seed, v, history, e, after):
    def read(obs):
        return rebuild(net, c, v.x, v.tools, history, obs)

    start = read(e.measured)
    gap = cw.c.equal_scores(start["score"], after[MAIN])
    changes = []
    for m in range(2):
        alt = fit.source(seed, 1, change=(m == 0, m == 1))
        require(alt.original == e.original, "First three interventions changed")
        for tool in range(8):
            obs = list(e.measured)
            pair = list(obs[tool])
            pair[m] = alt.measured[tool][m]
            obs[tool] = tuple(pair)
            a, undo, redo = read(obs), read(e.measured), read(obs)
            scope = (v.tools[:, None] == tool) & (torch.arange(2) == m)
            for k, x in start.items():
                require(
                    torch.equal(x, undo[k]) and torch.equal(a[k], redo[k]),
                    "Version restoration",
                )
                if k in ("cue", "mass", "tail", "state"):
                    require(torch.equal(x, a[k]), "Prefix movement")
                else:
                    delta = x[~scope]
                    other = a[k][~scope]
                    if k in ("write", "hidden", "score"):
                        error = float((delta - other).abs().max())
                        require(error <= 1e-9, f"Unrelated {k} unstable")
                        gap = max(gap, error)
                    else:
                        require(torch.equal(delta, other), f"Unrelated {k} changed")
            changed = (a["tab"] != start["tab"]).any(-1)
            require(torch.equal(changed, scope) and gap <= 1e-9, "Change scope")
            require(
                torch.equal(a["tab"][scope], alt.truth[v.tools][scope]),
                "Unconfirmed revision",
            )
            changes.append(
                [
                    int(scope.sum()),
                    int((start["active"] != a["active"]).sum()),
                    int(((start["write"] != a["write"]).any(-1) & scope).sum()),
                    int(((start["hidden"] != a["hidden"]).any(-1) & scope).sum()),
                    int((start["sign"] != a["sign"]).sum()),
                ]
            )
    return [sum(row) for row in zip(*changes, strict=True)], gap


def grade(pred, y, tools):
    counts = {}
    lost = []
    hit = pred[MAIN] == y
    for k, p in pred.items():
        ok = p == y
        diff = hit.long() - ok.long()
        delta = int(diff.sum())
        ds = delta - int(diff.reshape(-1, 4).sum(1).max())
        dt = delta - int(
            torch.zeros(8, dtype=torch.long).scatter_add_(0, tools, diff.sum(1)).max()
        )
        counts[k] = [
            int(ok.sum()),
            int(ok.all(1).sum()),
            int((p == 0).sum()),
            ds,
            dt,
            int((diff > 0).sum()),
            int((diff < 0).sum()),
        ]
        if (
            k != MAIN
            and min(delta, int(hit.all(1).sum() - ok.all(1).sum()), ds, dt) <= 0
        ):
            lost.append(k)
    return {"counts": counts, "failed": sorted(lost)}


def changes(p, q, y):
    correct = p == y
    now = q == y
    return [
        int((~correct & now & (p != 0)).sum()),
        int(((p == 0) & now).sum()),
        int((correct & ~now).sum()),
        int(((p == 0) & ~now).sum()),
    ]


def segments(v, t, y, old, new):
    masks = {}
    for m in (0, 1):
        masks["mode" + str(m)] = (torch.arange(2) == m).expand_as(y)
        masks[("keep", "invert")[m]] = (v.correction[:, None] == m).expand_as(y)
        for i in (0, 1):
            masks[("A", "B")[m] + str(i)] = ((v.forced[:, m, None] > 0) == i).expand_as(
                y
            )
    for name, table in CLASSES.items():
        masks[name] = (t == (2 * t.new_tensor(table) - 1)).all(2)
    require(sum(int(masks[k].sum()) for k in CLASSES) == y.numel(), "Missing table")
    return {
        tag: {
            "size": int(b.sum()),
            "paths": {
                k: [
                    int((p[b] == y[b]).sum()),
                    int((new[k][b] == y[b]).sum()),
                    int((p[b] == 0).sum()),
                ]
                for k, p in old.items()
            },
        }
        for tag, b in masks.items()
    }


def panel(net, c, v, seed, history, e):
    cue, mass = fit.held(v.x, v.tools, history, c)
    alternatives = [
        score(net, c, v.x, cue, mass, t[v.tools]) for t in pending(e.original)
    ]
    a, b = alternatives
    before = {k: resolve(a[0][k], b[0][k]) for k in a[0]}
    t = cw.infer(e.measured)[v.tools]
    result, gap = score(net, c, v.x, cue, mass, t)
    after = {k: sign(z) for k, z in result.items()}
    for k, p in result.items():
        gap = max(
            gap, cw.c.equal_scores(p, torch.where(t[:, :, 3] > 0, b[0][k], a[0][k]))
        )
    moves, error = revisions(net, c, seed, v, history, e, result)
    require(torch.equal(t, e.truth[v.tools]), "Measured truth")
    truth = cw.target(v.forced, e.truth[v.tools])
    require(
        torch.equal(v.tools[::2], v.tools[1::2])
        and torch.equal(truth[::2], truth[1::2]),
        "Repeated situations",
    )
    return {
        "before": grade(before, truth, v.tools),
        "after": grade(after, truth, v.tools),
        "moves": moves,
        "maxError": max(gap, a[1], b[1], error),
        "change": {k: changes(p, after[k], truth) for k, p in before.items()},
        "segments": segments(v, t, truth, before, after),
    }


def trial(seed, c):
    net = fit.network(seed)
    valid = law.scene(seed, 1, ordinary=True)
    history = law.evidence(seed, 1)
    e = fit.source(seed, 1)
    return {k: panel(net, c, v, seed, history[k], e) for k, v in valid.items()}


@torch.no_grad()
def report(path):
    packed = json.loads(Path(path).read_bytes())
    trials = {i: trial(i, fit.load(packed[str(i)])) for i in SEEDS}
    failed = {
        k
        for panels in trials.values()
        for v in panels.values()
        for t in ("before", "after")
        for k in v[t]["failed"]
    }
    return {
        "trials": trials,
        "strict": not failed,
        "withoutExact": not failed - {"exact"},
        "counts": [
            "hits",
            "paired",
            "pending",
            "minDropSituation",
            "minDropTool",
            "fixedVsControl",
            "lostVsControl",
        ],
        "change": ["wrongToRight", "pendingToRight", "rightToWrong", "pendingToWrong"],
        "moves": ["scope", "active", "write", "hidden", "answers"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            report(sys.argv[1]), sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    )
