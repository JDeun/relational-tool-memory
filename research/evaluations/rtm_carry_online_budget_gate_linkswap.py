"""R5179. Replace past and recent relation reads within matched observable groups."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_reinforcement as prior
import torch

REG = "73d3c477da10ae0592d1ad6082a4e5ffaeb35ddf"
LOCK = "a6f6ca8e853e166de13a57ef04c57fe5def629d3b71a1b40551a3bb318da88bf"
cross = prior.cross
basis = cross.basis
MODES = ("internal", "direct", "off", "relationOff")
NAMES = ("original", "past", "recent", "pair", "restored")
REPEATS = 32


def assignments(panel, index):
    common = panel[0]
    rows = torch.where(common[:, 3] == 1)[0]
    x = common[rows]
    state = (4 * x[:, 1] + 2 * (x[:, 5] < 0) + x[:, 4]).long().numpy()
    rng = np.random.default_rng(5179 + index)
    perms = np.empty((REPEATS, len(rows)), dtype=np.int64)
    counts = []
    for value in np.unique(state):
        group = np.flatnonzero(state == value)
        counts.append([int(value), len(group)])
        for p in perms:
            p[group] = rng.permutation(group)
    assert (np.sort(perms, axis=1) == np.arange(len(rows))).all()
    assert (state[perms] == state).all()
    return (
        rows,
        torch.from_numpy(perms),
        {
            "groups": counts,
            "fixed": (perms == np.arange(len(rows))).sum(1).tolist(),
            "sha256": hashlib.sha256(perms.tobytes()).hexdigest(),
        },
    )


def projections(panel, rows, plan):
    state, group, b, c, early, _ = prior.parts(panel)
    r, key = group.T
    loc = torch.full((len(state) // 2,), -1, dtype=torch.long)
    loc[rows] = torch.arange(len(rows))
    row = loc[r % len(loc)]
    assert row.min() >= 0 and (state[r] % 12 // 4 == 2).all()
    action = torch.zeros(216, dtype=torch.long)
    t = b.new_zeros(216)
    action[prior.POST] = torch.tensor(plan["action"])
    t[prior.POST] = b.new_tensor(plan["amount"])
    z = prior.prev.table(action, t).reshape(24, 9, 5)[state[r]]
    gains = ((b[:, None] - z @ c) * z).sum(-1)
    return row, key, gains, early


def score(code, proj):
    row, key, gains, early = proj
    assert code.shape[-1] == 5
    result = early.expand(len(code), -1).clone()
    for seed in range(5):
        chosen = code[:, :, seed][:, row]
        values = gains.gather(1, chosen.T).T
        result.index_add_(1, key, values / 5)
    return result


def replay(panel, ix, rows, donors, a, mode, plan, expected):
    source = "relationOff" if mode == "off" else mode
    m = basis.MODES.index(source)
    u, v = [panel[2][a, :, m, i].transpose(0, 1) for i in ix[rows].T]
    proj = projections(panel, rows, plan)
    cuts = u.new_tensor(plan["cuts"])[2]

    def code(a, b):
        return prior.cross.fit.ternary.Gate.index(a * (b - a), cuts)

    inverse = donors[-1].argsort()
    first = code(u, v)[None]
    restored = code(u[donors[-1]][inverse], v[donors[-1]][inverse])[None]
    original = score(first, proj)
    out = {"original": original, "restored": score(restored, proj)}
    for name in NAMES[1:4]:
        x = u[donors] if name != "recent" else u
        y = v[donors] if name != "past" else v
        changed = code(x, y)
        if source == "relationOff":
            assert not u.any() and not v.any() and (changed == first).all()
            out[name] = original.expand(REPEATS, -1)
        else:
            out[name] = score(changed, proj)
    error = max(
        float((out[key] - u.new_tensor(expected)).abs().max())
        for key in ("original", "restored")
    )
    assert error < 1e-12
    return out, error


def summarize(raw, main):
    # trial, panel, training split, permutation, condition
    means = {k: v.mean((1, 2, 3)) for k, v in raw.items()}
    by_trial = {
        k: (means["original"] - v)[:, main].mean(1).tolist() for k, v in means.items()
    }
    return {"gains": by_trial, "scores": {k: v.tolist() for k, v in raw.items()}}


@torch.no_grad()
def report(folder):
    path = basis.t.path("5177-gate-reinforcement.json")
    assert basis.t.sha(path) == LOCK
    doc = json.loads(path.read_text())
    meta, panels, expanded = cross.load(folder)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    draws = [assignments(p, i) for i, p in enumerate(panels)]
    results = {}
    for a, arm in enumerate(cross.ARMS):
        results[arm] = {}
        records = doc["results"][arm]["records"]
        for mode in MODES:
            source = "internal" if mode == "off" else mode
            prepared = []
            errors = []
            for i, (panel, (rows, donors, _)) in enumerate(
                zip(expanded, draws, strict=True)
            ):
                for side in range(2):
                    fold = 2 * (i // 4) + side
                    assert records[source][fold]["test"][i % 4] == i
                    plan = records[source][fold]["plans"]["product"]
                    expected = records[mode][fold]["scores"]["product"][i % 4]
                    out, error = replay(
                        panel, panels[i][1], rows, donors, a, mode, plan, expected
                    )
                    prepared.append(out)
                    errors.append(error)
            arrays = {
                k: torch.stack([s[k] for s in prepared]).reshape(3, 4, 2, -1, 24)
                for k in NAMES
            }
            results[arm][mode] = {**summarize(arrays, main), "error": max(errors)}
            print(arm, mode, file=sys.stderr, flush=True)
    return {
        "run": 5179,
        "registration": REG,
        "source": LOCK,
        "keys": doc["keys"],
        "assignments": [r[2] for r in draws],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder), sort_keys=True, allow_nan=False))
