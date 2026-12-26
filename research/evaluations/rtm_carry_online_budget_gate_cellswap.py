"""R5192. Matched perturbations of the frozen R5191 memory reads."""

import argparse
import json
import sys
from pathlib import Path

import rtm_carry_online_budget_gate_cellfit as model
import rtm_carry_online_budget_gate_linkswap as swap
import torch

REG = "50a579db27e3e2d4edfadc086638e5506ea56f2d"
LOCK = "025afc14c25883e7eff28bce31425e6cfbd4bc8528fb65f2544df0a62d6fce9e"
NAMES = (*swap.NAMES, "middle")
basis = swap.basis
gate = model.study.MaskedPhaseTrust


def middle(panel, i):
    # R5179 groups by columns 1, 4 and sign(5). Change only the eligibility flag.
    common = panel[0].clone()
    common[:, 3] = ((common[:, 2] == 1) & (common[:, 3] == 0)).to(common.dtype)
    return swap.assignments([common], 5192 - 5179 + i)


def shifted(u, v, cuts, donors, phase):
    def code(first, last):
        return gate.index(first if phase == 1 else first * (last - first), cuts)

    base = code(u, v)[None]
    inv = donors[-1].argsort()
    restored = code(u[donors[-1]][inv], v[donors[-1]][inv])[None]
    assert torch.equal(restored, base)
    yield "original", base
    yield "restored", restored
    if phase == 1:
        yield "middle", base[0][donors]
    else:
        yield "pair", base[0][donors]
        for name in ("past", "recent"):
            batch = []
            for p in donors.split(4):
                batch.append(code(u[p], v) if name == "past" else code(u, v[p]))
            yield name, torch.cat(batch)


def projection(panel, rows, z, phase):
    common, _, _, group, b, c = panel
    state = gate.state(common)
    r, k = group.T
    keep = state[r] % 12 // 4 == phase
    r, k = r[keep], k[keep]
    indices = torch.full((len(common) // 2,), -1, dtype=torch.long)
    indices[rows] = torch.arange(len(rows))
    pos = indices[r % len(indices)]
    assert (pos >= 0).all()
    table = z[state[r]]
    values = ((b[keep, None, 1:] - table @ c[keep, 1:, 1:]) * table).sum(-1)
    return pos, k, values, b.new_zeros(24)


def replay(panel, base, draws, a, mode, cuts, z, expected):
    common, _, _, group, b, c = panel
    r, k = group.T
    state = gate.state(common)
    keep = state[r] % 12 // 4 == 0
    w = z[state[r[keep]], 4]
    early = ((b[keep, 1:] - (w[:, None] @ c[keep, 1:, 1:]).squeeze(1)) * w).sum(-1)
    total = b.new_zeros(24).index_add_(0, k[keep], early)
    stages = []
    source = "relationOff" if mode == "off" else mode
    for phase, (rows, donors, _) in enumerate(draws, 1):
        u, v = [
            base[2][a, :, basis.MODES.index(source), idx].transpose(0, 1)
            for idx in base[1][rows].T
        ]
        proj = projection(panel, rows, z, phase)
        stage = {}
        for name, code in shifted(u, v, cuts[phase], donors, phase):
            if source == "relationOff":
                assert (code == 4).all()
                if name not in ("original", "restored"):
                    stage[name] = stage["original"].expand(len(code), -1)
                    continue
            stage[name] = swap.score(code, proj)
        stages.append(stage)
    out = {
        name: total + sum(s.get(name, s["original"]) for s in stages) for name in NAMES
    }
    if source == "relationOff":
        assert all((x == out["original"]).all() for x in out.values())
    assert torch.equal(out["original"], out["restored"])
    error = float((out["original"] - b.new_tensor(expected)).abs().max())
    assert error < 1e-12, error
    return out, error


@torch.no_grad()
def report(folder):
    path = basis.t.path("5191-gate-cellfit.json")
    assert basis.t.sha(path) == LOCK
    doc = json.loads(path.read_text())
    old = model.ray.source("5186-gate-maskfit")
    meta, panels, expanded = swap.cross.load(folder)
    assert doc["keys"] == old["keys"] and doc["registration"] == model.REG
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    draws = [(middle(p, i), swap.assignments(p, i)) for i, p in enumerate(panels)]
    audit = json.loads(basis.t.path("5179-gate-linkswap.json").read_text())
    assert [s[1][2] for s in draws] == audit["assignments"]
    results = {}
    for a, arm in enumerate(swap.cross.ARMS):
        results[arm] = {}
        for mode in swap.MODES:
            raw = []
            errors = []
            for i, panel in enumerate(expanded):
                r = old["results"][arm]["records"]["after"][mode][i // 4]
                entry = doc["results"][arm]["records"][mode][i // 4]
                key = r["certificate"]
                assert entry["certificate"] == key and r["test"][i % 4] == i
                x = model.fit.witness.point(old["certificates"][key]["point"], 24, 9)
                z = model.mix(x, doc["training"][key]["fractions"])
                out, err = replay(
                    panel,
                    panels[i],
                    draws[i],
                    a,
                    mode,
                    x.new_tensor(r["cuts"]),
                    z,
                    entry["scores"][i % 4],
                )
                raw.append(out)
                errors.append(err)
            arrays = {
                k: torch.stack([v[k] for v in raw]).reshape(3, 4, 1, -1, 24)
                for k in NAMES
            }
            results[arm][mode] = {**swap.summarize(arrays, main), "error": max(errors)}
            print(arm, mode, file=sys.stderr, flush=True)
    return {
        "run": 5192,
        "registration": REG,
        "source": LOCK,
        "keys": doc["keys"],
        "assignments": [[e[2] for e in s] for s in draws],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(report(parser.parse_args().folder), sort_keys=True, allow_nan=False)
    )
