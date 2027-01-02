"""R5164. Intervene on the elapsed bit without changing observations or weights."""

import argparse
import json
import sys
from pathlib import Path

import rtm_carry_online_budget_gate_clockfit as clockfit
import torch

REG = "15c9e0fd16035dcd15112ba47ba52b8c2592698b"
LOCK = "4ae8edb6625744109bdb2699cd200c171442d6c8967f55919422ead0ef1f39a6"
basis = clockfit.basis
GATE = clockfit.ElapsedPhaseTrust
MODES = ("internal", "off", "direct", "untied")
SCENARIOS = {
    "actual": (0, 1),
    "swap": (1, 0),
    "alwaysEarly": (0, 0),
    "alwaysLate": (1, 1),
}


def table(panel, split, a, mode, w):
    common, ix, read, group, _, _ = panel
    r, k = group.T
    b, c = split
    m = basis.MODES.index("relationOff" if mode == "off" else mode)
    cuts = torch.tensor(w["cuts"], dtype=common.dtype)
    gate = GATE(cuts[:, 0])
    gate.logits.copy_(torch.tensor(w["logits"], dtype=common.dtype))
    scores = []
    for age in (0, 2):
        x = torch.cat((common, common.new_full((len(common), 1), age)), 1)
        assert torch.equal(x[:, :7], common)
        prob = []
        for j in range(5):
            gate.thresholds.copy_(cuts[:, j])
            start, last = [read[a, j, m, id_] for id_ in ix.T]
            prob.append(gate.probabilities(x, start, last)[r, 1:])
        z = torch.stack(prob, 1)
        values = []
        for t in (0, 1):
            gain = -basis.archive.fit.losses(z, b[t, :, 1:], c[t, :, 1:, 1:])
            values.append(gain.new_zeros(24).index_add_(0, k, gain))
        scores.append(torch.stack(values, -1))
    # Index by the supplied age, then condition and actual age.
    return torch.stack(scores)


def stats(t, main, idx):
    g = t.sum(-1)
    return {
        "mean": float(g[main].mean()),
        "worst": max(0.0, float(-g[~main].min())),
        "losses": int((g[~main] < -1e-14).sum()),
        "age": t[main].mean(0).tolist(),
        "fault": t[idx].tolist(),
        "rows": t.tolist(),
    }


@torch.no_grad()
def report(folder):
    source = basis.t.path("5163-gate-clockfit.json")
    audit = basis.t.path("5162-gate-elapsed.json")
    assert basis.t.sha(source) == LOCK
    ref = json.loads(source.read_text())
    assert basis.t.sha(audit) == ref["source"] == clockfit.LOCK
    checks = json.loads(audit.read_text())["checks"]
    meta, panels = clockfit.fit.ternary.load()
    parts = [clockfit.elapsed.load(folder, checks, i) for i in range(12)]
    keys = ref["keys"]
    assert keys == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    main = torch.tensor([k.endswith("/all") for k in keys])
    idx = keys.index(clockfit.elapsed.timing.FAULT)
    results = {}
    for a, arm in enumerate(basis.ARMS):
        rec = ref["results"][arm]
        errors = []
        modes = {}
        for mode in MODES:
            source = "internal" if mode == "off" else mode
            partscores = []
            for i, panel in enumerate(panels):
                w = rec["weights"][source][i // 4]
                assert i in w["held"] and i not in w["train"]
                partscores.append(table(panel, parts[i], a, mode, w))
            cells = torch.stack(partscores)
            outcomes = {}
            for name, (early, late) in SCENARIOS.items():
                raw = torch.stack((cells[:, early, :, 0], cells[:, late, :, 1]), -1)
                t = raw.reshape(3, 4, 24, 2).mean(1).reshape(72, 2)
                if name == "actual":
                    for field, v in (("panels", raw), ("means", t)):
                        old = torch.tensor(rec[field][mode], dtype=v.dtype)
                        errors.append(float((old - v.sum(-1)).abs().max()))
                outcomes[name] = stats(t, main, idx)
            modes[mode] = outcomes
        assert max(errors) < 1e-12
        m = modes["internal"]
        a0 = m["actual"]
        swap = m["swap"]
        benefit = [
            x - y for x, y in zip(a0["age"], modes["off"]["actual"]["age"], strict=True)
        ]
        results[arm] = {
            "modes": modes,
            "error": max(errors),
            "clockHelps": a0["mean"] > swap["mean"] + 1e-14
            and a0["worst"] < swap["worst"] - 1e-14,
            "gainVsOff": benefit,
            "helpsBoth": min(benefit) > 1e-14,
        }
        print(arm, results[arm]["clockHelps"], benefit, file=sys.stderr, flush=True)
    return {
        "run": 5164,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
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
