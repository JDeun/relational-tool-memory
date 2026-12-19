"""R5149. Jointly train a direct trust path and one matched secondary path."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_carry_online_budget_gate_combined as joint
import torch

basis = joint.basis
LOCK = "c2c45c43260cd00171b8d67159e89d6aa034f6a6f2d1b38a24bb80a02e3121e7"
SINGLE = "d4194bb5c2bacb51a953c3bc17f71870be341941972a4adf1de3812629d083e3"
CONTROLS = (*joint.MODES[1:], "off", "singleInternal", "singleUntied", "fixed", "odds")


def load(folder, ref, arm, mode):
    arrays = []
    for n in range(12):
        filename = joint.filename(n, arm, mode)
        with np.load(folder / filename) as z:
            pair = tuple(torch.from_numpy(z[k]) for k in ("b", "c"))
        assert [basis.digest(x) for x in pair] == ref["files"][filename]["digests"]
        arrays.append(pair)
    return [
        torch.stack(v).reshape(3, 4, *v[0].shape) for v in zip(*arrays, strict=True)
    ]


def learn(data, train, main):
    assert len(train) == 2
    b, c = [x[train].flatten(0, 1) for x in data]
    gate = joint.PairedPhaseTrust()
    initial = [x.detach().clone() for x in gate.parameters()]
    opt = torch.optim.Adam(gate.parameters(), lr=0.05, eps=5e-9)
    trace = []
    for step in range(120):
        opt.zero_grad(set_to_none=True)
        error = -joint.score(b, c, gate)
        obj = basis.archive.conditional.robust.objective(error, main.repeat(2))
        penalty = sum(
            (w - x).square().sum()
            for w, x in zip(gate.parameters(), initial, strict=True)
        )
        loss = obj + 5e-9 * penalty
        loss.backward()
        assert torch.isfinite(loss) and all(
            torch.isfinite(p.grad).all() for p in gate.parameters()
        )
        if step in (0, 39, 79, 119):
            trace.append(float(loss.detach()))
        opt.step()
    gate.requires_grad_(False)
    return gate, trace


def evaluate(arm, ref, folder, old, main):
    baseline = old["results"][arm]["panels"]
    raw = {
        k: np.array(baseline[v])
        for k, v in (
            ("fixed", "fixed"),
            ("odds", "odds"),
            ("singleUntied", "untied"),
            ("singleInternal", "internal"),
        )
    }
    weights = {}
    trained = []
    for mode in (*joint.MODES, "off"):
        b, c = load(folder, ref, arm, "relationOff" if mode == "off" else mode)
        aggregated = [b.mean(1), c.mean(1)]
        scores = []
        weights[mode] = []
        for h in range(3):
            train = [j for j in range(3) if j != h]
            if mode == "off":
                gate = trained[h]
                weights[mode].append({"held": h, "reuse": "internal"})
            else:
                gate, trace = learn(aggregated, train, main)
                if mode == "internal":
                    trained.append(gate)
                weights[mode].append(
                    {
                        "held": h,
                        "train": train,
                        "trace": trace,
                        "state": {k: v.tolist() for k, v in gate.state_dict().items()},
                    }
                )
            scores.append(joint.score(b[h], c[h], gate).numpy())
        raw[mode] = np.concatenate(scores)
        assert raw[mode].shape == (12, 24) and np.isfinite(raw[mode]).all()
        print(arm, mode, file=sys.stderr, flush=True)
    error = float(abs(raw["direct"] - baseline["direct"]).max())
    assert error < 1e-12
    result = joint.single.summarize(raw, np.tile(main.numpy(), 3))
    result["pass"] = result["losses"]["internal"] == 0 and all(
        result["wins"][k] == 12 for k in CONTROLS
    )
    return {
        **result,
        "weights": weights,
        "panels": {k: v.tolist() for k, v in raw.items()},
        "duplicateError": error,
    }


def report(folder):
    path = basis.t.path("5148-gate-combined.json")
    prev = basis.t.path("5146-gate-phasefit.json")
    assert basis.t.sha(path) == LOCK and basis.t.sha(prev) == SINGLE
    ref, old = [json.loads(p.read_text()) for p in (path, prev)]
    assert ref["source"] == basis.LOCK and ref["registration"] == joint.REG
    assert old["keys"] == [f"R{i}/{k}" for i in ref["series"] for k in ref["keys"]]
    main = torch.tensor([k.endswith("/all") for k in ref["keys"]])
    results = {arm: evaluate(arm, ref, folder, old, main) for arm in basis.ARMS}
    return {
        "run": 5149,
        "source": LOCK,
        "single": SINGLE,
        "registration": joint.REG,
        "keys": old["keys"],
        "controls": CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    with TemporaryDirectory() as work:
        if args.cache is None:
            joint.report(Path(work))
        print(
            json.dumps(
                report(args.cache or Path(work)),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
        )
