"""R5146. Leave a complete trial out when learning the phase trust adapter."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_carry_online_budget_gate_basis as basis
import torch
from rtm_phase_trust import PhaseTrustGate

LOCK = "790d0ecfca1239e27868763767147a9675c0e3eeb3a6428eba6792d3ae5f2722"
TOL = 1e-14
CONTROLS = (
    "direct",
    "relationOff",
    "off",
    "linearized",
    "mlp",
    "untied",
    "odds",
    "fixed",
)


def cached(folder, ref, arm, mode):
    label = f"{arm}_{mode}"
    items = []
    for i, panel in enumerate(ref["panels"]):
        assert i == panel["panel"]
        with np.load(folder / f"panel{i}.npz") as z:
            pair = [torch.from_numpy(z[f"{label}_{h}"]) for h in range(2)]
        assert [basis.digest(x) for x in pair] == panel["digests"][label]
        items.append(pair)
    return [torch.stack(parts) for parts in zip(*items, strict=True)]


def fit(pair, train, main):
    assert len(train) == 8
    b, c = [x[train].reshape(2, 4, *x.shape[1:]).mean(1).flatten(0, 1) for x in pair]
    gate = PhaseTrustGate()
    init = gate.logits.detach().clone()
    opt = torch.optim.Adam(gate.parameters(), lr=0.05)
    trace = []
    for j in range(120):
        opt.zero_grad(set_to_none=True)
        error = -basis.score(b, c, gate.logits.softmax(-1))
        obj = basis.archive.conditional.robust.objective(error, main.repeat(2))
        loss = obj + 1e-8 * (gate.logits - init).square().sum()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(gate.logits.grad).all()
        if j in (0, 39, 79, 119):
            trace.append(float(loss.detach()))
        opt.step()
    return gate.logits.detach().clone(), trace


def summarize(scores, mask):
    v = {k: x.reshape(3, 4, 24).mean(1).ravel() for k, x in scores.items()}
    target = v["internal"]
    wins = {k: int((target[mask] > x[mask] + TOL).sum()) for k, x in v.items()}
    losses = {k: int((x[~mask] < -TOL).sum()) for k, x in v.items()}
    worst = {k: float(max(0, -x[~mask].min())) for k, x in v.items()}
    assert mask.sum() == 12 and (~mask).sum() == 60
    return {
        "averages": {k: float(x[mask].mean()) for k, x in v.items()},
        "means": {k: x.tolist() for k, x in v.items()},
        "wins": wins,
        "losses": losses,
        "worst": worst,
        "pass": all(wins[k] == 12 for k in CONTROLS) and losses["internal"] == 0,
    }


def report(folder):
    manifest = basis.t.path("5145-gate-basis.json")
    assert basis.t.sha(manifest) == LOCK
    ref = json.loads(manifest.read_text())
    assert ref["source"] == basis.LOCK and ref["registration"] == basis.REG
    main = torch.tensor([k.endswith("/all") for k in ref["keys"]])
    assert list(basis.MODES) == ref["methods"]
    results = {}
    for arm in basis.ARMS:
        raw = {}
        projection = {}
        weights = {}
        for mode in basis.MODES:
            b, c = cached(folder, ref, arm, mode)
            if mode in ("internal", "relationOff"):
                for action, j in (("fixed", 4), ("odds", 5)):
                    select = torch.zeros((12, 5, 6), dtype=b.dtype)
                    select[..., j] = 1
                    fixed = basis.score(b, c, select).numpy()
                    # A fixed action needs no model read. Check the signal-dependent
                    # summation, then take the shared, zero-signal representation.
                    if mode == "relationOff":
                        projection[action] = float(abs(fixed - raw[action]).max())
                        assert projection[action] < TOL
                    raw[action] = fixed
            values = []
            weights[mode] = []
            for held in range(3):
                test = [i for i in range(12) if i // 4 == held]
                train = [i for i in range(12) if i // 4 != held]
                assert not set(test) & set(train) and len(test) == 4
                if mode in ("off", "initial", "current"):
                    w = torch.tensor(weights["internal"][held]["logits"], dtype=b.dtype)
                    weights[mode].append({"held": test, "reuse": "internal"})
                else:
                    w, trace = fit((b, c), train, main)
                    weights[mode].append(
                        {
                            "held": test,
                            "train": train,
                            "trace": trace,
                            "logits": w.tolist(),
                        }
                    )
                values.append(basis.score(b[test], c[test], w.softmax(-1)).numpy())
            raw[mode] = np.concatenate(values)
            assert raw[mode].shape == (12, 24) and np.isfinite(raw[mode]).all()
            print(arm, mode, file=sys.stderr, flush=True)
        results[arm] = {
            "fixedProjectionError": projection,
            "weights": weights,
            "panels": {k: v.tolist() for k, v in raw.items()},
            **summarize(raw, np.tile(main.numpy(), 3)),
        }
    for method in ("direct", "mlp", "untied", "relationOff", "fixed", "odds"):
        np.testing.assert_array_equal(
            results["Qwen4388"]["panels"][method],
            results["Gemma4388"]["panels"][method],
        )
    return {
        "run": 5146,
        "source": LOCK,
        "registration": basis.REG,
        "controls": CONTROLS,
        "keys": [f"R{n}/{k}" for n in ref["series"] for k in ref["keys"]],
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
        folder = args.cache or Path(work)
        if args.cache is None:
            basis.report(folder)
        print(json.dumps(report(folder), sort_keys=True, indent=2, allow_nan=False))
