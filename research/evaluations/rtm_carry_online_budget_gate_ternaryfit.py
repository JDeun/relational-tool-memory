"""R5156. Train and test a weak-signal trust table across whole held-out archives."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_gate_phasefit as previous
import rtm_carry_online_budget_gate_ternary as ternary
import torch

basis = ternary.basis
LOCK = "eee9c0d4e6156bf101f7dfcb84d90a778c719de9416f32704b6fa6afd7a49d68"
PREV = "d4194bb5c2bacb51a953c3bc17f71870be341941972a4adf1de3812629d083e3"


def score(b, c, logits):
    z = logits.softmax(-1)[..., 1:].reshape(-1, 5)
    return ((b - (c @ z[..., None]).squeeze(-1)) * z).sum((-2, -1))


def check(panel, info, thresholds, a, mode, compressed, logits, gate_type=ternary.Gate):
    # Use the runtime API for each seed, independent of the shortcut table index.
    common, idx, read, group, b, c = panel
    r, k = group.T
    m = basis.MODES.index(mode)
    gate = gate_type(thresholds[:, 0])
    with torch.no_grad():
        gate.logits.copy_(logits)
    dist = []
    for j in range(5):
        gate.thresholds.copy_(thresholds[:, j])
        first, current = [read[a, j, m, ix] for ix in idx.T]
        dist.append(gate.probabilities(common, first, current))
    prob = torch.stack(dist, dim=1)
    state, signal = info
    direct = gate.logits.softmax(-1)[
        gate_type.state(common)[:, None],
        ternary.Gate.index(signal, thresholds[state // 4]),
    ]
    assert torch.equal(prob, direct)
    actual = -basis.archive.fit.losses(prob[r, :, 1:], b[:, 1:], c[:, 1:, 1:])
    raw = b.new_zeros(24).index_add_(0, k, actual)
    compact = score(*compressed, gate.logits)
    w = b.new_tensor(range(1, 25)) / 24
    g, h = [torch.autograd.grad(v @ w, gate.logits)[0] for v in (raw, compact)]
    errors = [
        float((raw.detach() - compact.detach()).abs().max()),
        float((g - h).abs().max()),
    ]
    assert max(errors) < 1e-12
    return errors


def fit(data, main, gate_type=ternary.Gate, penalty=None):
    assert len(data) == 8
    b, c = [
        torch.stack(v).reshape(2, 4, *v[0].shape).mean(1).flatten(0, 1)
        for v in zip(*data, strict=True)
    ]
    gate = gate_type(b.new_zeros(3, 2))
    init = gate.logits.detach().clone()
    opt = torch.optim.Adam(gate.parameters(), lr=0.05)
    trace = []
    for j in range(120):
        opt.zero_grad(set_to_none=True)
        error = -score(b, c, gate.logits)
        obj = basis.archive.conditional.robust.objective(error, main.repeat(2))
        loss = obj + 1e-8 * (gate.logits - init).square().sum()
        if penalty is not None:
            loss = loss + penalty(gate.logits)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(gate.logits.grad).all()
        if j in (0, 39, 79, 119):
            trace.append(float(loss.detach()))
        opt.step()
    return gate.logits.detach().clone(), trace


def evaluate(
    panels,
    a,
    arm,
    main,
    prev,
    frozen,
    gate_type=ternary.Gate,
    penalty=None,
    unsplit=None,
    trainer=None,
):
    def compress(panel, info, cuts):
        _, q, group, b, c = ternary.observations(panel, info, cuts)
        return ternary.compress(
            (gate_type.state(panel[0]), q, group, b, c), gate_type.state_count
        )

    raw = {}
    weights = {}
    checks = []
    for mode in basis.MODES:
        reuse = mode in ("off", "initial", "current")
        original = ternary.signals(
            panels if unsplit is None else unsplit,
            a,
            "relationOff" if mode == "off" else mode,
        )
        # Both elapsed-time buckets share the same original read and calibration.
        reads = (
            original
            if unsplit is None
            else [
                (state.repeat(2), signal.repeat(2, 1, 1)) for state, signal in original
            ]
        )
        values = []
        weights[mode] = []
        for h in range(3):
            train = [i for i in range(12) if i // 4 != h]
            held = list(range(4 * h, 4 * h + 4))
            if reuse:
                original = weights["internal"][h]
                logits, cuts = [
                    torch.tensor(original[k], dtype=torch.float64)
                    for k in ("logits", "cuts")
                ]
                weights[mode].append({"held": held, "reuse": "internal"})
            else:
                cuts = ternary.calibrate(original, h)
                if h == 1 and mode in ternary.MODES:
                    assert (
                        cuts.tolist()
                        == frozen["results"][f"{arm}/{mode}"]["thresholds"]
                    )
                train_data = [compress(panels[i], reads[i], cuts) for i in train]
                if trainer is None:
                    logits, trace = fit(train_data, main, gate_type, penalty)
                else:
                    logits, trace = trainer(
                        train_data, main, gate_type, penalty, mode, train
                    )
                weights[mode].append(
                    {
                        "train": train,
                        "held": held,
                        "logits": logits.tolist(),
                        "trace": trace,
                        "cuts": cuts.tolist(),
                    }
                )
            for n in held:
                pair = compress(panels[n], reads[n], cuts)
                if not reuse:
                    checks.append(
                        check(
                            panels[n], reads[n], cuts, a, mode, pair, logits, gate_type
                        )
                    )
                values.append(score(*pair, logits).numpy())
        raw[mode] = np.stack(values)
        print(arm, mode, file=sys.stderr, flush=True)
    ref = prev["results"][arm]["panels"]
    for mode in ("fixed", "odds"):
        raw[mode] = np.array(ref[mode])
    raw["previous"] = np.array(ref["internal"])
    return {
        **previous.summarize(raw, np.tile(main.numpy(), 3)),
        "weights": weights,
        "panels": {k: v.tolist() for k, v in raw.items()},
        "checks": np.max(checks, axis=0).tolist(),
        "checked": len(checks),
    }


def report():
    path = basis.t.path("5155-gate-ternary.json")
    old = basis.t.path("5146-gate-phasefit.json")
    assert basis.t.sha(path) == LOCK and basis.t.sha(old) == PREV
    frozen, prev = [json.loads(p.read_text()) for p in (path, old)]
    assert frozen["train"] and frozen["registration"] == ternary.REG
    meta, panels = ternary.load()
    assert prev["keys"] == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {
        arm: evaluate(panels, a, arm, main, prev, frozen)
        for a, arm in enumerate(basis.ARMS)
    }
    for mode in ("direct", "relationOff", "mlp", "untied", "fixed", "odds"):
        np.testing.assert_array_equal(
            results["Qwen4388"]["panels"][mode], results["Gemma4388"]["panels"][mode]
        )
    return {
        "run": 5156,
        "registration": ternary.REG,
        "source": LOCK,
        "previous": PREV,
        "keys": prev["keys"],
        "controls": previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
