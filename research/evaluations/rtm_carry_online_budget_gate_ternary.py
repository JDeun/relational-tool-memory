"""R5155. Calibrate a weak band using only the two non-evaluation archives."""

import json
import sys

import rtm_carry_online_budget_gate_basis as basis
import torch

from research.runtime.rtm_ternary_phase_trust import TernaryPhaseTrust as Gate

REG = "5615427ed2c49c3618e5e25c8df4f5cfc58619eb"
LOCK = "60b271975055944916d5f9b0ab08669444dde90f2131225a586d8b1b159eaf3c"
MODES = ("internal", "direct", "relationOff", "untied")


def load():
    path = basis.t.path("5154-gate-jointsign.json")
    assert basis.t.sha(path) == LOCK
    ref = basis.load()
    return ref, [basis.read(i, ref) for i in range(12)]


def signals(panels, a, mode):
    m = basis.MODES.index(mode) if mode in basis.MODES[:6] else 0
    records = []
    for common, idx, read, *_ in panels:
        first, current = [read[a, :, m, j].transpose(0, 1) for j in idx.T]
        state = Gate.state(common)
        signal = Gate.signal(common[:, None], first, current)
        if mode == "initial":
            signal = first
        if mode == "current":
            signal = current
        assert (state // 4 == common[:, 2] + common[:, 3]).all()
        assert signal.shape == (len(state), 5, 2)
        records.append((state, signal))
    return records


def calibrate(reads, hold):
    assert len(reads) == 12 and 0 <= hold < 3
    parts = []
    for phase in range(3):
        values = torch.cat(
            [
                v[s // 4 == phase].abs()
                for n, (s, v) in enumerate(reads)
                if n // 4 != hold
            ]
        )
        n = len(values)
        k = (n + 2) // 3
        quantile = values.kthvalue(k, dim=0).values
        assert ((values <= quantile).sum(0) >= k).all() and (
            (values < quantile).sum(0) < k
        ).all()
        parts.append(quantile)
    return torch.stack(parts)


def observations(panel, info, thresholds):
    state, signal = info
    idx = Gate.index(signal, thresholds[state // 4])
    q = torch.nn.functional.one_hot(idx, 9).to(signal.dtype)
    assert (idx[(signal == 0).all(-1)] == 4).all()
    group, b, c = panel[3:]
    return state, q, group, b[:, 1:], c[:, 1:, 1:]


def compress(item, states=12):
    state, q, group, b, c = item
    r, key = group.T
    size = states * 9
    pos = (key * states + state[r]) * 9
    codes = q.argmax(-1)[r]
    linear = b.new_zeros(24 * size, 5)
    square = c.new_zeros(24 * size, 5, 5)
    for col in codes.T:
        linear.index_add_(0, pos + col, b)
        square.index_add_(0, pos + col, c)
    return linear.reshape(24, size, 5) / 5, square.reshape(24, size, 5, 5) / 5


def report():
    import rtm_carry_online_budget_gate_capacity as capacity
    import rtm_carry_online_budget_gate_witness as witness

    meta, panels = load()
    assert meta["series"][1] == 4920
    target = witness.targets(panels[4:8], meta["keys"])
    results = {}
    for a, arm in enumerate(basis.ARMS):
        for mode in MODES:
            name = f"{arm}/{mode}"
            reads = signals(panels, a, mode)
            cuts = calibrate(reads, 1)
            parts = [observations(panels[i], reads[i], cuts) for i in range(4, 8)]
            pair = [
                torch.stack(v).mean(0).numpy()
                for v in zip(*map(compress, parts), strict=True)
            ]
            result = capacity.solve(*pair, target.numpy(), iterations=128)
            result["thresholds"] = cuts.tolist()
            if result["status"] != "unresolved":
                result["check"] = witness.verify(result, parts, target)
                assert result["check"]["error"] < 1e-12
            print(
                name,
                result["status"],
                len(result["traceMicro"]),
                file=sys.stderr,
                flush=True,
            )
            results[name] = result
    modes = {k.split("/")[1] for k, v in results.items() if v["status"] == "feasible"}
    return {
        "run": 5155,
        "registration": REG,
        "source": LOCK,
        "archive": basis.LOCK,
        "keys": meta["keys"],
        "results": results,
        "scipy": capacity.scipy.__version__,
        "train": "internal" in modes and bool(modes & {"untied", "direct"}),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
