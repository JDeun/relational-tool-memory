"""R5158. Can a fixed sum/difference basis resolve the shared-table conflict?"""

import json
import math
import sys

import numpy as np
import rtm_carry_online_budget_gate_pooled as pooled
import torch

REG = "900ffb3702bc7786d33a742a6a54495afb53872d"
LOCK = "458078e78defd37b5c52d52aeea9f448f57b1846623b2c428ecc81144e5ca659"
ternary = pooled.ternary
basis = pooled.basis


def transform(signal):
    a, b = signal.unbind(-1)
    return torch.stack((a + b, a - b), -1) / math.sqrt(2)


def rotate(reads):
    result = []
    for state, x in reads:
        y = transform(x)
        torch.testing.assert_close(transform(y), x, rtol=0, atol=1e-14)
        result.append((state, y))
    return result


def unique(a, mode):
    if mode == "relationOff" or (a == 1 and mode != "internal"):
        return 0
    return a


def report():
    path = basis.t.path("5157-gate-pooled.json")
    assert basis.t.sha(path) == LOCK
    prev = json.loads(path.read_text())
    meta, panels = ternary.load()
    target = torch.cat(
        [pooled.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    )
    results = {}
    for a, arm in enumerate(basis.ARMS):
        for mode in ternary.MODES:
            name = f"{arm}/{mode}"
            reads = ternary.signals(panels, a, mode)
            source = unique(a, mode)
            if source != a:
                ref = ternary.signals(panels, source, mode)
                for r, s in zip(reads, ref, strict=True):
                    assert all(torch.equal(u, v) for u, v in zip(r, s, strict=True))
                results[name] = {"sameAs": f"{basis.ARMS[source]}/{mode}"}
                continue
            rotated = rotate(reads)
            cuts = pooled.calibration(rotated)
            groups = []
            pairs = []
            for j in (0, 4, 8):
                parts = [
                    ternary.observations(panels[i], rotated[i], cuts)
                    for i in range(j, j + 4)
                ]
                groups.append(parts)
                pairs.append(
                    [
                        torch.stack(t).mean(0).numpy()
                        for t in zip(*map(ternary.compress, parts), strict=True)
                    ]
                )
            data = [np.concatenate(v) for v in zip(*pairs, strict=True)]
            test = pooled.capacity.solve(*data, target.numpy(), iterations=128)
            if test["status"] != "unresolved":
                test["rowError"] = pooled.verify(test, groups, target)
                assert test["rowError"] < 1e-12
            old = prev["results"][name]["tests"]["pooled"]["status"]
            results[name] = {"before": old, "thresholds": cuts.tolist(), "test": test}
            print(
                name,
                old,
                test["status"],
                len(test["traceMicro"]),
                file=sys.stderr,
                flush=True,
            )
    assert sum("test" in x for x in results.values()) == 8
    return {
        "run": 5158,
        "registration": REG,
        "source": LOCK,
        "scipy": pooled.capacity.scipy.__version__,
        "keys": prev["keys"],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
