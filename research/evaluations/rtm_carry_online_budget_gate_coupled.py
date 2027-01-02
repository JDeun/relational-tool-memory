"""R5161. Couple strong and weak confidence cells while preserving inference cost."""

import json

import rtm_carry_online_budget_gate_confidence as confidence
import torch

REG = "f9b71906878bdeea27c92b808b5e47801a2290d6"
LOCK = "f90580a6e35a3021e442bd12aba07b238f36ec2753fed739d8e36c16cd98b62c"
COEF = 1e-8


def penalty(logits):
    assert logits.shape == (24, 9, 6)
    return COEF * (logits[:12] - logits[12:]).square().sum()


def verify():
    x = torch.arange(648, dtype=torch.float64).reshape(12, 9, 6).cos()
    y = x.repeat(2, 1, 1).requires_grad_()
    p = penalty(y)
    assert p.item() == 0 and torch.autograd.grad(p, y)[0].count_nonzero() == 0
    y = torch.cat((x, -x)).requires_grad_()
    g = torch.autograd.grad(penalty(y), y)[0]
    assert torch.equal(g, 4 * COEF * y)
    assert torch.allclose(penalty(y), 4 * COEF * (x * x).sum(), rtol=1e-14, atol=0)


def improved(cur, old):
    tol = confidence.fit.previous.TOL
    return (
        cur["averages"]["internal"] > old["averages"]["internal"] + tol
        and cur["worst"]["internal"] < old["worst"]["internal"] - tol
    )


def report():
    verify()
    path = confidence.basis.t.path("5159-gate-confidence.json")
    assert confidence.basis.t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    original, results = confidence.evaluate(penalty)
    assert original["keys"] == ref["keys"]
    for name, cur in results.items():
        old = ref["results"][name]
        for mode in confidence.basis.MODES[:6]:
            for left, right in zip(
                cur["weights"][mode], old["weights"][mode], strict=True
            ):
                assert all(left[k] == right[k] for k in ("train", "held", "cuts"))
                assert left["trace"][0] == right["trace"][0]
        assert cur["checked"] == 72 and max(cur["checks"]) < 1e-12
        cur["improved"] = {
            "5159": improved(cur, old),
            "5156": improved(cur, original["results"][name]),
        }
    return {
        "run": 5161,
        "registration": REG,
        "source": LOCK,
        "coefficient": COEF,
        "keys": ref["keys"],
        "controls": confidence.fit.previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
