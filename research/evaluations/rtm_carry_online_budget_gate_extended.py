"""R5153. Extend the one unresolved R5152 calculation without changing its gates."""

import json

import rtm_carry_online_budget_gate_agreement as prior
import torch

REG = "1349ed1535c93df86d5598e01b02e330aa323633"
LOCK = "24d28496de09248c51819da385b226eab8fc2d568d8c480160f104f4183d4923"
basis = prior.basis
witness = prior.witness


def inputs():
    path = basis.t.path("5152-gate-agreement.json")
    assert basis.t.sha(path) == LOCK
    meta = basis.load()
    assert meta["series"][1] == 4920
    panels = [basis.read(i, meta) for i in range(4, 8)]
    return panels, witness.targets(panels, meta["keys"]), json.loads(path.read_text())


def report():
    panels, target, old = inputs()
    name = "Qwen4476/untied"
    assert [k for k, v in old["results"].items() if v["status"] == "unresolved"] == [
        name
    ]
    before = old["results"][name]
    parts = witness.observations(
        panels, basis.ARMS.index("Qwen4476"), "untied", split=True
    )
    b, c, error = prior.partition(parts)
    result = prior.capacity.solve(b, c, target.numpy(), iterations=192)
    assert (
        len(before["traceMicro"]) == 64
        and before["traceMicro"] == result["traceMicro"][:64]
    )
    if result["status"] != "unresolved":
        result["check"] = witness.verify(result, parts, target, n=24)
        assert result["check"]["error"] < 1e-12
    return {
        "run": 5153,
        "registration": REG,
        "source": LOCK,
        "name": name,
        "result": result,
        "partitionError": error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
