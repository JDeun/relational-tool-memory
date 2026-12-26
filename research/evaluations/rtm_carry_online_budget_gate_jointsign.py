"""R5154. Test whether joint signs make the R4920 action constraints feasible."""

import json
import sys
from unittest.mock import patch

import rtm_carry_online_budget_gate_extended as prior
import torch

from research.runtime.rtm_joint_phase_trust import JointPhaseTrust, SignPhaseTrust

basis, witness, capacity = prior.basis, prior.witness, prior.prior.capacity
TYPES = {"soft": JointPhaseTrust, "sign": SignPhaseTrust}
MODES = ("internal", "direct", "relationOff", "untied")


def report():
    panels, target, old = prior.inputs()
    results = {}
    for label, kind in TYPES.items():
        with patch.object(basis, "PhaseTrustGate", kind):
            for a, arm in enumerate(basis.ARMS):
                for mode in MODES:
                    name = f"{label}/{arm}/{mode}"
                    parts = witness.observations(panels, a, mode)
                    pairs = []
                    for state, q, group, b, c in parts:
                        assert q.shape[1:] == (5, 5) and q.min() >= 0
                        assert (q.sum(-1) - 1).abs().max() < 1e-14
                        if mode == "relationOff":
                            assert (q[..., 0] == 1).all()
                        pairs.append(basis.compress(state, q, group, b, c))
                    coef = [
                        torch.stack(xs).mean(0).numpy()
                        for xs in zip(*pairs, strict=True)
                    ]
                    result = capacity.solve(*coef, target.numpy())
                    if result["status"] != "unresolved":
                        result["check"] = witness.verify(result, parts, target)
                        assert result["check"]["error"] < 1e-12
                    results[name] = result
                    print(
                        name,
                        result["status"],
                        len(result["traceMicro"]),
                        file=sys.stderr,
                        flush=True,
                    )
    assert len(results) == 24
    return {
        "run": 5154,
        "registration": prior.REG,
        "source": prior.LOCK,
        "keys": old["keys"],
        "scipy": capacity.scipy.__version__,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
