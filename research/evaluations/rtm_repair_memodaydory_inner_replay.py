"""End-to-end deterministic arithmetic check on reduced, random Dory weights."""

import json

import torch
from test_repair_memodaydory_inner import Edited, Explicit, fixture

REG = "772ba884fc9f3ee11fa95459f24783137867936a"


def report():
    rows = []
    for dtype, tolerance in ((torch.float32, 5e-5), (torch.float64, 1e-9)):
        cfg, weights, tokens, marks, edit = fixture(dtype)
        for loops in (1, 2):
            for chunk in (1, 2, 4):
                compact = Edited(cfg, weights, chunk=chunk)
                matrix = Explicit(cfg, weights, chunk=chunk)
                old = compact.read(tokens, marks, loops)
                moved = compact.read(tokens, marks, loops, edit)
                reference = matrix.read(tokens, marks, loops, edit)
                restored = compact.read(tokens, marks, loops)
                diff = (moved - reference).abs().max().item()
                effect = (moved - old).abs().max().item()
                before = torch.arange(tokens.shape[1])[None, :] < edit.when[:, None]
                if (
                    matrix.calls != 1
                    or not (0 <= diff <= tolerance)
                    or not (effect > 0)
                    or not torch.equal(moved[before], old[before])
                    or not torch.equal(old, restored)
                ):
                    raise ArithmeticError("Causality, restoration or precision failed")
                rows.append(
                    {
                        "dtype": str(dtype),
                        "loops": loops,
                        "chunk": chunk,
                        "maxStateError": diff,
                        "maxStateChange": effect,
                        "beforeEqual": True,
                        "restored": True,
                        "writes": matrix.calls,
                    }
                )
    return {
        "registration": REG,
        "torch": str(torch.__version__),
        "toyOnly": True,
        "weightsSeed": 5823,
        "writeSeed": 731,
        "cases": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, sort_keys=True))
