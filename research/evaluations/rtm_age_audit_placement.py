"""R1543. Swap only the physical targets of the two writes."""

import argparse
from pathlib import Path

import rtm_age_audit_write as w
import torch

PATH = w.seal.root / "rtm-autoresearch-1543-placement.json.gz"
ORIGINAL = "2d3628cddf05a5b3667be39b50d8f4f2c10e07c2f6f6bf157d8c9433ce8e06b4"


class Exchanged(w.query.Query):
    def offset(self, q, m):
        # Both the replay and full-model hook use this offset. Autograd
        # differentiates with respect to the original logical write order.
        return super().offset(q, m.flip(1))


def run(path):
    assert w.seal.sha(w.PATH) == ORIGINAL
    previous = w.data.b.fresh.read(w.PATH)
    result = w.run(path, network=Exchanged)
    for k in ("source", "training", "targetDigest", "order", "revision", "model"):
        assert result[k] == previous[k]
    for k in w.DIRECT:
        for key in ("matrix", "trace"):
            assert result["weights"][k][key] == previous["weights"][k][key]
        assert result["predictions"][k] == previous["predictions"][k]
    return result | {"run": 1543, "parent": ORIGINAL, "slots": [7, 3]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(parser.parse_args().checkpoint)
    w.data.b.fresh.write(PATH, doc)
    assert doc == w.data.b.fresh.read(PATH)
    print(w.seal.sha(PATH))
