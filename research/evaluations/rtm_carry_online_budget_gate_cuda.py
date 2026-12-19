"""R5187. Run the frozen masked trust layer on GB10 without targets or loss arrays."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from research.runtime.rtm_masked_phase_trust import MaskedPhaseTrust

REG = "9b281988ecd05fe528782ed800bc9543174c8708"
PRECISIONS = ("fp64", "fp32", "bf16", "storedBF16", "combinedBF16")
MODES = ("internal", "direct", "off")


def digest(data):
    h = hashlib.sha256()
    for k in sorted(data):
        x = np.asarray(data[k])
        h.update(str((k, x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def rounded(x):
    return x.bfloat16().double()


class Combined(MaskedPhaseTrust):
    def signal(self, common, initial, current):
        return rounded(super().signal(common, initial, current))


def select(kind, common, u, v, cuts, logits):
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(kind, torch.float64)
    layer = Combined if kind == "combinedBF16" else MaskedPhaseTrust
    g = layer(rounded(cuts) if kind == "combinedBF16" else cuts.to(dtype), mask=6)
    g.logits.copy_(logits)
    x = common.to(dtype)
    a, b = (
        (rounded(u), rounded(v)) if kind == "storedBF16" else (u.to(dtype), v.to(dtype))
    )
    state, basis = g.encode(x, a, b)
    code = 9 * state + basis.argmax(-1)
    probs = g.probabilities(x, a, b)
    table = g.logits.softmax(-1).view(216, 6)
    assert torch.equal(probs, table[code])
    assert (code[x[:, 2] == 0] % 9 == 4).all() and torch.isfinite(probs).all()
    return code.to(torch.uint8), table.double()


@torch.inference_mode()
def execute(data, device):
    assert str(data["registration"]) == REG
    assert tuple(data["modes"]) == MODES
    results = {
        "registration": np.array(REG),
        "input": np.array(digest(data)),
        "precisions": np.array(PRECISIONS),
        "torch": np.array(str(torch.__version__)),
        "cuda": np.array(str(torch.version.cuda)),
        "device": np.array(
            torch.cuda.get_device_name() if device == "cuda" else device
        ),
    }
    for h in range(12):

        def read(name, h=h):
            return torch.from_numpy(data[f"{h}_{name}"]).to(device)

        common = read("common")
        idx = read("ix")
        signals = read("signals")
        cuts = read("cuts")
        logits = read("logits")
        codes = []
        tables = []
        for a in range(3):
            for m in range(3):
                ids = []
                pm = []
                for j in range(5):
                    u, v = [signals[a, j, m, i] for i in idx.T]
                    if m == 2:
                        assert not u.any() and not v.any()
                    out = [
                        select(kind, common, u, v, cuts[a, m, :, j], logits[a, m])
                        for kind in PRECISIONS
                    ]
                    code = torch.stack([r[0] for r in out])
                    if m == 2:
                        assert (code % 9 == 4).all()
                    ids.append(code)
                    pm.append(torch.stack([r[1] for r in out]))
                codes.append(torch.stack(ids, 1))
                table = torch.stack(pm)
                assert torch.equal(table, table[:1].expand_as(table))
                tables.append(table[0])
        results[f"{h}_codes"] = torch.stack(codes).cpu().numpy()
        block = torch.stack(tables).cpu().numpy()
        key = f"{h // 4}_table"
        if key in results:
            np.testing.assert_array_equal(results[key], block)
        results[key] = block
        print(h, results[f"{h}_codes"].shape, flush=True)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert not args.output.exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(args.input, allow_pickle=False) as f:
        result = execute(dict(f), "cuda")
    with args.output.open("xb") as out:
        np.savez_compressed(out, **result)
    print(digest(result))
