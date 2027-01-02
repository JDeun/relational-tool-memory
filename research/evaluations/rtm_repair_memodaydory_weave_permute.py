"""Counterfactual placement of opposite-setting evidence in frozen Weave reads."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_weave_trial as trial
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_weave_net import Weave
from rtm_repair_memodaydory_weave_study import read

SOURCE = "rtm-dory2-weave-1d3707d11"
ARMS = ("positive", "fixed", "refit", "folded")
ORDER = tuple(itertools.permutations(range(5)))
REG = "f713155d810be75de91f6ebec2788b7bb234797f"


def rearrange(data, *, whole):
    order = torch.tensor(ORDER)
    batch = len(data["x"])
    out = {}
    for k, v in data.items():
        if whole and k != "x":
            out[k] = v[:, order].flatten(0, 1)
        else:
            out[k] = v.repeat_interleave(len(order), dim=0)
    if not whole:
        out["signs"][:, :, 1] = data["signs"][:, :, 1][:, order].reshape(batch * 120, 5)
    return out


def panel(data, net, refit, *, whole):
    e = rearrange(data, whole=whole)
    m = net(e)
    f = net(e, feedback=False)
    r = refit(e, feedback=False)
    for a in (m, f, r):
        if not whole:
            for k in ("first", "delta1"):
                val = a[k].reshape(len(data["x"]), 120, -1)
                if not torch.equal(val, val[:, :1].expand_as(val)):
                    raise ArithmeticError("opposite evidence affected first read")
        if (
            not torch.isfinite(a["score"]).all()
            or not torch.isfinite(a["folded"]).all()
        ):
            raise ArithmeticError("Bad logit")
        if not torch.equal(a["score"] > 0, a["folded"] > 0):
            raise ArithmeticError("Folded path disagreement")
    bits = torch.stack((m["score"], f["score"], r["score"], m["folded"])) > 0
    return bits.reshape(len(ARMS), len(data["x"]), 120).numpy()


def identity(prev):
    return prev[:, :, [trial.ARMS.index(k) for k in ARMS], :]


def record(bits, seal):
    if bits.dtype != np.bool_ or bits.shape != (2, 8, 4, 24, 120):
        raise ValueError("Bad shape or dtype")
    return {
        "registration": REG,
        "source": SOURCE,
        "seal": seal,
        "arms": list(ARMS),
        "seeds": list(trial.SEEDS),
        "axes": [
            "seed",
            "tool",
            "arm",
            "context-language-setting",
            "lexicographic-permutation",
        ],
        "bits": [
            "".join("1" if b else "0" for b in row) for row in bits.reshape(-1, 120)
        ],
    }


@torch.no_grad()
def generate(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = root / SOURCE
    prev, seal = read(folder)
    raw = trial.io.load(folder / "private.json", seal)
    if not np.array_equal(prev, raw["bits"]):
        raise ValueError("prior run mismatch")
    h = trial.passive(root / trial.SOURCE)[0][0]
    x = F.normalize(torch.from_numpy(h).double(), dim=-1)
    y = torch.from_numpy(trial.labels(root))
    c = torch.as_tensor(trial.contexts())
    expected = identity(prev)
    bits = np.empty(expected.shape + (120,), bool)
    for t in range(8):
        basis = {k: torch.from_numpy(v) for k, v in trial.frame.fit(h, t).items()}
        e = trial.build(trial.frame.encode(x, basis), y, c)
        data = trial.subset(e, torch.arange(192) // 24 == t)
        for i in range(2):
            models = []
            for prefix in ("main", "refit"):
                net = Weave()
                net.load_state_dict(
                    {
                        k: torch.from_numpy(raw[prefix + "_" + k][i, t])
                        for k in net.state_dict()
                    }
                )
                models.append(net.eval())
            actual = panel(data, *models, whole=False)
            null = panel(data, *models, whole=True)
            if (
                not np.array_equal(actual[..., 0], expected[i, t])
                or not (null == expected[i, t, :, :, None]).all()
            ):
                raise ArithmeticError("Identity or order control mismatch")
            bits[i, t] = actual
    return record(bits, seal)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    dest = folder / "predictions.json"
    if dest.exists():
        raise FileExistsError(dest)
    output = generate(folder.parent)
    with dest.open("x") as f:
        json.dump(output, f, sort_keys=True, allow_nan=False)
        f.write("\n")
