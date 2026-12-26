"""Learn a latent regime prior; use it consistently for selection and reading."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_basin_law as law
import torch
from rtm_repair_memodaydory_basin_grade import ARMS, CHOICE_ARMS, SEEDS
from rtm_repair_memodaydory_basin_prior import counts
from rtm_repair_memodaydory_tide_fit import prompt_index
from rtm_repair_memodaydory_tide_native import effect
from rtm_repair_memodaydory_tide_policy import disclose
from rtm_repair_memodaydory_tri_counts import joint
from torch import nn

DT = torch.float64


def inputs(rows):
    return (
        torch.tensor([[*counts(r), r["n"]] for r in rows], dtype=DT) / 8
    ).repeat_interleave(2, dim=0)


def likelihood(row, branch, y):
    args = law.context(row)
    r = law.effects(row["initial"], args[3])
    x = row["anchor"][2] ^ y
    u = row["options"][1]
    a = law.effects(branch, u)
    index = 4 * r + 2 * x + a
    values = [
        float(joint(*args, u, tuple(int(j == k) for k in range(4)))[index])
        for j in range(4)
    ]
    if values[2] == 0:
        raise ValueError("Impossible training observation")
    return values


class Controller(nn.Module):
    def __init__(self, direct):
        super().__init__()
        self.writer = nn.Sequential(
            nn.Linear(5, 48, dtype=DT),
            nn.Tanh(),
            nn.Linear(48, 64, dtype=DT),
            nn.Tanh(),
        )
        self.out = nn.Linear(32, 4, dtype=DT)
        self.bypass = nn.Linear(64, 32, dtype=DT) if direct else None

    def forward(self, x, data, index, *, folded=True, direction=1):
        delta = 4 * direction * self.writer(x)
        z = (
            self.bypass(delta)
            if self.bypass is not None
            else effect(data, index, delta, folded=folded)
        )
        return 0.005 + 0.98 * self.out(z.tanh()).softmax(dim=-1)


def train(data, rows, branches, targets, seed, *, direct, steps=128):
    if str(seed) not in SEEDS or any(
        type(t) is not int or t not in (0, 1) for t in targets
    ):
        raise ValueError("Bad training request")
    x = inputs(rows)
    idx = prompt_index(len(rows))
    likelihoods = torch.tensor(
        [likelihood(*v) for v in zip(rows, branches, targets, strict=True)], dtype=DT
    ).repeat_interleave(2, dim=0)
    torch.manual_seed(seed)
    net = Controller(direct)
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.007, weight_decay=0.01, foreach=False
    )
    for _ in range(steps):
        optim.zero_grad(set_to_none=True)
        loss = -(net(x, data, idx) * likelihoods).sum(-1).log().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
    return net.eval()


def ratios(row):
    """Convert the four binary64 values to the same integer scale without rounding."""
    pairs = [float(t).as_integer_ratio() for t in row]
    if len(pairs) != 4 or any(a <= 0 for a, _ in pairs):
        raise ValueError("Invalid mixture")
    scale = max(b for _, b in pairs)
    return tuple(a * (scale // b) for a, b in pairs)


def mixture(rows, key, raw):
    if key in ("uniform", "hierarchy", "counts"):
        return [v for row in rows for v in [law.baselines(row)[key]] * 2]
    if key in ("fixed", "before", "edited", "withdrawn", "restored"):
        key = "internal"
    return list(map(ratios, raw["mix_" + key]))


@torch.no_grad()
def choose(rows, data, models):
    x = inputs(rows)
    ix = prompt_index(len(rows))
    raw = {}
    for name in ("internal", "folded", "direct", "zero", "reverse"):
        net = models["direct" if name == "direct" else "internal"]
        raw["mix_" + name] = net(
            x,
            data,
            ix,
            folded=name == "folded",
            direction={"zero": 0, "reverse": -1}.get(name, 1),
        ).numpy()
    choices = {}
    for key in CHOICE_ARMS:
        if key == "fixed":
            choices[key] = "1" * len(x)
        else:
            choices[key] = "".join(
                str(law.profile(rows[i // 2], w)[0])
                for i, w in enumerate(mixture(rows, key, raw))
            )
    return choices, raw


def as_float(prob):
    value = float(prob)
    if value in (0.25, 0.5, 0.75) and prob != Fraction(value):
        return np.nextafter(value, 1.0 if prob > value else 0.0)
    return value


def forecast(rows, raw, choices, lookup):
    values = {}
    for arm in ARMS:
        weights = mixture(
            rows, "hierarchy" if arm == "hierarchyAtInternal" else arm, raw
        )
        selected = choices.get(arm, choices["internal"])
        prob = []
        for i, (w, k) in enumerate(zip(weights, selected, strict=True)):
            observed = None if arm == "before" else lookup(i // 2, k)
            revision = arm if arm in ("edited", "withdrawn", "restored") else "live"
            prob.append(as_float(law.readout(rows[i // 2], w, k, observed, revision)))
        values[arm] = np.array(prob)
    return {k: disclose(v) for k, v in values.items()}, values


def summarize(raw, targets, published, choices):
    if len(targets) != 576 or any(
        type(t) is not int or t not in (0, 1) for t in targets
    ):
        raise ValueError("Expected validation outcomes")
    y = np.repeat(np.asarray(targets, dtype=np.float64), 2)
    out = {}
    for s in SEEDS:
        probs = {k: raw[s + "_" + k] for k in ARMS}
        if any(x.shape != y.shape for x in probs.values()) or published[s] != {
            k: disclose(x) for k, x in probs.items()
        }:
            raise ValueError("Forecast changed")
        same = np.array(
            [
                a == b
                for a, b in zip(
                    choices[s]["internal"], choices[s]["folded"], strict=True
                )
            ]
        )
        diff = np.abs(probs["internal"] - probs["folded"])
        z = probs["hierarchyAtInternal"]
        out[s] = {
            "brier": {k: float(np.square(v - y).mean()) for k, v in probs.items()},
            "restored": probs["restored"].tobytes() == probs["internal"].tobytes(),
            "withdrawn": probs["withdrawn"].tobytes() == probs["before"].tobytes(),
            "maxFoldErrorSameAction": float(diff[same].max()) if same.any() else None,
            "lawDefer": int((np.abs(z - 0.5) <= 0.25).sum()),
            "excessTrust": int(
                (
                    (np.abs(z - 0.5) <= 0.25) & (np.abs(probs["internal"] - 0.5) > 0.25)
                ).sum()
            ),
            "meanConfidence": {
                k: float(np.maximum(v, 1 - v).mean()) for k, v in probs.items()
            },
        }
    return out
