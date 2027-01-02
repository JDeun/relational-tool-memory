"""Compressed Dory path with a separate native last-query attention per row."""

import rtm_repair_memodaydory_ladder_bridge as bridge
import rtm_repair_memodaydory_switch_rows as rows
import torch
from rtm_repair_memodaydory_switch_attention import forward

REVISIONS = ("active", "edited", "withdrawn", "restored")
MODES = (
    "positive",
    "zero",
    "reverse",
    "common",
    "commonZero",
    "erased",
    "tangent",
    "slotsOnly",
    "selfOnly",
    "fixedQ",
    "fixedK",
    "fixedBoth",
    "edited",
    "withdrawn",
    "restored",
)
DIRECT = ("vote0", "vote1", "vote", "folded", "virtual")
ARMS = MODES + DIRECT
BRIDGE = ("center", "residual", "left", "right", "scale")


def assemble(x, prior):
    if (
        x.shape[0] != 24
        or x.ndim != 2
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected 24 support-only endpoints")
    row = torch.arange(24)
    c, k = row // 4, row % 2
    coeff = prior["coeff"][c]
    average = prior["pooled"][c]
    v = prior["vote"][c, k]
    prob = prior["prob"][c]
    trust = prior["trust"][c]
    if (coeff[row, :, c] != 0).any() or (average[row, c] != 0).any():
        raise ValueError("Cannot retrieve target")
    for value in (coeff, average, prob):
        if not (
            (value >= 0).all()
            and torch.allclose(value.sum(-1), torch.ones_like(value.sum(-1)))
        ):
            raise ValueError("Expected normalized class probabilities")
    if not ((v.abs() <= 1).all() and (trust >= 0).all() and (trust <= 1).all()):
        raise ValueError("Invalid history statistics")
    idx = 4 * torch.arange(6)[None, :] + (row % 4)[:, None]
    h = x[idx]
    slots = coeff @ h
    blank = (average[:, None, :] @ h).expand(-1, 2, -1)
    strength = v * prob
    choice = torch.where(trust > 0, strength.abs().argmax(-1), 2)
    signal = (
        torch.cat((torch.diag_embed(v), strength[:, None, :]), dim=1)
        * trust[:, None, None]
    )
    return {
        "states": torch.cat((slots, x[:, None, :]), dim=1),
        "blank": torch.cat((blank, x[:, None, :]), dim=1),
        "signal": signal,
        "choice": choice,
        "vote": strength.sum(-1),
        "vote0": v[:, 0],
        "vote1": v[:, 1],
    }


def transform(net, episode, bank, b, mode):
    if mode not in MODES:
        raise ValueError("Unknown intervention")
    choice = episode["choice"]
    s = episode["signal"].clone()
    states = episode["states"]
    if mode in ("common", "commonZero", "erased"):
        choice = torch.full_like(choice, 2)
    if mode == "erased":
        states = episode["blank"]
    if mode in ("zero", "commonZero", "erased"):
        s.zero_()
    elif mode == "reverse":
        s.neg_()
    elif mode == "slotsOnly":
        s[:, 2] = 0
    elif mode == "selfOnly":
        s[:, :2] = 0
    data = rows.apply(net, states, bank, choice, s, tangent=mode == "tangent")
    h6 = data["h6"]
    middle = bridge.apply(h6.flatten(0, 1), b).reshape_as(h6)
    return {**data, "middle": middle, "choice": choice, "signal": s}


@torch.no_grad()
def run(net, x, bank, bridge_weights, read, beliefs):
    if set(beliefs) != set(REVISIONS):
        raise ValueError("Missing revision")
    episodes = {k: assemble(x, v) for k, v in beliefs.items()}
    states = {}
    scores = {}
    record = {}
    for mode in MODES:
        e = episodes[mode] if mode in episodes else episodes["active"]
        fixed = mode.startswith("fixed")
        if fixed:
            tower = states["positive"]
        else:
            tower = transform(net, e, bank, bridge_weights, mode)
        result = forward(
            net,
            tower["middle"],
            fixed=states["zero"]["middle"] if fixed else None,
            freeze_q=mode in ("fixedQ", "fixedBoth"),
            freeze_k=mode in ("fixedK", "fixedBoth"),
        )
        scores[mode] = result["h13"].double() @ read
        if mode in ("positive", "zero"):
            states[mode] = {**tower, **result}
        if mode in ("positive", "zero", "edited", "withdrawn", "restored"):
            for k in ("pre", "delta", "choice", "signal", "h6", "middle"):
                record[mode + "_" + k] = tower[k]
            for k in ("query", "key", "weights", "h12", "h13"):
                record[mode + "_" + k] = result[k]
        if fixed:
            for what, frozen in (
                ("query", mode != "fixedK"),
                ("key", mode != "fixedQ"),
                ("value", False),
            ):
                if not torch.equal(
                    result[what], states["zero" if frozen else "positive"][what]
                ):
                    raise ArithmeticError("Projection freezing changed other variables")
            record[mode + "_weights"] = result["weights"]
        if mode == "tangent":
            record["tangent_h6"] = tower["h6"]
    a = states["positive"]
    z = states["zero"]
    folded = forward(net, a["middle"], explicit=True, w13=read)
    scores["folded"] = folded["folded"]
    scores["virtual"] = (
        z["h13"].double() + a["h6"][:, 2].double() - z["h6"][:, 2].double()
    ) @ read
    for key in ("vote", "vote0", "vote1"):
        scores[key] = episodes["active"][key].double()
    for k in ("weights", "h12"):
        record["folded_" + k] = folded[k]
    for k, v in bank.items():
        record["bank_" + k] = v
    for k, e in episodes.items():
        record[("positive" if k == "active" else k) + "_slots"] = e["states"]
    if scores.keys() != set(ARMS):
        raise ArithmeticError("Missing output")
    logits = torch.stack([scores[k] for k in ARMS])
    record.update(scores=logits, bits=logits > 0)
    if not all(torch.isfinite(v).all() for v in record.values()):
        raise ArithmeticError("Nonfinite result")
    return record
