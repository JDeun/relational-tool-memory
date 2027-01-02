"""STARGAZER. Sequential joint decisions with a continuous, unseen next query."""

import json
from functools import cache
from typing import NamedTuple

import rtm_repair_memodaydory_icefish as ice
import torch

DT = torch.float64
TOL = 1e-12
CUBE = torch.tensor(ice.STATES, dtype=DT)
ROLES = torch.cat(
    (torch.zeros(1, 4, dtype=DT), torch.eye(4, dtype=DT), -torch.eye(4, dtype=DT))
)
PRIOR = torch.tensor([0.2] + [0.1] * 8, dtype=DT)
ARMS = ("individual", "joint_second", "joint", "sum_plus_pair")


def audit_seeds():
    seeds = [tuple(2306001 + 10 * j + i for i in range(3)) for j in range(16)]
    if len({s for group in seeds for s in group}) != 48:
        raise ArithmeticError("seed collision")
    return seeds


def wire(seed):
    # Same assignment and draw order as GROUPER, independent of inference.
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 5, (2,), generator=rng)
    return torch.tensor([0, int(ids[0]), int(ids[1]) + 4])[
        torch.randperm(3, generator=rng)
    ]


def sample(seed, n, roles, past):
    rng = torch.Generator().manual_seed(seed)

    def roll(k, *dims):
        return torch.randint(k, (n, 3, *dims), generator=rng)

    def sign(*dims):
        return 2 * roll(2, *dims) - 1

    sensors = sign(4)
    copy = roll(16) < 15
    target = torch.where(
        copy & (roles != 0), (sensors * ROLES[roles].long()).sum(2), sign()
    )
    truth = torch.cat((sensors, target[:, :, None]), 2)
    action = sign(5)
    quality = torch.tensor([7, 7, 7, 7, 7 if past else 5])
    hit = truth * action * torch.where(roll(8, 5) < quality, 1, -1)
    observed = (action * hit).to(DT)
    if past:
        return observed
    return observed, torch.randn((n, 2, 3), generator=rng, dtype=DT), target


def fit(obs):
    # P(aligned product | active role) = (1 +/- (15/16)*(3/4)^2)/2.
    align = (obs[:, :, :4] * obs[:, :, 4:]) @ ROLES.T
    logits = torch.log1p(align * (135 / 256)).sum(0)
    return torch.softmax(logits + PRIOR.log(), 1)


def distribution(roles, obs):
    # Averaging before the target update incorporates its role likelihood.
    prior = ((roles @ ROLES) * obs[:, :, :4]).sum(2) * (45 / 64)
    evidence = obs[:, :, 4] / 4
    mean = (prior + evidence) / (1 + prior * evidence)
    return ((1 + mean[:, None, :] * CUBE) / 2).prod(2)


class Choice(NamedTuple):
    sign: torch.Tensor
    tied: torch.Tensor


def choose(values):
    # Last axis is (+1, -1). Compare absolute utility differences without rtol.
    gap = values[..., 0] - values[..., 1]
    if not torch.isfinite(gap).all():
        raise ArithmeticError("nonfinite decision")
    return Choice(torch.where(gap < -TOL, -1, 1), gap.abs() <= TOL)


def orient(q):
    dots = q @ CUBE.T
    if (dots == 0).any():
        raise ArithmeticError("zero-measure question boundary")
    return torch.stack((dots > 0, dots < 0), dim=-1).to(DT)


@cache
def quadrature():
    # Integrate over both orientations. A positive tie can break antipodal symmetry.
    lo, hi = ice.axis_bounds()
    p = (lo + hi) / (2 * ice.SCALE)
    areas = torch.tensor([p / 2] * 6 + [(1 - 3 * p) / 8] * 8, dtype=DT)
    masks = orient(torch.tensor(ice.QUESTIONS, dtype=DT))
    if abs(float(areas.sum()) - 1) > TOL or torch.unique(masks, dim=0).shape[0] != 14:
        raise ArithmeticError("invalid question partition")
    return areas, masks


def first_stage(prob, first):
    # This function cannot inspect the realized second question or either truth.
    rows = prob[:, None, :] * orient(first).transpose(1, 2)
    one = rows.sum(-1)
    areas, masks = quadrature()
    pair = torch.einsum("nrc,kct->nrkt", rows, masks)
    two = pair.sum(dim=1, keepdim=True)
    combined = one[:, :, None, None] + two + pair

    def plan(values):
        # Use the implemented second choice, including its tie rule.
        best = torch.where(choose(values).sign == 1, values[..., 0], values[..., 1])
        return choose((best * areas).sum(-1))

    single = choose(one)
    choices = {
        "individual": single,
        "joint_second": single,
        "joint": plan(pair),
        "sum_plus_pair": plan(combined),
    }
    return rows, choices


def second_stage(rows, choices, second):
    # Rows contain unnormalized posterior masses, *not* observed first feedback.
    pair = torch.einsum("nrc,nct->nrt", rows, orient(second))
    two = pair.sum(1)
    result = {"individual": choose(two)}
    for name in ARMS[1:]:
        positive = choices[name].sign == 1
        selected = torch.where(positive[:, None], pair[:, 0], pair[:, 1])
        # The first hit term is constant for the two second actions.
        result[name] = choose(selected + two if name == "sum_plus_pair" else selected)
    return result


def grade(first, second, truth):
    def hits(name):
        a = first[name].sign == truth[:, 0]
        b = second[name].sign == truth[:, 1]
        return {"first": a, "second": b, "pair": a & b}

    ref = hits("individual")
    out = {}
    for name in ARMS:
        changed = first[name].sign != first["individual"].sign
        values = {
            "first_changed": int(changed.sum()),
            "first_ties": int(first[name].tied.sum()),
            "second_ties": int(second[name].tied.sum()),
            "first_changed_strict": int(
                (changed & ~first[name].tied & ~first["individual"].tied).sum()
            ),
        }
        for key, h in hits(name).items():
            values[key] = int(h.sum())
            values[key + "_fixed"] = int((h & ~ref[key]).sum())
            values[key + "_lost"] = int((~h & ref[key]).sum())
        values["individual_sum"] = values["first"] + values["second"]
        values["combined"] = values["individual_sum"] + values["pair"]
        out[name] = values
    return out


def run(seeds):
    wire_seed, past_seed, test_seed = seeds
    roles = wire(wire_seed)
    estimated = fit(sample(past_seed, 16, roles, True))
    current, q, b = sample(test_seed, 512, roles, False)
    prob = distribution(estimated, current)
    rows, first = first_stage(prob, q[:, 0])
    second = second_stage(rows, first, q[:, 1])
    truth = torch.sign((b[:, None, :] * q).sum(2))
    return grade(first, second, truth)


def summary(rows):
    result = {}
    for name in ARMS:
        values = {k: sum(row[name][k] for row in rows) for k in rows[0][name]}
        comparisons = {}
        for key in ("first", "second", "pair", "individual_sum", "combined"):
            delta = [r[name][key] - r["individual"][key] for r in rows]
            total = sum(delta)
            if (
                key in ("first", "second", "pair")
                and total != values[key + "_fixed"] - values[key + "_lost"]
            ):
                raise ArithmeticError("unpaired comparison")
            comparisons[key] = {
                "delta": total,
                "loo_min": total - max(delta),
                "loo_max": total - min(delta),
                "wins": sum(x > 0 for x in delta),
                "losses": sum(x < 0 for x in delta),
            }
        result[name] = {**values, "vs_individual": comparisons}
    return result


def audit():
    seeds = audit_seeds()
    rows = [run(group) for group in seeds]
    return {
        "tie_abs_tolerance": TOL,
        "tie_order": [1, -1],
        "float": "float64",
        "directions": 14,
        "history_per_environment": 16,
        "test_per_environment": 512,
        "seed_order": ["wire", "past", "test"],
        "seeds": seeds,
        "rows": rows,
        "total": summary(rows),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        print(
            json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":"))
        )
