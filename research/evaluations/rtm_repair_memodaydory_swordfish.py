"""SWORDFISH. Known one-of-each role constraint with two delayed questions.

Use a fixed history for each test event. Update wiring probabilities with that
event's sensor and target observations only. No test label is an input. The
second question cannot affect the first decision.
"""

import json
from itertools import permutations, product
from math import prod
from typing import NamedTuple

import rtm_repair_memodaydory_grouper as g
import torch

t, DT = g.t, g.DT
BASE = tuple(2303001 + 10 * j for j in range(16))
SIZES = (6, 48)
ARMS = ("independent", "hard", "marginal", "joint")
SIGNS = torch.tensor([-1, 1], dtype=DT)
LAYOUTS = tuple(
    sorted(p for a in range(1, 5) for b in range(5, 9) for p in permutations((0, a, b)))
)
IDS = torch.tensor(LAYOUTS)
TOL = 1e-12


def audit(bases):
    table = [{k: v + i for i, k in enumerate(("wire", "past", "test"))} for v in bases]
    flat = [v for row in table for v in row.values()]
    if len(flat) != len(set(flat)) or not all(2303001 <= v <= 2303999 for v in flat):
        raise ValueError("seed collision or out of range")
    kinds = g.ROLES.sum(1).tolist()
    reference = tuple(
        p
        for p in product(range(9), repeat=3)
        if sorted(kinds[i] for i in p) == [-1, 0, 1]
    )
    if LAYOUTS != reference or len(LAYOUTS) != 96:
        raise ArithmeticError("incorrect assignment support")
    return table


def draw(seed, n, roles, past=False):
    rng = torch.Generator().manual_seed(seed)

    def rand(k, *shape):
        return torch.randint(k, (n, 3, *shape), generator=rng)

    def sign(*shape):
        return 2 * rand(2, *shape) - 1

    sensors = sign(4)
    copied = (rand(4) < 3) & (roles != 0)
    target = torch.where(copied, (sensors * g.ROLES[roles].long()).sum(2), sign())
    truth = torch.cat((sensors, target[:, :, None]), 2)
    action = sign(5)
    good = torch.tensor([7, 7, 7, 7, 7 if past else 5])
    outcome = truth * action * torch.where(rand(8, 5) < good, 1, -1)
    log = g.Ledger(action.to(torch.int8), outcome.to(torch.int8))
    if past:
        return log
    questions = torch.randn((n, 2, 3), dtype=DT, generator=rng)
    return log, questions, target


def evidence(record, past):
    """Return 256 P(B=t,V | U, role) for t=-1,+1 in each channel."""
    z = record.observed()
    u, v = z[:, :, :4], z[:, :, 4:]
    quality = 3 if past else 1
    selected = u @ g.ROLES.T
    mass = (16 + 9 * selected[..., None] * SIGNS) * (4 + quality * v[..., None] * SIGNS)
    # Separate latent-source enumeration. Integrate over the true sensor
    # given U, the copy-or-independent mixture and the observed V given B.
    source = u[:, :, [0, 0, 1, 2, 3, 0, 1, 2, 3]]
    polarity = g.ROLES.sum(1)
    check = torch.zeros_like(mass)
    for true in (-1, 1):
        p_sensor = (4 + 3 * source * true) / 8
        p_target = (4 + 3 * true * polarity[:, None] * SIGNS) / 8
        p_report = (4 + quality * v[..., None] * SIGNS) / 8
        check += p_sensor[..., None] * p_target * p_report
    if not torch.equal(check * 256, mass) or not torch.equal(
        mass.sum(-1), 128 + 18 * quality * selected * v
    ):
        raise ArithmeticError("channel evidence mismatch")
    return mass


def normalized(weights):
    total = sum(weights)
    return torch.tensor([v / total for v in weights], dtype=DT)


class Fit(NamedTuple):
    local: tuple
    layouts: tuple


def fit(record):
    # History factors 64+27*r*U_i*V. Integer products resolve all MAP ties
    # exactly. Independent prior is GROUPER's 1/5 and eight times 1/10.
    factors = (evidence(record, True).sum(-1) / 2).long().permute(1, 2, 0)
    raw = tuple(
        tuple(prod(values) for values in channel) for channel in factors.tolist()
    )
    local = tuple(
        tuple(v * (2 if i == 0 else 1) for i, v in enumerate(row)) for row in raw
    )
    layouts = tuple(prod(raw[j][k] for j, k in enumerate(p)) for p in LAYOUTS)
    # Reconstruct per-channel log likelihoods from independent sufficient statistics.
    total, n = g.sufficient(record)
    cross = total @ g.ROLES.T
    active = g.ROLES.abs().sum(1)
    scale = torch.tensor(27 / 64, dtype=DT)
    logits = (
        (n * active + cross) * torch.log1p(scale)
        + (n * active - cross) * torch.log1p(-scale)
    ) / 2
    layout_scores = sum(logits[j, IDS[:, j]] for j in range(3))
    torch.testing.assert_close(
        torch.softmax(logits + g.PRIOR.log(), 1),
        torch.stack([normalized(row) for row in local]),
        rtol=0,
        atol=TOL,
    )
    torch.testing.assert_close(
        torch.softmax(layout_scores, 0), normalized(layouts), rtol=0, atol=TOL
    )
    return Fit(local, layouts)


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def roles(fit):
    return {
        "independent": [argmax(row) for row in fit.local],
        "constrained": list(LAYOUTS[argmax(fit.layouts)]),
    }


def distributions(fit, mass):
    # Local inference also updates the role mixture with the new observation.
    prior = torch.stack([normalized(row) for row in fit.local])
    local = (mass * prior[None, :, :, None]).sum(2)
    mu = (local @ SIGNS) / local.sum(-1)
    independent = g.distribution(mu)
    chosen = [mass[:, j, IDS[:, j], :] for j in range(3)]
    evidence_all = prod(p.sum(2) for p in chosen)
    weights = normalized(fit.layouts)
    mixed = weights * evidence_all
    posterior = mixed / mixed.sum(1, keepdim=True)
    # Each evidence numerator is an exact small integer in FP64. Break exact
    # ties lexicographically instead of trusting rounded posterior weights.
    best = torch.tensor(
        [
            argmax([p * e for p, e in zip(fit.layouts, row, strict=True)])
            for row in evidence_all.long().tolist()
        ]
    )
    current = [p / p.sum(2, keepdim=True) for p in chosen]
    conditional = torch.stack([p[:, :, 1] - p[:, :, 0] for p in current], 2)
    hard = g.distribution(conditional[torch.arange(len(best)), best])
    marginal = g.distribution((posterior[:, :, None] * conditional).sum(1))
    # Keep all eight sign words until marginalization over layouts finishes.
    cube = (g.CUBE > 0).long()
    raw = prod(chosen[j][:, :, cube[:, j]] for j in range(3))
    joint = (raw * weights[None, :, None]).sum(1)
    torch.testing.assert_close(joint.sum(1), mixed.sum(1), rtol=TOL, atol=0)
    joint = joint / joint.sum(1, keepdim=True)
    # Cross-check: mix normalized product distributions by updated role mass.
    other = g.distribution(conditional.flatten(0, 1)).reshape_as(raw)
    check = (posterior[:, :, None] * other).sum(1)
    error = float((joint - check).abs().max())
    if error > TOL:
        raise ArithmeticError("layout evidence mismatch")
    torch.testing.assert_close(joint @ g.CUBE, marginal @ g.CUBE, rtol=0, atol=TOL)
    return (
        {
            "independent": independent,
            "hard": hard,
            "marginal": marginal,
            "joint": joint,
        },
        best,
        error,
    )


def exact_vote(fit, row, arm, index, signs):
    """Resolve a near-zero decision using only integer masses for that event."""
    cube = tuple(product((0, 1), repeat=3))

    def vote(cells):
        return sum(
            v * prod(cells[j][p[j]] for j in range(3))
            for v, p in zip(signs, cube, strict=True)
        )

    if arm == "independent":
        return vote(
            [
                [
                    sum(w * r[b] for w, r in zip(fit.local[j], row[j], strict=True))
                    for b in (0, 1)
                ]
                for j in range(3)
            ]
        )
    if arm == "hard":
        return vote([row[j][i] for j, i in enumerate(LAYOUTS[index])])
    joint = [0] * 8
    for p, w in zip(LAYOUTS, fit.layouts, strict=True):
        for i, bits in enumerate(cube):
            joint[i] += w * prod(row[j][p[j]][bits[j]] for j in range(3))
    if arm == "joint":
        return sum(v * m for v, m in zip(signs, joint, strict=True))
    if arm != "marginal":
        raise ValueError("unknown arm")
    return vote(
        [
            [
                sum(w for w, p in zip(joint, cube, strict=True) if p[j] == b)
                for b in (0, 1)
            ]
            for j in range(3)
        ]
    )


def answer(fit, mass, probs, best, question):
    if question.shape != (len(mass), 3):
        raise ValueError("expected one live question")
    votes = g.signed(question @ g.CUBE.T)
    result = {}
    for arm, p in probs.items():
        scores = (p * votes).sum(1)
        prediction = g.signed(scores)
        for i in torch.where(scores.abs() <= TOL)[0].tolist():
            value = exact_vote(
                fit, mass[i].long().tolist(), arm, int(best[i]), votes[i].tolist()
            )
            prediction[i] = 1 if value >= 0 else -1
        result[arm] = prediction
    return result


def grade(pred, truth, reference):
    values = g.grade(pred, truth, reference)
    hit, ref = pred == truth, reference == truth
    values["individual"] = int(hit.sum())
    for j, name in enumerate(("first", "second")):
        values[name + "_fixed"] = int((hit[:, j] & ~ref[:, j]).sum())
        values[name + "_lost"] = int((~hit[:, j] & ref[:, j]).sum())
    return values


def evaluate(model, record, questions, truth, wire):
    mass = evidence(record, False)
    probs, best, error = distributions(model, mass)
    first = answer(model, mass, probs, best, questions[:, 0])
    second = answer(model, mass, probs, best, questions[:, 1])
    output = {arm: torch.stack((first[arm], second[arm]), 1) for arm in ARMS}
    targets = g.signed((truth[:, None] * questions).sum(2))
    learned = roles(model)
    return {
        "arms": {
            arm: grade(pred, targets, output["independent"])
            for arm, pred in output.items()
        },
        "history_roles": learned,
        "all": {name: int(row == wire.tolist()) for name, row in learned.items()},
        "post_event_all": int((IDS[best] == wire).all(1).sum()),
        "max_check": error,
    }


def run(seeds):
    actual = g.wire(seeds["wire"])
    history = draw(seeds["past"], 48, actual, True)
    models = {n: fit(history.first(n)) for n in SIZES}
    record, questions, truth = draw(seeds["test"], 512, actual)
    return {
        "seeds": seeds,
        "actual": actual.tolist(),
        "data": {
            n: evaluate(model, record, questions, truth, actual)
            for n, model in models.items()
        },
    }


def summarize(rows):
    scores = {}
    for arm in ARMS:
        values = {
            key: sum(r["arms"][arm][key] for r in rows) for key in rows[0]["arms"][arm]
        }
        for metric in ("first", "second", "individual", "pair"):
            gaps = [
                r["arms"][arm][metric] - r["arms"]["independent"][metric] for r in rows
            ]
            values[metric + "_gap"] = sum(gaps)
            values[metric + "_loo_min"] = sum(gaps) - max(gaps)
            values[metric + "_loo_max"] = sum(gaps) - min(gaps)
        scores[arm] = values
    return {
        "arms": scores,
        "all": {k: sum(r["all"][k] for r in rows) for k in rows[0]["all"]},
        "post_event_all": sum(r["post_event_all"] for r in rows),
        "max_check": max(r["max_check"] for r in rows),
    }


if __name__ == "__main__":
    plan = audit(BASE)
    t.setup()
    rows = [run(seeds) for seeds in plan]
    print(
        json.dumps(
            {
                "rows": rows,
                "total": {n: summarize([r["data"][n] for r in rows]) for n in SIZES},
                "layouts": len(LAYOUTS),
                "tol": TOL,
                "prior": "Independent uses GROUPER's mass 1/5 for no link and 1/10 per signed sensor. Uniform layouts imply marginal masses 1/3 and 1/12. The contrast changes both the marginal prior and dependence. Hard selects the event-updated maximum. Exact MAP ties favor the first lexicographic role tuple.",
                "note": "Each test event updates roles from its own 15 observations only. Every arm targets individual hits. Fixed/lost without a prefix count pairs. Differences and deletion ranges favor each named arm over independent. All counts environments with exact history MAP. Post_event_all counts events with exact constrained MAP after observing the new event. History lengths share events. The constrained prior assumes one positive, negative and independent role per environment.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
