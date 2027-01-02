"""R5665. Does binding otherwise identical observations to sources affect predictions?"""

from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_frontier as source
import torch
from rtm_persistent_capacity import IndependentWriter
from torch.nn import functional as F

from rtm_model.memory import Observation, RelationMemory, State

check = source.check
REG = "1db3a5c588d05ad2904efd2490f5207562c70f38"
DEST = check.ROOT / "rtm-autoresearch-5665-confirmation-source-binding.json"
RAW = DEST.with_suffix(".npz")
SEEDS = (566500, 566501, 566502)
TRAIN = ("grouped", "ungrouped", "individual")
ARMS = (*TRAIN, "removed", "swap", "sham")
CASES = tuple(product(range(4), range(2), range(2), range(2)))
STEPS = 600


def descriptor(k, cell):
    return (*[int(j == k) for j in range(4)], cell, 0, 1)


def observations(k, a, r, c):
    if (k, a, r, c) not in CASES:
        raise ValueError("Unknown case")
    events = []
    for profile, rejected in product(range(2), repeat=2):
        group = "AB"[a ^ (profile * r) ^ rejected]
        events.append(
            Observation(
                str(profile) + str(rejected), group, descriptor(k, profile), rejected
            )
        )
    events.append(Observation("c", "C", descriptor(k, 0), c))
    return tuple(events)


def index(k, a, r, c):
    return CASES.index((int(k), int(a), int(r), int(c)))


def make(seed, method):
    if method not in TRAIN:
        raise ValueError("Unknown writer")
    torch.manual_seed(seed)
    return (
        IndependentWriter() if method == "individual" else RelationMemory()
    ).double()


def batch(model, method):
    items = [model.observation_batch(observations(*case))[1:] for case in CASES]
    x, y, mass, groups = [torch.cat(x) for x in zip(*items, strict=True)]
    if method == "ungrouped":
        groups = torch.arange(5).expand(len(CASES), 5)
    q = x.new_tensor([[descriptor(k, 1)] for k, a, r, c in CASES])
    target = x.new_tensor([[c ^ r] for k, a, r, c in CASES])
    return (x, y, mass, groups), q, target


def fit(model, method):
    x, q, y = batch(model, method)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    loss = np.empty((STEPS, 2))
    for j in range(STEPS):
        opt.zero_grad(set_to_none=True)
        value = F.binary_cross_entropy_with_logits(model(*x, q), y)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        loss[j] = float(value.detach()), float(norm)
    with torch.no_grad():
        state = model.write_state(*x)
        assert model.supported(state, q).all()
        p = model.read_state(state, q).sigmoid().squeeze(1)
    return loss, state, q, p, y.squeeze(1)


def counterfactual(flip):
    if flip not in ("sham", "swap"):
        raise ValueError("Invalid intervention")
    return torch.tensor(
        [
            index(k, a ^ (flip == "sham"), r ^ (flip == "swap"), c)
            for k, a, r, c in CASES
        ]
    )


@torch.no_grad()
def intervene(model, state, q, p):
    values = [
        model.read_state(state._replace(relations=torch.zeros_like(state.relations)), q)
        .sigmoid()
        .squeeze(1)
    ]
    errors = []
    for kind in ("swap", "sham"):
        idx = counterfactual(kind)
        for name in State._fields:
            if name != "relations":
                v = getattr(state, name)
                if not torch.equal(v, v[idx]):
                    raise ArithmeticError("Changed individual evidence")
        if not torch.equal(q, q[idx]):
            raise ArithmeticError("Query mismatch")
        swapped = state._replace(relations=state.relations[idx])
        result = model.read_state(swapped, q).sigmoid().squeeze(1)
        errors.append(float((p[idx] - result).abs().max()))
        values.append(result)
    return values, errors


@torch.no_grad()
def replay(model, p):
    records = []
    for j, (k, a, r, c) in enumerate(CASES):
        original = observations(k, a, r, c)
        other = observations(k, a, r ^ 1, c)
        model.replace_observations(())
        for item in original:
            model.observe(item)

        def predict(k=k):
            return model.predict([descriptor(k, 1)])[0]

        before = predict()
        saved = {
            field: getattr(model, "_state_" + field).clone() for field in State._fields
        }
        for obs in other[2:4]:
            model.correct(obs)
        changed = predict()
        for obs in original[2:4]:
            model.correct(obs)
        for name, start in saved.items():
            if not torch.equal(start, getattr(model, "_state_" + name)):
                raise ArithmeticError("Restoration failed")
        records.append(
            [before, changed, predict(), float(p[j]), float(p[index(k, a, r ^ 1, c)])]
        )
    return np.asarray(records)


def run(seed):
    logs, params, forecasts = [], {}, []
    shapes = []
    initial = None
    for method in TRAIN:
        model = make(seed, method)
        if initial is None:
            initial = {k: v.clone() for k, v in model.state_dict().items()}
        for k, v in model.state_dict().items():
            assert torch.equal(v, initial[k])
        shapes.append(sum(p.numel() for p in model.parameters()))
        history, state, q, p, y = fit(model, method)
        logs.append(history)
        forecasts.append(p)
        if method == "grouped":
            extras, errors = intervene(model, state, q, p)
            trace = replay(model, p)
        params.update(
            {
                method + "_" + k: v.detach().numpy()
                for k, v in model.state_dict().items()
            }
        )
    if len(set(shapes)) != 1:
        raise ArithmeticError("Unequal parameter counts")
    probabilities = torch.stack([*forecasts, *extras]).numpy()
    if not np.isfinite(probabilities).all():
        raise ArithmeticError("Nonfinite predictions")
    brier = ((probabilities - y.numpy()) ** 2).mean(1)
    minimum = float(np.abs(probabilities[0] - probabilities[4]).min())
    correction = float(np.abs(trace[:, :3] - trace[:, [3, 4, 3]]).max())
    accuracy = ((probabilities >= 0.5) == y.numpy()).mean(1)
    sham = float(np.abs(probabilities[0] - probabilities[5]).max())
    passed = (
        accuracy[0] == 1
        and brier[0] <= 0.001
        and minimum >= 0.8
        and (brier[1:3] - brier[0] >= 0.1).all()
        and max(*errors, correction, sham) <= 1e-8
    )
    return {
        "brier": brier.tolist(),
        "accuracy": accuracy.tolist(),
        "minimumShift": minimum,
        "correctionMax": correction,
        "swapError": errors,
        "shamMax": sham,
        "parameters": shapes,
        "passed": bool(passed),
    }, {
        "probabilities": probabilities,
        "loss": np.array(logs),
        "trace": trace,
        **params,
    }


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    doc = {
        "run": 5665,
        "registration": REG,
        "seeds": SEEDS,
        "arms": ARMS,
        "steps": STEPS,
        "cases": CASES,
        "results": [],
        "axes": {
            "prefix": "s0_, s1_, s2_ followed by field or method and parameter key",
            "cases": "kind A0 relation C0",
            "loss": "trainArm step (BCE,preclip)",
            "trace": "case (clean,relinked,restored,expectedClean,expectedRelinked)",
            "probabilities": "arm case",
        },
    }
    raw = {}
    for j, seed in enumerate(SEEDS):
        d, values = run(seed)
        doc["results"].append(d)
        raw.update({f"s{j}_" + k: v for k, v in values.items()})
    doc["passed"] = all(x["passed"] for x in doc["results"])
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(), DEST, ("run", "registration", "seeds", "arms", "steps", "cases")
    )
