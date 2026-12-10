import argparse
import json
import math
import sys

import torch

from m4_control_models import CLASSES, STATES, features, fit
from rtm_forward import read_batch


def cases_for_states(cohort):
    priors = cohort.get("priorByState", [cohort["prior"]] * STATES)
    assert len(priors) == STATES
    return [{"x": [2 + (n >> i & 1) for i in range(8, -1, -1)], "p0": prior} for n, prior in enumerate(priors)]


def unit_predictions(cohort, device):
    rows = torch.tensor(cohort["train"], dtype=torch.float64, device=device)
    for row in cohort["support"]:
        n = sum((value - 2) << (8 - i) for i, value in enumerate(row["x"]))
        label = CLASSES if row["y"] is None else row["y"]
        rows[n, label] += 1
    _, prediction = fit(features()[1:2].to(device), rows)
    return prediction.tolist()


def projected_fit(params, plan, cap, loss):
    paid = {"forward": 0, "gradient": 0, "spent": 0}

    def reserve(name):
        if paid[name] >= {"forward": 5248, "gradient": 128}[name] or paid["spent"] + plan[name] > cap:
            return False
        paid[name] += 1
        paid["spent"] += plan[name]
        return True

    assert reserve("forward") and reserve("forward")
    initial = loss(params).item()
    steps = 0
    terminal = "budget_exhausted"
    while reserve("gradient"):
        weights = params.detach().requires_grad_()
        value = loss(weights)
        grad, = torch.autograd.grad(value, weights)
        previous = value.item()
        assert math.isfinite(previous) and torch.isfinite(grad).all()
        if (params - (params - grad).clamp(-5, 5)).abs().max().item() <= 1e-7:
            terminal = "stationary_tolerance"
            break
        accepted = False
        terminal = "no_certified_step"
        for k in range(41):
            eta = 2. ** -k
            trial = (params - eta * grad).clamp(-5, 5)
            norm2 = (trial - params).square().sum().item()
            if norm2 == 0:
                break
            if not reserve("forward"):
                terminal = "budget_exhausted"
                break
            proposed = loss(trial).item()
            if not math.isfinite(proposed):
                continue
            decrease = previous - proposed
            if decrease >= norm2 / (2 * eta) and decrease > 8 * sys.float_info.epsilon * max(1., abs(previous), abs(proposed)):
                params = trial
                steps += 1
                accepted = True
                terminal = "budget_exhausted"
                break
        if not accepted:
            break
    trained = loss(params).item()
    assert trained <= initial and paid["spent"] <= cap and steps > 0
    return {"params": params.tolist(), "training": {"cap": cap, **paid, "steps": steps, "terminal": terminal,
                                                     "initial": initial, "trained": trained}}


def optimize(case, cohort, constants, shapes, device):
    counts = torch.tensor(cohort["train"], dtype=torch.float64, device=device)[:, :CLASSES]
    seen = counts.sum(dim=1) > 0
    queries = [q for q, active in zip(cases_for_states(cohort), seen.tolist(), strict=True) if active]
    counts = counts[seen]
    mass = counts.sum()
    params = torch.tensor(case["params"], dtype=torch.float64, device=device)
    initial_prior = params.new_tensor([q["p0"] for q in queries]) if "priorByState" in cohort else None

    def loss(weights):
        nonlocal initial_prior
        p = read_batch(weights, queries, cohort["support"], case["kind"], case.get("structure"), constants, shapes,
                       memory_mask=case.get("memoryMask"))["p"]
        if initial_prior is not None:
            assert (p - initial_prior).abs().max().item() <= 1e-12, "initial residual must preserve the unit prior"
            initial_prior = None
        return -(counts * p.log()).sum() / mass + constants["l2"] * weights.square().mean() / 2

    assert mass > 0
    return projected_fit(params, case["cost"], case["cap"], loss)


def run(data, stage, device):
    if stage in ("probe", "probe-counts"):
        from m4_probe_fit import decode, recover_counts

        assert device.type == "cpu"
        with torch.no_grad():
            return (decode if stage == "probe" else recover_counts)(data)
    constants, shapes = data["constants"], data["shapes"]
    if stage == "fit":
        return [optimize(case, data["cohorts"][case["scope"]], constants, shapes, device) for case in data["cases"]]
    if stage == "prior":
        return {key: unit_predictions(cohort, device) for key, cohort in data["cohorts"].items()}
    forecasts = []
    with torch.no_grad():
        for case in data["cases"]:
            cohort = data["cohorts"][case["scope"]]
            params = torch.tensor(case["params"], dtype=torch.float64, device=device)
            queries = cases_for_states(cohort)
            if stage == "memory":
                queries = [queries[i] for i in cohort["states"]]
            result = read_batch(params, queries, cohort["support"], case["kind"],
                                case.get("structure"), constants, shapes, memory_mask=case.get("memoryMask"))
            output = torch.cat((result["mE"], result["mR"]), dim=1) if stage == "memory" else result["p"]
            forecasts.append(output.tolist())
    if stage == "memory":
        return forecasts
    unit = {key: cohort["priorByState"] if "priorByState" in cohort else unit_predictions(cohort, device)
            for key, cohort in data["cohorts"].items()}
    return {"forecasts": forecasts, "unit": unit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "read", "prior", "memory", "probe", "probe-counts"))
    parser.add_argument("device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable for observed M4 training")
    torch.set_num_threads(4)
    print(json.dumps(run(json.load(sys.stdin), args.stage, device), allow_nan=False))
