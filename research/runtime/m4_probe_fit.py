import torch
from torch.nn.functional import one_hot

from rtm_forward import read_batch


def memory_views(case, queries, views, constants, shapes):
    params = torch.tensor(case["params"], dtype=torch.float64)
    structures = case.get("structures", [None, None, None])
    versions = [structures[0]] * (len(views) - 2) + structures[1:]
    blocks = []
    for rows, structure in zip(views, versions, strict=True):
        result = read_batch(params, queries, rows, case["kind"], structure, constants, shapes,
                            memory_mask=case.get("memoryMask"))
        blocks.append(torch.cat((result["mE"], result["mR"]), dim=-1))
    return torch.stack(blocks)


def ridge_readout(vectors, weight, target):
    # Column zero is the training descriptor. The other columns are held for evaluation.
    training = vectors[:len(weight), 0]
    center = weight @ training
    target_center = weight @ target
    blocks = (training - center).reshape(len(weight), 2, 32)
    scale = (weight @ blocks.square().mean(dim=-1)).sqrt().clamp_min(1e-12).repeat_interleave(32)
    standardized = (training - center) / scale
    weighted = standardized.T * weight
    precision = weighted @ standardized + 0.001 * torch.eye(64, dtype=weight.dtype)
    rhs = weighted @ (target - target_center)
    coefficients = torch.linalg.solve(precision, rhs)
    assert (precision @ coefficients - rhs).abs().max().item() <= 1e-10
    return (target_center + ((vectors[:, 1:] - center) / scale) @ coefficients).clamp(0, 1)


def decode(data):
    torch.set_num_threads(1)
    fixture = data["cohorts"]
    histories = fixture["histories"]
    assert len(histories) == 256 and len(fixture["views"]) == 258
    assert len({tuple(seq) for seq in histories}) == len(histories)
    visible = torch.tensor(fixture["visible"], dtype=torch.float64)
    index = torch.tensor(histories)
    conditional = visible[:, index].prod(dim=-1)
    mass = conditional.mean(dim=0)
    posterior = conditional[1] / (2 * mass)
    assert (mass > 0).all() and mass.sum().item() == 1

    lookup = {tuple(seq): i for i, seq in enumerate(histories)}
    canonical = torch.tensor([lookup[tuple(sorted(seq))] for seq in histories])
    train = torch.zeros_like(mass).scatter_add_(0, canonical, mass)
    assert torch.count_nonzero(train).item() == 35 and train.sum().item() == 1
    alternate_order = canonical != torch.arange(len(histories))
    subset = mass * alternate_order
    subset /= subset.sum()

    laws = torch.tensor(fixture["outcomeLaws"][1:], dtype=torch.float64)
    differences = laws[:, 1] - laws[:, 0]
    separation = differences.square().sum(dim=-1)
    noise = (1 - laws.square().sum(dim=-1)).mean(dim=1)
    uncertainty = posterior * (1 - posterior)
    oracle = noise + (mass @ uncertainty) * separation
    trigger_miss = (1 - visible[1, 1]).pow(index.shape[1])
    trigger = torch.where((index == 1).any(dim=1), 1, trigger_miss / (1 + trigger_miss))

    def score(shift):
        excess = (shift - posterior[:, None]).square()
        return {"brier": (oracle + (mass @ excess) * separation).tolist(),
                "excessVsExact": ((mass @ excess) * separation).tolist(),
                "reorderedExcessVsExact": ((subset @ excess) * separation).tolist()}

    scores = {"exact": score(posterior[:, None]), "trigger": score(trigger[:, None]),
              "noProbe": score(torch.full_like(posterior[:, None], 0.5))}
    correction = {}
    queries = [{"x": [bit + 2 for bit in bits], "p0": [0.2] * 5} for bits in fixture["descriptors"]]
    for case in data["cases"]:
        inputs = memory_views(case, queries, fixture["views"], data["constants"], data["shapes"])
        assert inputs.shape == (258, 3, 64) and torch.isfinite(inputs).all()
        shift = ridge_readout(inputs, train, posterior)
        arm = case["id"]
        scores[arm] = score(shift[:len(histories)])
        clean = shift[fixture["correctionIndex"]]
        max_change = differences.abs().amax(dim=-1)
        correction[arm] = {"wrongDelta": ((shift[-2] - clean).abs() * max_change).tolist(),
                           "restoreError": ((shift[-1] - clean).abs() * max_change).tolist()}

    def gain(reference, candidate):
        return [a - b for a, b in zip(scores[reference]["brier"], scores[candidate]["brier"], strict=True)]

    paired = []
    for seed in (11, 23, 47):
        control, arm = f"A-{seed}", f"B-{seed}"
        vs_a = gain(control, arm)
        vs_trigger = gain("trigger", arm)
        excess = scores[arm]["excessVsExact"]
        passed = max(excess) <= 0.002 and min(vs_trigger) >= 0.002 and min(vs_a) >= 0.002
        paired.append({"seed": seed, "gainVsA": vs_a, "gainVsTrigger": vs_trigger, "passed": passed})
    episodic = gain("B-23-episodic", "B-23")
    correction_pass = (all(max(row["restoreError"]) <= 1e-6 for row in correction.values())
                       and any(min(correction[f"B-{seed}"]["wrongDelta"]) >= 1e-7 for seed in (11, 23, 47)))
    keep = correction_pass and sum(row["passed"] for row in paired) >= 2 and min(episodic) >= 0.001
    return {"trainingHistories": 35, "scoredHistories": len(histories), "alternateOrders": int(alternate_order.sum()),
            "alternateOrderMass": float(mass[alternate_order].sum()), "separation": separation.tolist(),
            "scores": scores, "paired": paired, "gainVsEpisodic": episodic,
            "correction": correction, "correctionPass": correction_pass, "keepB": keep}


def recover_counts(data):
    torch.set_num_threads(1)
    fixture = data["cohorts"]
    histories = fixture["histories"]
    clean_index = fixture["correctionIndex"]
    original = histories[clean_index]
    wrong = [1, *original[1:]]
    observed = torch.tensor([*histories, wrong, original])
    assert observed.shape == (258, 4) and original[0] == 0
    # Direct comparison sees the categorical observations. Memory recovery sees only the coordinates.
    expected = one_hot(observed, num_classes=4).sum(dim=1)
    visible = torch.tensor(fixture["visible"], dtype=torch.float64)
    direct_likelihood = visible[:, observed].prod(dim=-1)
    direct = direct_likelihood[1] / direct_likelihood.sum(dim=0)
    all_ok, all_missing = histories.index([0] * 4), histories.index([3] * 4)
    held = fixture["descriptors"][1:]
    queries = [{"x": [bit + 2 for bit in bits], "p0": [0.2] * 5} for bits in held]
    laws = torch.tensor(fixture["outcomeLaws"][1:], dtype=torch.float64)
    max_class_gap = (laws[:, 1] - laws[:, 0]).abs().amax(dim=1)

    arms = {}
    for case in data["cases"]:
        vectors = memory_views(case, queries, fixture["views"], data["constants"], data["shapes"])
        coordinates = vectors[..., [0, 1, 4, 5]]
        intercept = coordinates[all_missing]
        slope = (coordinates[all_ok, :, 0] - intercept[:, 0]) / 4
        assert (slope > 0).all()
        fractional = (coordinates - intercept) / slope[:, None]
        fractional[..., 3] += 4
        error = (fractional - expected[:, None, :]).abs().amax(dim=(0, 2))
        recovered = fractional.round().to(torch.int64)
        exact = (recovered == expected[:, None, :]).all().item()
        assert (recovered >= 0).all() and (recovered.sum(dim=-1) == 4).all()
        likelihood = visible[:, None, None, :].pow(recovered).prod(dim=-1)
        posterior = likelihood[1] / likelihood.sum(dim=0)
        posterior_error = (posterior - direct[:, None]).abs().amax(dim=0)
        wrong_delta = (posterior[-2] - posterior[clean_index]).abs() * max_class_gap
        restore = (posterior[-1] - posterior[clean_index]).abs() * max_class_gap
        passed = (max(error) <= 1e-9 and exact and max(posterior_error) <= 1e-12
                  and min(wrong_delta) >= 1e-7 and max(restore) <= 1e-6)
        arms[case["id"]] = {"slope": slope.tolist(), "countError": error.tolist(), "countsExact": exact,
                            "posteriorError": posterior_error.tolist(), "wrongDelta": wrong_delta.tolist(),
                            "restoreError": restore.tolist(), "passed": bool(passed)}
    return {"scoredHistories": len(histories), "additionalCorrectionViews": len(observed) - len(histories),
            "arms": arms, "keep": all(row["passed"] for row in arms.values())}
