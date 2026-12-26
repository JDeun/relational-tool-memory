"""MACAW. Suppress learned cross-condition interference and pool source weights."""

import json
import math

import rtm_repair_memodaydory_harlequin as h
import torch

m = h.m
SEEDS = tuple(range(1866101, 1866105))
METHODS = ("original", "local", "pooled")
LAG = 18


def generate(seed, n, start):
    rng = torch.Generator().manual_seed(seed)
    truth = 2 * torch.randint(2, (n, 3), generator=rng) - 1
    condition = torch.arange(3).repeat_interleave(5)
    source = torch.tensor([0, 0, 0, 1, 1]).repeat(3)
    same = torch.randint(16, (n, h.T), generator=rng) < torch.where(source == 0, 13, 4)
    signal = truth[:, condition] * (2 * same.long() - 1)
    reports = 4 * condition + 2 * source + (signal > 0).long()
    order = torch.rand(n, h.T, generator=rng).argsort(dim=1, stable=True)
    prefix = torch.randint(start, start + 8, (n, 1), generator=rng)
    noise = torch.randint(12, (n, LAG), generator=rng)
    return h.Data(torch.cat((prefix, reports.gather(1, order), noise), 1), truth)


def coefficients(model):
    # A negative learned contrast is preserved. No source reliability or
    # preferred direction is supplied to this projection.
    table = (model.updates @ model.decoder).reshape(3, 2, 2, 3)
    own = table[torch.arange(3), :, :, torch.arange(3)]
    return (own[:, :, 1] - own[:, :, 0]) / 2


def diagonal(values):
    signs = values.new_tensor([-1.0, 1.0])
    eye = torch.eye(3, dtype=h.DT)
    table = (
        values[:, :, None, None] * signs[None, None, :, None] * eye[:, None, None, :]
    )
    return h.Fit(table.reshape(12, 3), eye, torch.zeros(3, dtype=h.DT), [])


def models(original):
    values = coefficients(original)
    return {
        "original": original,
        "local": diagonal(values),
        "pooled": diagonal(values.mean(0).expand_as(values)),
    }


def controls(training):
    # Fit frequency regression and empirical odds solely on training tools.
    design = h.counts(training.words)
    truth = training.truth.to(h.DT)
    mx, my = design.mean(0), truth.mean(0)
    x = design - mx
    slope = torch.linalg.solve(
        x.T @ x + torch.eye(12, dtype=h.DT) / 10000, x.T @ (truth - my)
    )
    return slope, my - mx @ slope, h.odds(training)


def direct(train_fit, words):
    slope, bias, odds = train_fit
    design = h.counts(words)
    support = h.support(design)
    # Known rates are only available to this reference readout.
    known = support.new_tensor([math.log(13 / 3), math.log(1 / 3)])
    return {
        "ridge": design @ slope + bias,
        "odds": support @ odds,
        "oracle": support @ known,
    }


def protected(stack, words, idx, model):
    frames = h.drive(stack, words, idx, model.updates, "guard")
    latent = m.slots(frames[LAG], idx) / m.STEP
    return h.read(model, latent)


def flipped(words, positions):
    # Keep shuffle, condition, source, prefix and distractors intact.
    x = words[None].expand(len(positions), -1, -1).clone()
    for i, j in enumerate(positions):
        x[i, :, j + 1] ^= 1
    return x.flatten(0, 1)


def influence(stack, words, idx, model, old):
    # Re-execute every single-report counterfactual through the protected
    # recurrent path. Do not supply the readout with paired examples.
    shifts = []
    for start in range(0, h.T, 3):
        positions = range(start, min(h.T, start + 3))
        variants = flipped(words, positions)
        z = protected(stack, variants, idx, model).reshape(
            len(positions), len(words), 3
        )
        shifts.append(z)
    actual = torch.cat(shifts).transpose(0, 1)
    tags = words[:, 1 : 1 + h.T]
    delta = actual - old[:, None, :]
    logit_table = model.updates @ model.decoder
    exact = logit_table[tags ^ 1] - logit_table[tags]
    gap = m.gap(delta, exact)
    if gap > m.TOL:
        raise ArithmeticError("counterfactual effects disagree with the learned table")
    changes = m.classify(actual) != m.classify(old)[:, None, :]
    relevant = tags[:, :, None] // 4 == torch.arange(3)
    return {
        "related": int(relevant.sum()),
        "related_changes": int(changes[relevant].sum()),
        "unrelated": int((~relevant).sum()),
        "unrelated_changes": int(changes[~relevant].sum()),
        "cross_max": float(delta[~relevant].abs().max()),
        "max_delta_error": gap,
        "changed_by_condition": [
            changes[tags // 4 == c].sum(0).tolist() for c in range(3)
        ],
    }


def comparison(new, reference, truth):
    now = (m.classify(new) == truth).all(1)
    then = (m.classify(reference) == truth).all(1)
    return {
        **h.compare(new, reference, truth),
        "joint_fix": int((now & ~then).sum()),
        "joint_loss": int((then & ~now).sum()),
    }


@torch.no_grad()
def evaluate_test(stack, idx, variants, train_fit, test):
    words = test.words
    scores = {}
    effects = {}
    for name, model in variants.items():
        scores[name] = protected(stack, words, idx, model)
        scores[name + "_direct"] = h.read(model, h.sequential(words, model.updates))
        scores[name + "_compact"] = h.read(model, h.counts(words) @ model.updates)
        effects[name] = influence(stack, words, idx, model, scores[name])
    scores.update(direct(train_fit, words))
    metrics = {
        name: m.metrics(m.classify(logits), test.truth)
        for name, logits in scores.items()
    }
    versus = {
        name: {
            key: comparison(scores[name], v, test.truth)
            for key, v in scores.items()
            if key != name
        }
        for name in METHODS
    }
    return {"metrics": metrics, "versus": versus, "influence": effects}


def run(seed):
    stack = h.k.t.make(seed)
    training = generate(seed + 100, h.N, 16)
    idx = h.allocation(stack, training.words)[:3]
    original = h.train(stack, seed, 3, training)
    variants = models(original)
    train_fit = controls(training)
    test = generate(seed + 200, h.N, 24)
    return {
        "seed": seed,
        "slots": idx.tolist(),
        "losses": original.losses,
        "coefficients": coefficients(original).tolist(),
        "pooled": coefficients(original).mean(0).tolist(),
        "training_odds": train_fit[2].tolist(),
        **evaluate_test(stack, idx, variants, train_fit, test),
    }


def aggregate(rows):
    out = {
        key: sum(r[key] for r in rows)
        for key in ("different", "fix", "loss", "joint_fix", "joint_loss")
    }
    out["max_error"] = max(r["max_error"] for r in rows)
    for stem in ("", "joint_"):
        net = [r[stem + "fix"] - r[stem + "loss"] for r in rows]
        out[stem + "min_leave_one"] = sum(net) - max(net)
    return out


def summary(cases):
    scores = {}
    for key in cases[0]["metrics"]:
        entries = [r["metrics"][key] for r in cases]
        scores[key] = {
            name: sum(row[name] for row in entries) for name in ("hits", "joint")
        }
        scores[key]["each"] = [
            sum(z) for z in zip(*(row["each"] for row in entries), strict=True)
        ]
    comparisons = {}
    changes = {}
    for name in METHODS:
        comparisons[name] = {
            key: aggregate([r["versus"][name][key] for r in cases])
            for key in cases[0]["versus"][name]
        }
        impacts = [r["influence"][name] for r in cases]
        counts = ("related", "related_changes", "unrelated", "unrelated_changes")
        changes[name] = {key: sum(row[key] for row in impacts) for key in counts}
        for key in ("cross_max", "max_delta_error"):
            changes[name][key] = max(row[key] for row in impacts)
    return {"metrics": scores, "versus": comparisons, "influence": changes}


def evaluate():
    cases = [run(seed) for seed in SEEDS]
    return {
        "tools_per_network": h.N,
        "lag": LAG,
        "summary": summary(cases),
        "cases": cases,
    }


if __name__ == "__main__":
    h.k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
