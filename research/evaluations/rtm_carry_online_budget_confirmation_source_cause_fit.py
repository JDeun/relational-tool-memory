"""R5668. Learn the joint cause of a wrong link and a policy change from audited histories."""

from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_cause_law as law
import rtm_carry_online_budget_confirmation_source_frontier as source
import torch
from torch import nn

check = source.check
REG = "e3f84c157c8348ea9934d1329dfe6721b98e6dcb"
DEST = check.ROOT / "rtm-autoresearch-5668-confirmation-source-cause_fit.json"
RAW = DEST.with_suffix(".npz")
SEEDS = (566800, 566801, 566802)
TRAIN_M = (0.05, 0.30, 0.50, 0.75)
TRAIN_TV = ((0.95, 0.02), (0.05, 0.02), (0.5, 0.6))
STEPS = 800
FIELDS = ("00", "01", "10", "11")
LOCK = "41bcf2a175247ff9d7a640029ee100f88e4e955c6bc8c5f760e0a8a257c2c807"
WRITER = check.ROOT / "rtm-autoresearch-5665-confirmation-source-binding.json"


def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 4)).double()


def train(seed, x, mass):
    network = model(seed)
    opt = torch.optim.Adam(network.parameters(), lr=0.02)
    trajectory = []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = -(mass * network(x).log_softmax(-1)).sum()
        loss.backward()
        opt.step()
        trajectory.append(loss.detach().item())
    with torch.no_grad():
        fitted = network(x).softmax(-1).numpy()
    if not np.isfinite(trajectory).all() or not (fitted > 0).all():
        raise ArithmeticError("Invalid learned probability")
    params = {k: v.detach().numpy() for k, v in network.state_dict().items()}
    return fitted, np.asarray(trajectory), params


def summaries(counts, likelihood):
    # Keep only the observable XOR and marginalize the unobserved cause.
    event = counts[:, 1] + counts[:, 2]
    return np.stack([likelihood[:, event == k].sum(1) for k in range(17)], 1)


def binding():
    source.prev.verify(WRITER, LOCK)
    with np.load(WRITER.with_suffix(".npz")) as data:
        cases = data["cases"]
        np.testing.assert_array_equal(
            cases, list(product(range(4), range(2), range(2), range(2)))
        )
        np.testing.assert_array_equal(data["seeds"], [566500, 566501, 566502])
        np.testing.assert_array_equal(
            data["arms"][:3], ["grouped", "ungrouped", "individual"]
        )
        lookup = {tuple(row): j for j, row in enumerate(cases)}
        swaps = [lookup[(k, a, r ^ 1, c)] for k, a, r, c in cases]
        p = np.stack([data[f"s{i}_probabilities"][[0, 2]] for i in range(3)])
        u = np.stack((p, p[..., swaps]), axis=-1)
        truth = cases[:, 2] ^ cases[:, 3]
    return cases, u, np.stack((truth, 1 - truth), axis=-1).astype(float)


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases, u, direct = binding()
    counts = law.grid()
    worlds = law.worlds(TRAIN_M, TRAIN_TV)
    probs = law.likelihood(counts, worlds)
    joint, full, marginal = law.conditional(counts, worlds, probs)
    aggregate = summaries(counts, probs)
    grouped = aggregate.reshape(4, 3, 17)
    deviation = float(np.ptp(grouped, axis=1).max())
    if deviation > 1e-12:
        raise ArithmeticError("Outcomes distinguish matched causes")
    np.testing.assert_allclose(joint.sum(), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(joint.sum(0), worlds.mean(0), rtol=0, atol=1e-12)
    x = torch.tensor(counts, dtype=torch.float64) / 16.0
    mass = torch.tensor(joint, dtype=torch.float64)
    raw = {
        "counts": counts,
        "worlds": worlds,
        "likelihood": probs,
        "joint": joint,
        "full": full,
        "marginal": marginal,
        "aggregate": aggregate,
        "cases": cases,
        "u": u,
        "direct": direct,
    }
    predictions, logs = [], []
    for i, seed in enumerate(SEEDS):
        fitted, trajectory, params = train(seed, x, mass)
        predictions.append(fitted)
        logs.append(trajectory)
        raw.update({f"s{i}_" + k: v for k, v in params.items()})
    raw["prediction"] = np.stack(predictions)
    raw["loss"] = np.stack(logs)

    def ce(p):
        return -(joint * np.log(p)).sum((-1, -2))

    doc = {
        "run": 5668,
        "registration": REG,
        "source": LOCK,
        "fields": FIELDS,
        "seeds": SEEDS,
        "steps": STEPS,
        "mismatch": TRAIN_M,
        "tv": TRAIN_TV,
        "error": deviation,
        "fullCE": float(ce(full)),
        "marginalCE": float(ce(marginal)),
        "learnedCE": ce(raw["prediction"]).tolist(),
        "axes": {
            "aggregate": "world mismatchCount",
            "counts": "history cell",
            "worlds": "world cell",
            "joint": "history cell",
            "likelihood": "world history",
            "full": "history cell",
            "marginal": "history cell",
            "prediction": "seed history cell",
            "u": "seed (grouped,individual) case (reported,exchanged)",
            "direct": "case (reported,exchanged)",
            "cases": "case (tool A0 reportedRelation C0)",
            "loss": "seed step",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        ("run", "registration", "source", "fields", "seeds", "steps", "mismatch", "tv"),
    )
