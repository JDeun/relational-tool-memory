"""R5312. Withhold repetitions when selecting regularization of the last layer."""

import json

import numpy as np
import rtm_carry_online_budget_raw_observation as raw
import torch

from research.runtime.rtm_observation_order import ObservationOrder, accumulate

REG = "b116ae96336634d67027bf9298f8014f1d520daa"
LOCK = "533bafc5b0dd0a351783194e413127fba9f6fc6dd9ada9a219a120f364340513"
prior, risk, base, f = raw.prior, raw.risk, raw.base, raw.f
NAMES = (
    "selected",
    "direct",
    "other",
    "off",
    "sham",
    "bilinear",
    "noOrder",
    "raw",
    "rawDirect",
    "rawOther",
    "prior",
    "first",
    "odds",
    "F",
)
GRID = (0.1, 1.0, 10.0, 100.0, None)
CONTROLS = [0, 1, 2, 10, 11, 12, 13]


def score(model, stats):
    b = model.coefficient.flatten()
    return float(b @ stats[:, :36] @ b - 2 * (b @ stats[:, -1]))


def select(folds, order=True):
    if folds.shape != (4, 36, 37):
        raise ValueError("Expected four repetitions")
    held = []
    for i, test in enumerate(folds):
        train = folds[torch.arange(4) != i].sum(0)
        held.append([score(ObservationOrder(train, order, c), test) for c in GRID])
    total = np.sum(held, 0)
    index = int(np.flatnonzero(total <= total.min() + 1e-12)[-1])
    stats = folds.sum(0)
    return ObservationOrder(stats, order, GRID[index]), {
        "loss": held,
        "total": total.tolist(),
        "chosen": index,
    }


def fit():
    src = risk.load(True)
    assert src[-1] == raw.joint.prior_data()["train"]
    folds = torch.zeros((3, 4, 36, 37), dtype=torch.float64)
    seen = set()
    for tag, (obs, _, variants, target, weights) in prior.training_panels(
        src, None, grouped=True
    ):
        assert tag not in seen
        seen.add(tag)
        i, _, _ = tag
        inputs = raw.joint.prepare(obs)
        for u, z in enumerate(variants):
            folds[u, i] += accumulate(
                inputs,
                raw.probability(z),
                torch.from_numpy(target),
                torch.from_numpy(weights),
            )
    assert seen == {(i, t, k) for i in range(4) for t in range(2) for k in range(5)}
    models, records, old = [], [], []
    for j, u in enumerate((0, 1, 2, 0)):
        model, record = select(folds[u], j != 3)
        models.append(model)
        records.append(record)
        old.append(ObservationOrder(folds[u].sum(0), j != 3).coefficient.numpy())
    return models, records, np.array(old)


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5311-raw-observation.json"):
    assert f.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    assert tuple(ref["methods"]) == raw.NAMES
    models, selection, old = fit()
    err = float(abs(old - ref["coefficient"]).max())
    assert err < 1e-9, err
    blocks, scores, error = raw.run(models)
    rows = {
        k: np.concatenate(
            (v, np.array(ref["blocks"][k])[..., CONTROLS]), axis=-1
        ).tolist()
        for k, v in blocks.items()
    }
    summary = prior.summarize(rows, NAMES)
    losses = {
        name: int(sum((v[1:, :, j] < -1e-12).sum() for v in scores.values()))
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5312,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "grid": GRID,
        "selection": selection,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "coefficient": [m.coefficient.tolist() for m in models],
        "blocks": rows,
        "windows": raw.joint.bound.WINDOWS,
        "gains": {k: v.tolist() for k, v in scores.items()},
        "losses": losses,
        "error": error,
        "coefficientError": err,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
