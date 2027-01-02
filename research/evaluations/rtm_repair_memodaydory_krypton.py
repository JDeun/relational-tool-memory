"""KRYPTON. Freeze learned binary answers before opening the evaluation law."""

import json

import rtm_repair_memodaydory_lead as lead
import rtm_repair_memodaydory_nickel as nickel
import torch

SEEDS = (1703101, 1703102, 1703103)
PREDICTORS = (
    "site4",
    "site4_exact",
    "site4_remove",
    "site4_reverse",
    "linear",
    "nonlinear",
    "output",
)


def decision(scores, scale=1):
    if scores.shape != (80, 2):
        raise ValueError("expected 80 histories with two horizons")
    if not bool((scores.isfinite() & (scores >= 0) & (scores <= scale)).all()):
        raise ValueError("invalid probability")
    return (2 * scores >= scale).long().tolist()


def freeze(model):
    values, errors = nickel.predict(model)
    bits = {name: decision(values[name]) for name in PREDICTORS}
    bits["table"] = decision(torch.tensor(model["m"], dtype=torch.int64), 64)
    return {**model, "bits": bits, "errors": errors["site4"]}


if __name__ == "__main__":
    lead.c.f.u.setup()
    print(
        json.dumps(
            [freeze(lead.train(seed)) for seed in SEEDS],
            sort_keys=True,
            allow_nan=False,
        )
    )
