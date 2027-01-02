"""DECKFIT. Generate only learned parameters from two training partitions."""

import json
from types import SimpleNamespace

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_gunport_read as rd
import rtm_repair_memodaydory_hatchway as hw
import rtm_repair_memodaydory_sternpost as sp
import rtm_repair_memodaydory_trysail as ts
import torch

SEED = 1531101


def export(net, theta, table, params, gates):
    values = {
        "theta": theta,
        "table": table,
        "bound": hw.bound(net, params["internal"]),
    }
    for key in ("internal", "mlpDirect"):
        values[key] = params[key]
        values[key + "Alpha"] = gates[key][1]
    if not all(
        x.isfinite().all() and x.dtype == torch.float64 for x in values.values()
    ):
        raise ArithmeticError("Invalid coefficients")
    return {k: x.tolist() for k, x in values.items()}


@torch.no_grad()
def trial(seed):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    train = law.scene(seed, 0, ordinary=True)
    v0 = next(iter(train.values()))
    empty = r.prepare(net, SimpleNamespace(x=torch.zeros_like(v0.x)))
    estimates, theta, table = ts.train_maps(train, law.evidence(seed, 0))
    batches, y = rd.training(net, train, estimates, empty)
    prefixes = []
    for v in train.values():
        prefixes.extend([r.prepare(net, v)] * 2)
    if not all(
        torch.equal(b.clean, p.clean) for b, p in zip(batches, prefixes, strict=True)
    ):
        raise ArithmeticError("Mismatched training inputs")
    weights, _ = sp.heads(net, prefixes, batches, y)
    other = seed + 10000000
    aux = law.scene(other, 0, ordinary=True)
    est = ts.held(aux, law.evidence(other, 0), theta, table)
    gates = ts.calibration(net, aux, empty, est, weights)
    return {"seed": seed, "coefficients": export(net, theta, table, weights[1], gates)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(trial(SEED), sort_keys=True, indent=2, allow_nan=False))
