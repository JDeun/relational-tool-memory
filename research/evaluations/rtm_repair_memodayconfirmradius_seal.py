"""R9721. Seal both sets of weights with and without sign projection."""

import numpy as np
import rtm_repair_memodayconfirmradius_data as m
import rtm_repair_memodaymatchedfit_data as fit
from rtm_repair_memodayhinge_seal import assemble as previous
from rtm_repair_memodaymatchedfit_seal import assemble
from rtm_repair_memodayoddread_seal import project

PREFIXES = ("original_", "originalOdd_", "matched_", "matchedOdd_")


def split(raw):
    current = {k: v for k, v in raw.items() if not k.startswith("old_")}
    old = {k[4:]: v for k, v in raw.items() if k.startswith("old_")}
    for k in ("x", "z", "prob", "lengths", "steps", "order", "odd_steps", "odd_order"):
        old[k] = current[k]
    return old, current


def select(data, prefix):
    return {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}


def report():
    policy = m.read(9718)
    groups = [split(m.read(n)) for n in (9719, 9720)]
    rows = {}
    for j, method in enumerate((previous, assemble)):
        base = np.stack([method(g[j]) for g in groups])
        odd = np.stack(
            [project(base[i], g[j]["prob"][0]) for i, g in enumerate(groups)]
        )
        for t, grid in enumerate((base, odd)):
            rows[PREFIXES[2 * j + t] + "scores"] = grid
    return m.meta(
        9721,
        [9718, 9719, 9720],
        "Two fits by two readouts on the same signed histories. Same controls except original arm 12 is midpoint, matched is transferPair. No outcomes.",
        original=m.ARMS,
        matched=fit.ARMS,
    ), {**rows, **{k: policy[k] for k in ("indices", "prior")}}


def sealed(bundle, prefix):
    return {
        "scores": bundle[prefix + "scores"],
        "indices": bundle["indices"],
        "prior": bundle["prior"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9721, "seal"), *report())
