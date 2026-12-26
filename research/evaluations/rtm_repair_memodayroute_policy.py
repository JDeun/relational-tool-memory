"""R8515. Freeze 36 choices on each history before unblinding any branch."""

import numpy as np
import rtm_repair_memodayroute_data as data
from rtm_repair_memodaymix_policy import evaluate as predict
from rtm_repair_memodayroute_grade import ROUTES
from rtm_repair_memodayroute_pack import unpack


def evaluate(data, base):
    public, observations, qwen, gemma = map(data.read, range(base, base + 4))
    out = []
    for branch in range(3):
        local = {k: v[branch] for k, v in observations.items()}
        inputs = {
            base: public,
            base + 1: local,
            base + 2: unpack(qwen, branch),
            base + 3: unpack(gemma, branch),
        }
        meta, arrays = predict(data, base, lookup=inputs.__getitem__)
        out.append(arrays)
    meta["routes"] = ROUTES
    meta["layout"] = (
        "Leading routing policy dimension on every array. " + meta["layout"]
    )
    return meta, {k: np.stack([v[k] for v in out]) for k in out[0]}


def report():
    return evaluate(data, 8511)


if __name__ == "__main__":
    data.io.save(data.file(8515, "policy"), *report())
