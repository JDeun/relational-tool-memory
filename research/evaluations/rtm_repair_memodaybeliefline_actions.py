"""R9131. One lookup per action. No hidden current map or test label used."""

import numpy as np
import rtm_repair_memodaybeliefline_data as data
import rtm_repair_memodayreflect_data as source
from rtm_repair_memodayreflect_linear import predict


def actions(fit, old, previous, obs, raw):
    eq = np.testing.assert_array_equal
    sign = previous["direction"][0]
    scores = np.stack([predict(x, fit, "internal") for x in raw["states"]])
    for tenant in range(2):
        key = (4 + 4 * sign[tenant], np.arange(64))
        eq(raw["states"][key], old["signed"][tenant])
        eq(scores[key], previous["scores"][0, 0, tenant])
    eq(raw["levels"], obs["levels"][0, :, 15])
    selected = 4 + sign[0] * raw["levels"].repeat(2, -1)
    eq(raw["states"][selected, np.arange(64)], raw["chosen"])
    # For each role the same site controls both translations of each rule.
    hard = 1 - 2 * obs["decision"].repeat(2, -1)
    scale = np.concatenate(
        [obs["levels"][..., None, :].repeat(2, -1), 4 * hard], axis=-2
    )
    lookup = 4 + sign * scale[..., None, :]
    pred = scores[lookup, np.arange(64)] > 0
    direct = previous["scores"][0, [7, 6]]
    adjusted = (hard[..., 0, None, None, :, None] * direct) > 0
    erased = np.broadcast_to(
        previous["pred"][0, 1].astype(bool), adjusted[..., 0, :, :, :].shape
    )
    return {"scores": scores, "internal": pred, "direct": adjusted, "erased": erased}


def report():
    return {
        "run": 9131,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9120, 9121, 9129, 9130)],
        "layout": "Nine scalar readouts per report. Actions by layout, regime, map, method, tenant, policy-language and report. Internal: soft, hard, line, guard, majority. Direct: depth 17 then 16 with hard inferred direction. Erased ignores memory.",
    }, actions(
        source.read(9119),
        source.read(9120),
        source.read(9121),
        data.read(9129),
        data.read(9130),
    )


if __name__ == "__main__":
    data.io.save(data.file(9131, "actions"), *report())
