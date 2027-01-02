"""R9067. Form matched readouts for the three selectors from recorded model data."""

import numpy as np
import rtm_repair_memodayanchorvote_data as data


def policy(obs, plan, raw):
    selected = raw["chosen"]
    if (
        selected.shape != (4, 3, 64, 4)
        or not np.isin(selected, np.arange(-1, 128)).all()
    ):
        raise ValueError("Invalid selected slot")
    ok = (plan["pools"][:, None, :, None, :] == selected[..., None]).any(-1)
    if np.any((selected >= 0) & ~ok) or not np.all(raw["latency"] > 0):
        raise ValueError("Unavailable slot or missing evaluation")
    eq = np.testing.assert_array_equal
    eq(selected[0], selected[-1])
    eq(raw["checks"][:, 1], np.zeros(2))
    eq(raw["checks"][:, 0], np.sum(selected[1, :2, :2] >= 0, axis=(1, 2)))
    eq(raw["general"][:, 0], np.zeros(24))
    eq(raw["used"].shape, (24,))
    base, inner, previous = raw["scores"].astype(float).transpose(1, 0, 2, 3)
    new, old, lex = selected.transpose(1, 0, 2, 3)
    for choice, value in ((new, inner), (old, previous)):
        eq(value[choice < 0], base[choice < 0])
    eq(inner[new == old], previous[new == old])
    refs = np.vstack((raw["refs"], obs["oldrefs"])).astype(float)
    means = np.r_[-0.5 * refs.mean(1), 0.0]
    lang = np.arange(128) % 2
    c = (
        np.vstack((raw["pairs"], obs["oldpairs"])).astype(float).mean(1)
        - obs["origin"][lang]
    )
    direction = obs["coef"].astype(float) / obs["scale"]
    proj = np.r_[-0.5 * (c * direction[lang]).sum(-1), 0.0]
    path = (
        base,
        inner,
        base + means[new],
        base + proj[new],
        previous,
        base + means[old],
        base + means[lex],
        base + means[plan["address"][:, :, None]],
    )
    scores = np.stack(path, axis=1)
    eq(scores[0], scores[3])
    return {
        "pred": (scores > 0).astype(np.int64),
        "scores": scores,
        "generalKL": raw["general"][:, 1].mean(),
        "generalUses": np.asarray(np.count_nonzero(raw["used"] >= 0)),
        "topChanges": np.asarray(
            np.count_nonzero(raw["general"][:, 2] != raw["general"][:, 3])
        ),
    }


def report():
    return {
        "run": 9067,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(9064, 9067)],
        "arms": data.ARMS,
        "layout": "Clean, swapped, removed, restored. New and previous internal paths use measured Qwen scores. Direct controls use unedited model scores and the same references.",
    }, policy(*(data.read(n) for n in range(9064, 9067)))


if __name__ == "__main__":
    data.io.save(data.file(9067, "policy"), *report())
