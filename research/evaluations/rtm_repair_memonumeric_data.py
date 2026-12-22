"""R7656. Add a numerical input-to-output relation measured per candidate only."""

import ast
import re

import numpy as np
import rtm_repair_memoaux_data as prior

io, PINS, MODELS, WORLDS, prompt = (
    prior.io,
    prior.PINS,
    prior.MODELS,
    prior.WORLDS,
    prior.prompt,
)
ROWS, layouts = prior.ROWS, prior.layouts
REG = "381149d926f41e9ea4e1990470849ad598ca5dbf"
SOURCES = (*prior.SOURCES, 7641)
CENTERS = np.linspace(-8.0, 8.0, 33)
WIDTH = 10 * 4 * 2 * len(CENTERS)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memonumeric-{label}.json"


DEST = file(7656, "data")


def factories():
    from rtm_repair_memonumeric_order import factory as first
    from rtm_repair_memonumeric_other import factory as second

    return (*first(), *second())


def numeric_atoms(v):
    if isinstance(v, (list, tuple)):
        for a in v:
            yield from numeric_atoms(a)
    elif isinstance(v, dict):
        for a in v.values():
            yield from numeric_atoms(a)
    elif type(v) in (float, int):
        yield float(v)
    elif isinstance(v, str) and not re.search(r"[a-zA-Z]", v):
        for s in re.findall(r"[+-]?[0-9]+(?:[.][0-9]+)?", v):
            yield float(s)


def summaries(x):
    v = np.asarray(tuple(numeric_atoms(ast.literal_eval(x))), dtype=float)
    if not np.isfinite(v).all() or np.any(abs(v) > 1.0e50):
        raise ValueError("Nonfinite or out-of-range measurement")
    if not v.size:
        return None
    a = v[0]
    b = v[min(1, v.size - 1)]
    return np.array(
        [a, v[-1], v.sum(), v.mean(), b, v.min(), v.max(), np.ptp(v), a * b, a - b]
    )


def signed_log(v):
    return np.sign(v) * np.log1p(np.abs(v))


def numeric(x, y):
    before, after = summaries(x), summaries(y)
    if before is None or after is None:
        return np.zeros(WIDTH)
    out = after[:4, None]
    change = np.stack((signed_log(out - before), signed_log(out) - signed_log(before)))
    dist = (np.clip(change[..., None], -8, 8) - CENTERS) / 0.375
    vector = np.exp(-0.5 * dist**2).reshape(-1)
    return vector / np.linalg.norm(vector)


def extend(calls, position):
    if position.shape[:-1] != (*calls.shape[:-1], 2):
        raise ValueError("Missing option")
    v = np.stack([numeric(x, y) for x, a, b in calls.reshape(-1, 3) for y in (a, b)])
    return np.concatenate([position, v.reshape(*position.shape[:-1], WIDTH)], -1)


def report():
    hist = prior.prior.past()
    old = io.load(prior.prior.DEST, PINS[7623])
    dev = io.load(prior.DEST, PINS[7641])
    fresh = prior.panel(
        factories(), hist + [{"runs": dev["runs"].reshape(128, 2, 3)}], old
    )
    if set(fresh["names"]).intersection(dev["names"]):
        raise ValueError("Reused development task")
    position = fresh.pop("testPhi")
    split = fresh.pop("oldPhi").shape[-1]
    return {
        "run": 7656,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Use R7641 only for training. Sixteen new tool families, four tasks each. First eight order and symbol tasks, last eight quantitative. Three channels for raw, position and numerical change.",
    }, dict(
        **fresh,
        **layouts(),
        general=dev["general"],
        train=dev["runs"],
        baseWidth=np.array(split),
        oldPhi=position,
        testPhi=extend(fresh["runs"], position),
        trainPhi=extend(dev["runs"], dev["testPhi"]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
