"""R7753. Independent tasks for a bounded per-question residual."""

import numpy as np
import rtm_repair_memocontext_data as previous
import rtm_repair_memonumeric_data as prior
import rtm_repair_memosymmetry_data as base

io, PINS, MODELS, WORLDS, prompt = (
    prior.io,
    prior.PINS,
    prior.MODELS,
    prior.WORLDS,
    prior.prompt,
)
ROWS = prior.ROWS
REG = "322d3825ed7c55de4be4fa57bcd119a131dc930c"
SOURCES = (*previous.SOURCES, 7737, 7705, 7706, 7720, 7721, 7738, 7739)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoresidual-{label}.json"


DEST = file(7753, "data")


def factories():
    from rtm_repair_memoresidual_order import factory as first
    from rtm_repair_memoresidual_other import factory as second

    return (*first(), *second())


layouts = base.layouts
INJECT = np.array([16 * w + i for w in range(4) for i in (0, 3, 4, 9, 10, 15)])


def design(h, e):
    if (
        h.ndim != 2
        or len(h) != 1024
        or e.shape != (4, 1024, 2, 6)
        or not all(np.isfinite(v).all() for v in (h, e))
    ):
        raise ValueError("Invalid panel for residual training")
    h = h.astype(float)
    scale = np.linalg.norm(h, axis=1, keepdims=True)
    if not (scale > 0).all():
        raise ValueError("Empty query")
    x = (h / scale).reshape(64, 16, -1).mean(1)
    labels = 1 - 2 * (WORLDS[:, None, :] ^ ROWS[None, :, 2:4])
    cov = np.tanh(16 * e[..., 3:].astype(float)) * labels[..., None]
    return x, cov.reshape(4, 64, 16, 2, 3).mean((0, 2, 3))


def fit(panels):
    if len(panels) != 3:
        raise ValueError("Three earlier captures required")
    x, y = (np.vstack(z) for z in zip(*panels, strict=True))
    if len(x) != 192 or y.shape != (192, 3):
        raise ValueError("Incorrect training size")
    mean = x.mean(0)
    x = x - mean
    w = x.T @ np.linalg.solve(x @ x.T + 0.125 * np.eye(len(x)), y - y.mean(0))
    return mean, w


def calibration():
    out = {}
    for j, name in enumerate(MODELS):
        panels = []
        for mod, n in (
            (previous.previous.previous, 7705),
            (previous.previous, 7720),
            (previous, 7738),
        ):
            r = io.load(mod.file(n + j, name), PINS[n + j])
            panels.append(design(r["h"], r["signals"]))
        out[f"center{j}"], out[f"coef{j}"] = fit(panels)
    return out


def report():
    joined = prior.prior.prior
    hist = joined.past()
    old = io.load(joined.DEST, PINS[7623])
    aux = io.load(prior.prior.DEST, PINS[7641])
    dev = io.load(prior.DEST, PINS[7656])
    recent = io.load(base.DEST, PINS[7671])
    factor = io.load(previous.previous.previous.previous.DEST, PINS[7686])
    polar = io.load(previous.previous.previous.DEST, PINS[7704])
    last = io.load(previous.previous.DEST, PINS[7719])
    context = io.load(previous.DEST, PINS[7737])
    history = hist + [
        {"runs": d["runs"].reshape(128, 2, 3)}
        for d in (aux, dev, recent, factor, polar, last, context)
    ]
    fresh = prior.prior.panel(factories(), history, old)
    if any(
        set(fresh["names"]).intersection(d["names"])
        for d in (aux, dev, recent, factor, polar, last, context)
    ):
        raise ValueError("Repeated task")
    position = fresh.pop("testPhi")
    split = fresh.pop("oldPhi").shape[-1]
    if split != dev["baseWidth"]:
        raise ValueError("Unexpected channel width")
    return {
        "run": 7753,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Question residuals fitted on R7704, R7719 and R7737 only. Observed and unseen inputs for 64 tool pairs and sixteen display orders.",
    }, dict(
        **fresh,
        **calibration(),
        **{k: v for k, v in layouts().items() if not k.startswith("train")},
        inject=INJECT,
        general=dev["general"],
        baseWidth=np.array(split),
        oldPhi=position,
        testPhi=prior.extend(fresh["runs"], position),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
