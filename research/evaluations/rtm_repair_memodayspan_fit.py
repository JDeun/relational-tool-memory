"""R9208. Train a single span reader and six direct readouts only on the earlier training pairs."""

import numpy as np
import rtm_repair_memodayreflect_linear as linear
import rtm_repair_memodayspan_data as d


def paths(raw):
    yield "internal", raw["h"], True
    for depth in (16, 17):
        yield f"direct{depth}", (raw[f"z{depth}"],) * 2, False
    x, z = raw["x"].astype(float), raw["z17"].astype(float)
    spans = tuple(raw[k].astype(float) for k in ("a", "b"))
    yield "pooled", spans, True
    yield "concat", tuple(np.concatenate((x, r), axis=-1) for r in spans), True
    size = 2 * np.linalg.norm(x, axis=2, keepdims=True)
    delta = tuple(
        r * (size / np.maximum(1e-12, np.linalg.norm(r, axis=2, keepdims=True)))
        for r in spans
    )
    yield "input", tuple(x + v for v in delta), True
    yield "late", tuple(z + v for v in delta), True


def fit(raw, labels):
    y = 2.0 * labels - 1
    heads = {}
    for key, x, shared in paths(raw):
        if shared:
            heads.update(
                linear.fit(
                    np.vstack(x), np.vstack((y[..., 0], y[..., 1])), key, copies=2
                )
            )
        else:
            for j, suffix in enumerate("AB"):
                heads.update(linear.fit(x[j], y[..., j], key + suffix))
    return heads


def report():
    return {
        "run": 9208,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9192, 9207)],
        "layout": "Two language-specific ridge fits per reader. Shared signs weigh half each. Source-specific controls each use all training pairs.",
    }, fit(d.read(9207), d.prev.read(9192)["labels"])


if __name__ == "__main__":
    d.io.save(d.file(9208, "fit"), *report())
