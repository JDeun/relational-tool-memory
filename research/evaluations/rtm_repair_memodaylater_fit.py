"""R9194. Fit bilingual readers using only the old training reports."""

import numpy as np
import rtm_repair_memodaylater_data as d
import rtm_repair_memodayreflect_linear as linear


def paths(raw):
    a, b, z = (raw[k].astype(float) for k in ("a", "b", "z20"))
    for layer in (20, 18):
        yield f"internal{layer}", raw[f"h{layer}"], True
    for layer in (17, 18, 20):
        yield f"direct{layer}", (raw[f"z{layer}"],) * 2, False
    yield "selected", tuple(np.concatenate((z, v), axis=2) for v in (a, b)), True
    yield "joint", (np.concatenate((a, b, z), axis=2),) * 2, False
    delta = (a - b) * 0.5
    yield "late", (z + delta, z - delta), True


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
        "run": 9194,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9192, 9193)],
        "layout": "Two language-specific ridge fits per reader. Shared signs weigh half each. Source-specific controls each use all training pairs.",
    }, fit(d.read(9193), d.read(9192)["labels"])


if __name__ == "__main__":
    d.io.save(d.file(9194, "fit"), *report())
