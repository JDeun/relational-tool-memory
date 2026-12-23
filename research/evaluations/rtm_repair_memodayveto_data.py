"""R8490. Freeze learned vetoes on historical panels and a new two-probe panel."""

import numpy as np
import rtm_repair_memodaythird_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
NAMES, FIELDS, panel, attenuation = (
    first.NAMES,
    first.FIELDS,
    first.panel,
    first.attenuation,
)
REG = "5c7165dd77db2d142d3161bc690caf1b4dda697e"
TEST = (849003, *first.TEST[1:])


def file(n, label):
    if n not in range(8490, 8497) or label != NAMES[n - 8490]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayveto-{label}.json"


def read(n):
    if n not in range(8490, 8497):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8490]), PINS[n])


HISTORICAL = (8476, 8478, 8479, 8481, 8483, 8485, 8486, 8488)


def examples(model, features):
    """Keep only disagreements with one correct answer from each past panel."""
    import rtm_repair_memodayrepeat_data as repeat

    parts = {(j, k): [] for j in range(3) for k in range(3)}
    for source, base in ((first, 8476), (repeat, 8483)):
        old = source.read(base)
        raw = source.read(base + 2 + model)
        target = source.read(base + 5)["target"]
        x3, x2 = raw["slots"][[0, 3]].reshape(2, -1, 4, 11)
        for (j, k), blocks in parts.items():
            two = raw["logits"][j, :, 4 * k + 3]
            three = raw["logits"][j, :, 4 * k]
            repaired = three.argmax(1) == target
            decisive = (two.argmax(1) == target) ^ repaired
            if (decisive & ~old["selected"][0]).any():
                raise AssertionError("Decision outside the query budget")
            x = features(
                two[decisive],
                three[decisive],
                x2[decisive],
                x3[decisive],
                old["gate"][decisive],
            )
            blocks.append((x, repaired[decisive]))
    for (j, k), blocks in parts.items():
        x, y = (np.concatenate(values) for values in zip(*blocks, strict=True))
        yield j, k, x, y


def report():
    from rtm_repair_memodayveto_layer import features, fit

    weights = np.empty((2, 3, 3, 3, 15))
    counts = np.empty((2, 3, 3, 2), dtype=np.int64)
    for model in range(2):
        for j, k, x, y in examples(model, features):
            weights[model, j, k] = fit(x, y)
            counts[model, j, k] = np.bincount(y.astype(int), minlength=2)
    info, arrays = first.prepare(TEST, 8490, REG)
    info["sources"].extend(PINS[n] for n in HISTORICAL)
    info["layout"] += (
        " Only the first mask will be executed. Historical fits by model, seed, reader (internal, external, direct), rule (full, confidence, memory), intercept then slopes. Counts are damage, repair."
    )
    return info, dict(arrays, weights=weights, fitCounts=counts)


if __name__ == "__main__":
    io.save(file(8490, "data"), *report())
