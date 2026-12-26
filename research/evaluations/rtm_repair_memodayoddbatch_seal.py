"""R9729. Preserve all per-request scores and timings before comparison."""

import numpy as np
import rtm_repair_memodayoddbatch_data as m


def report():
    plan = m.read(9726)
    rows = []
    for n in (9727, 9728):
        raw = m.read(n)
        for k, v in plan.items():
            np.testing.assert_array_equal(v, raw[k], strict=True)
        rows.append(raw)
    return m.meta(
        9729,
        [9726, 9727, 9728],
        "Model, repeat, phase, site, arm, then answer index or wall and CPU ns and extra CUDA bytes.",
        arms=m.TIMED,
    ), {**plan, **{k: np.stack([row[k] for row in rows]) for k in ("ns", "scores")}}


if __name__ == "__main__":
    m.io.save(m.file(9729, "seal"), *report())
