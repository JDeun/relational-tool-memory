"""R9731. Recompute scheduling and all comparisons on unsummarized data."""

import numpy as np
import rtm_repair_memodayoddbatch_data as m
from rtm_repair_memodayoddbatch_audit import audit


def report():
    ix = m.prev.read(9718)["indices"]
    grids = m.prev.read(9721)["originalOdd_scores"]
    saved = m.read(9729)
    s = m.read(9730)
    rows = []
    for i in range(2):
        raw = m.read(9727 + i)
        for k, v in raw.items():
            np.testing.assert_array_equal(
                v, saved[k][i] if k in ("scores", "ns") else saved[k], strict=True
            )
        rows.append(audit(raw, ix, grids[i]))
    seen = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if s.keys() != seen.keys():
        raise ValueError("Unexpected timing field")
    for k, v in seen.items():
        if k == "p95Ms":
            np.testing.assert_allclose(v, s[k], atol=1e-12, rtol=1e-12, strict=True)
        else:
            np.testing.assert_array_equal(v, s[k], strict=True)
    return m.meta(
        9731,
        [9718, 9721, *range(9727, 9731)],
        "Independent order, score, phase, tail timing and resource verification.",
    ), {"reproduced": np.asarray(True), **seen}


if __name__ == "__main__":
    m.io.save(m.file(9731, "verify"), *report())
