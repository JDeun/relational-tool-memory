"""R9723. Check SQL transcripts, both spatial writes and projected sign flips."""

import numpy as np
import rtm_repair_memodayconfirmradius_data as m
from rtm_repair_memodayconfirmradius_seal import PREFIXES, sealed, select, split
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayhinge_verify import eq, geometry, observe, validate
from rtm_repair_memodaymatchedfit_verify import check_counts
from rtm_repair_memodaymatchedfit_verify import verify as verify_fit
from rtm_repair_memodayoddread_verify import verify as verify_projection
from rtm_repair_memodayprobepriority_verify import intervals


def verify_original(panel, bank, routes, seal, s, raws):
    ix, prior = observe(bank, seal, routes, 971701)
    labels = _labels(panel["index"], 971601).reshape(16, 16, 2)
    rows = []
    for i, raw in enumerate(raws):
        validate(seal["scores"][i], raw)
        rows.append(geometry(raw, panel, i))
    errors, direct, hooks = map(np.stack, zip(*rows, strict=True))
    return {
        "radErrors": errors,
        "errors": direct,
        "hooks": hooks,
        **check_counts(seal, s, ix, prior, bank, labels, hooks),
    }


def report():
    panel, bank, routes, bundle, s = map(m.read, (9716, 9717, 9718, 9721, 9722))
    groups = [split(m.read(n)) for n in (9719, 9720)]
    rows = []
    for i, method in enumerate((verify_original, verify_fit)):
        p, q = PREFIXES[2 * i : 2 * i + 2]
        raws = [g[i] for g in groups]
        base, signed = sealed(bundle, p), sealed(bundle, q)
        actual, projected = select(s, p), select(s, q)
        row = method(
            panel, bank, routes, base, actual, raws, *(() if i == 0 else (971601,))
        )
        other = verify_projection(
            panel, bank, signed, base, actual, projected, raws, row["hooks"], 971601
        )
        other["both"] = other["vsBase"] & other["internal"]
        rows.extend((row, other))
    cross = np.concatenate(
        (s["matched_context"][:, :, :1], s["original_context"]), axis=2
    )
    gain = (cross[:, :, :1] - cross).mean(-2).sum(-1)
    ci = intervals(cross)
    eq(s["crossGain"], gain)
    np.testing.assert_allclose(s["crossCi"], ci, atol=1e-10, rtol=0, equal_nan=False)
    trained = (
        (gain[:, :2, 1].min(1) >= 1)
        & (ci[:, :2, 1, 0].min(1) > 0)
        & (gain[:, 2, 1] >= -1)
    )
    eq(trained, s["trained"])
    out = {
        p + k: v for p, row in zip(PREFIXES, rows, strict=True) for k, v in row.items()
    }
    return m.meta(
        9723,
        [
            9329,
            9486,
            9590,
            9598,
            9619,
            9620,
            9621,
            9668,
            9703,
            9704,
            9705,
            *range(9716, 9723),
        ],
        "Replay, projection, matched training and all paired counts. Both requires beating the direct arms and off with and without projection.",
    ), {
        "reproduced": np.asarray(True),
        "trained": trained & rows[0]["hooks"] & rows[2]["hooks"],
        **out,
    }


if __name__ == "__main__":
    m.io.save(m.file(9723, "verify"), *report())
