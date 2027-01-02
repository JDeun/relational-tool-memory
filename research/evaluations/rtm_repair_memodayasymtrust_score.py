"""R9734. Compare the cost of wrong edits and missed edits separately from answers."""

import numpy as np
import rtm_repair_memodayasymtrust_data as m
from rtm_repair_memodayfocuspair_data import labels
from rtm_repair_memodayhinge_score import contexts
from rtm_repair_memodaytwinnative_score import contrasts


def decision(old, truth, ix):
    source = (ix[..., 1, :] % 3).astype(int) - 1
    if source.shape != (3, 512, 3, 2, 32) or not np.isin(source, (-1, 1)).all():
        raise ValueError("Missing hard source")
    switch = source != old[:, None, None, :]
    changed = (truth != old[:, None, :])[:, None, :, :]
    fp = (switch & ~changed).sum(-1).mean(-1)
    fn = (~switch & changed).sum(-1).mean(-1)
    loss = 3 * fp + fn
    delta = loss[[0, 2]] - loss[1]
    picks = np.random.default_rng(973401).integers(512, size=(4096, 512))
    draws = np.stack([v[picks].mean(1) for v in delta])
    ci = np.quantile(draws, [0.025, 0.975], axis=1).transpose(1, 2, 0)
    return {
        "falseEdits": fp.mean(1),
        "missed": fn.mean(1),
        "loss": loss.mean(1),
        "reduction": delta.mean(1),
        "ci": ci,
        "cheaper": np.asarray((delta.mean(1) > 0).all() and (ci[..., 0] > 0).all()),
    }


def report():
    bank, seal = m.read(9732), m.read(9733)
    ix = seal["indices"]
    np.testing.assert_array_equal(ix[..., :2, :], ix[..., 2:, :])
    results = decision(bank["old"], bank["truth"], ix)
    panels = (m.prev.prev.read(9693), m.prev.read(9716))
    rows = []
    for j, panel in enumerate(panels):
        y = labels(panel["index"]).reshape(16, 16, 2)
        grid = seal["scores"][j][:, np.arange(15) % 8]
        rows.append(
            np.concatenate(
                [
                    contexts(grid, ix[k], ix[k], bank["truth"], y)[0][:, :, :8]
                    for k in (1, 0, 2)
                ],
                axis=2,
            )
        )
    ct = np.stack(rows)
    gain, band = contrasts(ct)
    results.update(
        {
            "context": ct,
            "mean": ct.sum(-1).mean(-1),
            "gain": gain,
            "band": band,
            "retained": (gain[..., 8] >= -1).all(-1),
        }
    )
    return m.meta(
        9734,
        [9693, 9716, 9732, 9733],
        "Cost rows half, three quarters, historical. Reduction uses half and historical as references. Answer rows per panel and model use eight arms each, first three quarters then half then historical.",
        sourceSeed=973401,
        languageSeed=946101,
    ), results


if __name__ == "__main__":
    m.io.save(m.file(9734, "score"), *report())
