"""R978. Attribute the change in paired forecasts to gained and lost evidence."""

import json

import numpy as np
import rtm_recovery_verification_score as source
import rtm_twin_effect as effect
import torch

run, b = source.run, source.b


def paired(x):
    return np.asarray(x).reshape(2, 4, 16, -1).swapaxes(0, 1)


def compare(parts, different, baseline, expected):
    c, e, visible, direction = parts["normal"]
    old_c, old_e, old_visible, old_direction = parts[baseline]
    groups = {
        "gained": different & visible & ~old_visible,
        "lost": different & ~visible & old_visible,
        "both": different & visible & old_visible,
        "neither": different & ~visible & ~old_visible,
        "same": ~different,
    }
    np.testing.assert_array_equal(sum(m.astype(int) for m in groups.values()), 1)
    total = effect.interval(old_c - c + old_e - e)
    for k in ("gain", "bounds"):
        np.testing.assert_allclose(total[k], expected[k], rtol=0, atol=1e-12)

    def votes(x, m):
        return [int((x[m] > 0).sum()), int((x[m] < 0).sum()), int((x[m] == 0).sum())]

    stats = {
        k: {
            "pairs": int(mask.sum()),
            "rightWrongTie": votes(direction, mask),
            "controlRightWrongTie": votes(old_direction, mask),
            "effect": effect.interval(np.where(mask, old_e - e, 0.0)),
        }
        for k, mask in groups.items()
    }
    common = effect.interval(old_c - c)
    assert (
        abs(
            common["gain"]
            + sum(s["effect"]["gain"] for s in stats.values())
            - total["gain"]
        )
        < 1e-12
    )
    return {"common": common, "total": total, "groups": stats}


def report():
    prior = json.loads(
        (
            source.policy.base.root / "rtm-autoresearch-977-verification.json"
        ).read_bytes()
    )
    lock = b.fresh.read(source.policy.archive)
    assert source.trial.digest(lock) == source.DIGEST == prior["inputs"]
    doc, key = run.published()
    assert lock["source"] == key
    y = paired(
        [
            run.signed.decode(
                v,
                doc["entries"][str(v)],
                b.fresh.read(run.target(v)),
                key,
                run.twins.active,
            )[0][:16]
            for v in run.versions
        ]
    )
    different = y[:, 0] != y[:, 1]
    assert different.sum() == 451
    parts = {}
    for name in ("normal", "original", "value"):

        def read(field, name=name):
            return paired(
                [[row[name][field] for row in group] for group in lock["sets"]]
            )

        first = source.divergence(read("steps"), read("replies"))
        visible = np.arange(64) >= first[..., None]
        p = read("p")
        np.testing.assert_array_equal(p[:, 0][~visible], p[:, 1][~visible])
        c, e, _, direction = effect.decompose(p, y)
        parts[name] = c, e, visible, direction
        assert (different & visible).sum() == prior["policies"][name]["covered"]
        assert abs((c + e).mean() - prior["policies"][name]["brier"]) < 1e-12
    return {
        "run": 978,
        "newTargets": 0,
        "inputs": source.DIGEST,
        "vs": {
            k: compare(parts, different, k, prior["vs"][k]["all"])
            for k in ("original", "value")
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
