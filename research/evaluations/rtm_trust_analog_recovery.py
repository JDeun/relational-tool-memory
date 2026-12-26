"""R1832. Separate recovery of uncorrupted predictions from final tool utility."""

import json

import numpy as np
import rtm_trust_analog_posterior_score as score
import torch

study, mem, grade = score.study, score.mem, score.grade
REF = "1f8da604a17f12a5486abf70d65bc41d8bf2107140c334dd22be0492014653a1"


def decompose(p, q, c, y):
    recovery = (p - c) ** 2 - (q - c) ** 2
    other = 2 * (y - c) * (q - p)
    total = (p - y) ** 2 - (q - y) ** 2
    np.testing.assert_allclose(total, recovery + other, atol=1e-14, rtol=0)
    return np.stack((recovery, other, total))


def terms(pair, y, e, cap, var, s, r, choices, lock):
    picks, h, yes, no = study.predict(s, cap, var, r)
    assert study.digest((h, yes, no)) == lock
    np.testing.assert_array_equal(picks, choices)
    corrected = np.take_along_axis(
        np.where(study.HIT, yes, no), picks[0, ..., None], axis=2
    )[..., 0]
    m, u, _, _ = mem.proj.components(*pair, e)
    clean = study.policy.strengths(s[0], cap)

    def response(i):
        def p(v):
            return m.ravel() + v * u[i].ravel()

        return decompose(p(h[..., 0]), p(corrected), p(clean), y.ravel())

    return (1 - e) * response(0) + e * response(1)


def summarize(v, sel, counts, ref, arm):
    result = {}
    for key, z in zip(("recovery", "alignment", "total"), v, strict=True):
        stat = grade.source.grade.compare(z[sel], counts)
        del stat["better"]
        result[key] = stat
    expected = ref[arm + "_prior"]["brier"] - ref[arm + "_value"]["brier"]
    assert abs(expected - result["total"]["gain"]) < 1e-12
    return result


def evaluate():
    path = mem.data.root / "rtm-autoresearch-1831-posterior.json"
    assert (
        mem.data.seal.sha(path) == REF and mem.data.seal.sha(study.PATH) == score.LOCK
    )
    assert (
        mem.data.seal.sha(study.trial.PATH) == study.LOCK
        and mem.data.seal.sha(mem.PATH) == study.trial.exp.LOCK
    )
    ref = json.loads(path.read_text())["panels"]
    panels = {k: {} for k in ref}
    counts = grade.source.grade.score.draws()
    rows, training = mem.inputs()
    with (
        np.load(study.PATH, allow_pickle=False) as a,
        np.load(study.trial.PATH, allow_pickle=False) as f,
        np.load(mem.PATH, allow_pickle=False) as b,
    ):
        for key, _, _, y, valid, _ in grade.prior.pools():
            pair = rows[key]
            raw = f[key]
            choices = a[key]
            hashes = a[key + "Hashes"]
            for i, (e, cap, var, probs) in enumerate(
                study.states(pair, rows["train"], training, b[key + "Index"])
            ):
                for j, r in enumerate(probs):
                    for n, arm in enumerate(study.trial.ARMS):
                        d = terms(
                            pair,
                            y,
                            e,
                            cap,
                            var,
                            raw[n],
                            r,
                            choices[i, j, n],
                            hashes[i, j, n],
                        )
                        for tag, pi in (
                            (("single", 0.0),)
                            if j == 0
                            else (("mixture", 0.5), ("clean", 1.0))
                        ):
                            v = [score.aggregate(x, pi) for x in d]
                            for phase, text in enumerate(("usual", "shifted")):
                                name = key + "_" + text
                                active = np.arange(256) // 128 == phase
                                panel = (
                                    panels[tag]
                                    .setdefault(name, {})
                                    .setdefault(str(e), {})
                                )
                                for part, mask in (
                                    ("matched", valid),
                                    ("mismatch", ~valid),
                                ):
                                    view = ref[tag][name][str(e)][part]
                                    panel.setdefault(part, {})[arm] = summarize(
                                        v, active & mask, counts, view, arm
                                    )
    return {"run": 1832, "reference": REF, "development": True, "panels": panels}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, indent=2, allow_nan=False))
