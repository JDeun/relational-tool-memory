"""R8575. Separate a learned projection from nonlinear last-block replay."""

import numpy as np
import rtm_repair_memodayrank_data as data
from rtm_repair_memodayrank_grade import SEED, grade
from rtm_repair_memodayrank_text import bank
from rtm_repair_memodayscope_clock import summarize
from rtm_repair_memodayscope_score import diagnostic, difference, stack


def compare(pred, target):
    selected = pred[:, :, 14]
    proxy = pred[:, :, 20]
    fixed = pred[:, :, 18]
    first = selected == target
    second = proxy == target

    def count(x):
        return x.sum(axis=(-2, -1))

    out = difference(pred, target)
    out.update(
        proxyAgreement=(selected == proxy).mean(axis=(1, 2, 3)),
        proxyFix=count(first & ~second),
        proxyBreak=count(~first & second),
        reverseChange=count(pred[:, :, 0] != pred[:, :, 21]),
        staticChange=count(pred[:, :, 0] != fixed),
    )
    return out


def report():
    canonical = np.random.default_rng(data.SHUFFLE).permutation(256)
    np.testing.assert_array_equal(
        data.read(8570)["prompts"], np.asarray(bank())[canonical]
    )
    frozen = data.read(8574)
    pred = frozen["prediction"]
    out = grade(pred, data.read(8571)["test"], canonical)
    out.update(compare(pred, out["target"]))
    rows = [data.read(n) for n in (8572, 8573)]
    for key, v in stack(
        [diagnostic(x, pred[j, :, 0]) for j, x in enumerate(rows)]
    ).items():
        out["frozenParams" if key == "parameters" else key] = v
    out["learnedParams"] = np.asarray([np.prod(x["learned"].shape[-2:]) for x in rows])
    for k, v in stack([summarize(x) for x in rows]).items():
        out["cost_" + k] = v
    out["timedMismatch"] = frozen["timedMismatch"]
    out["timeValid"] = out["timedMismatch"] == 0
    direct = np.array([*range(3, 11), 19])
    out["bestDirect"] = direct[out["rate"][:, :, direct].argmax(-1)]
    return {
        "run": 8575,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8570, 8571, 8572, 8573, 8574)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "contrast": [
            "noSteer",
            "mlpWrite",
            "bestDirect",
            "off",
            "noEpisode",
            "noRelation",
            "static",
            "matched",
            "proxy",
        ],
        "timed": data.TIMED,
        "seeds": data.SEEDS,
        "bootstrap": [SEED, 856805],
        "layout": "Model then overall and paired. Fix and break compare source steering with the sign-only gate before writing. Separate counters for writing versus the same internal source. Timings from encoded states, not full request time.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8575, "score"), *report())
