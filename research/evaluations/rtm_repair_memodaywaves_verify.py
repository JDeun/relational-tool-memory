"""R9111. Check two-round addresses, exact risks, and per-policy decisions."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaydoublecheck_verify as serial
import rtm_repair_memodaywaves_math as theory
import rtm_repair_memodaywaves_policy as data
from rtm_repair_memodaywaves_audit import audit


def verify(raw, fit, panel, truth, summary, control):
    equal = np.testing.assert_array_equal
    past = raw["past"]
    equal(panel["direction"][0, 0] > 0, past)
    if raw["change"].shape != (256, 3, 2, 64) or raw["transcript"].shape != (
        256,
        3,
        2,
        4,
        8,
        2,
    ):
        raise ValueError("Expected all registered configurations")
    audit(raw, past)
    known = serial._audit_table(fit)
    for ix in np.ndindex(256, 3, 2):
        rebuilt = serial._route(
            raw["groups"][ix[0]], raw["transcript"][ix], past, raw["change"][ix], known
        )
        equal(raw["serial"][ix], rebuilt)
    decisions = np.concatenate([raw["serial"], raw["decision"]], axis=-2)
    miss = decisions != raw["change"][..., None, :]
    equal(miss.sum(-1), summary["errors"])
    target = truth == past[:, None]
    correct = (panel["pred"][0, [1, 4, 0]] == np.stack([target, ~target])).sum((1, 3))
    count = np.where(miss[..., None, :], 8 - correct, correct).sum(-1)
    equal(count, summary["hits"])
    equal(count[..., 2], np.full((256, 3, 2, 12), 256))
    loss = (count[..., :1, 0] - count[..., 5:, 0]).sum(2)
    equal(loss.mean(0) / 2, summary["loss"])
    rng = np.random.default_rng(911005)
    freq = np.stack(
        [np.bincount(rng.choice(256, 256), minlength=256) for _ in range(4096)]
    )
    sorted_delta = np.sort((freq @ loss.reshape(256, 21)).reshape(-1, 3, 7), axis=0)
    endpoints = []
    for q in (1, 39):
        i, r = divmod(4095 * q, 40)
        endpoints.append(
            ((40 - r) * sorted_delta[i] + r * sorted_delta[i + 1]) / (40 * 512)
        )
    ci = np.stack(endpoints, -1)
    np.testing.assert_allclose(summary["ci"], ci, rtol=0, atol=1e-12)
    risk = theory.risks()
    for idx in np.ndindex(risk.shape):
        if risk[idx] != Fraction(int(summary["num"][idx]), int(summary["den"][idx])):
            raise ValueError("Path enumeration differs from closed form")
    expected = risk.sum(1) / 2
    equal(expected.astype(float), summary["expected"])
    equal(expected.astype(float) - control["expected"][:, 0:1], summary["extra"])
    waits = theory.rounds()
    equal(waits, summary["waits"])
    optimum = Fraction(serial._bellman((0,) * 8)[0], 2 * 4**9)
    gate = (
        expected[0, -1] <= optimum + Fraction(1, 8)
        and loss[:, 0, -1].sum() <= 3 * 512
        and ci[0, -1, 1] <= 3
        and waits[2, -1] <= 4
    )
    equal(gate, summary["passed"])
    return {
        "reproduced": np.array(True),
        "passed": np.array(gate),
        "ci": ci,
        "waits": waits,
    }


def report():
    from rtm_repair_memodaycheckcost_measure import read

    return {
        "run": 9111,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9075, 9078, 9093, 9104, 9109, 9110)],
        "layout": "Audit the diagnostic addresses and actions in all layouts, frequency-weighted intervals, exact independent and common errors, and the fixed width-seven criterion.",
    }, verify(
        data.read(9109),
        data.base.read(9093),
        data.base.prev.read(9078),
        data.base.prev.labels(),
        data.read(9110),
        read(9104),
    )


if __name__ == "__main__":
    data.io.save(data.file(9111, "verify"), *report())
