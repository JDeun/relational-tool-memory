"""R8886. Verify clean diagnostic probes and policy-level repair bounds."""

import numpy as np
import rtm_repair_memodaybulletin_data as bulletin
import rtm_repair_memodayproofread_data as data
import rtm_repair_memodayridgegate_data as ridge
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayridgegate_verify import compare, groups, panel
from rtm_repair_memodayserve_verify import _percentile
from rtm_repair_memodaytransfer_check import _orders

eq = np.testing.assert_array_equal
P = np.arange(64)


def evidence(lock, original, choice, weights, truth):
    """Recreate query selection, then the hidden diagnostic offers without SQL."""
    _check(choice, (64,), "choice", codes=2)
    eq(lock["choice"], choice)
    priority = weights[groups(original)]
    eq(lock["priority"], priority)
    tie = np.random.default_rng(888401)
    pick = np.zeros(64, dtype=bool)
    for start in range(0, 64, 8):
        pick[min(start + tie.permutation(8), key=priority.__getitem__)] = True
    eq(lock["selected"], pick, err_msg="selected")

    rng = np.random.default_rng(bulletin.SEED)
    old, changed = np.stack([rng.permutation(8) // 4 for _ in range(16)]).reshape(2, 64)
    source = old.copy()
    source[changed == 1] ^= rng.integers(2, size=32)
    eq(source, truth["source"])
    eq(changed, original["changed"])
    history = _orders(rng, 2)
    receipt = old[:, None] ^ (rng.random((64, 2)) < 0.2)
    eq(original["histories"][..., :2], history)
    eq(
        original["histories"][..., 2],
        np.take_along_axis(history, receipt[..., None], 2)[..., 0],
    )
    _orders(rng, 4)  # Unused future offers precede the diagnostic order.
    diagnostic = _orders(rng, 1)[:, 0]
    probe = np.full((64, 3), -1, dtype=np.int64)
    probe[pick, :2] = diagnostic[pick]
    probe[pick, 2] = diagnostic[pick, source[pick]]
    eq(lock["probe"], probe, err_msg="probe")
    eq(lock["corrected"], np.where(pick, source, choice), err_msg="corrected")
    eq(truth["target"], truth["truth"][P, :, source])


def verify_responses(responses, fit, choice):
    """Recover both trained readings, then check the selected R8881 values."""
    pred, rebuilt = responses["pred"], responses["rebuild"]
    _check(pred, (2, 2, 64, 4, 2, 4), "responses", codes=2)
    _check(rebuilt, (2, 2, 64, 2, 4), "rebuild", codes=2)
    fixed = bulletin.read(8877)
    eq(pred[:, 0], fixed["pred"][:, :, :4])
    eq(rebuilt[:, 0], fixed["rebuild"])
    selected = ridge.read(8881)
    for model in (0, 1):
        raw = bulletin.read(8875 + model)
        values = np.empty((64, 4, 2, 4))
        reversal = np.empty((64, 2, 4))
        for method in range(4):
            logits = panel(raw, method)
            for lang in (0, 1):
                center, scale, w = (
                    fit[k][model, lang, method] for k in ("mean", "scale", "one")
                )
                if (scale <= 0).any():
                    raise ValueError("Invalid feature scale")
                values[lang::2, method] = ((logits[lang::2] - center) / scale) @ w
                if method == 2:
                    branches = (
                        raw["scores"][lang::2, 5:7]
                        .astype(np.float64)
                        .reshape(32, 2, 4, 4)
                    )
                    reversal[lang::2] = ((branches - center) / scale) @ w
        eq(pred[model, 1], values > 0, err_msg="trained reports")
        eq(rebuilt[model, 1], reversal > 0, err_msg="trained reversal")
        chosen = values[P, :, choice]
        np.testing.assert_allclose(
            selected["values"][model, :, 0], chosen, rtol=1e-10, atol=1e-10
        )
        eq(selected["pred"][model, :, 0], chosen > 0, err_msg="selected one")


def _stages(initial, corrected, source):
    # The eight rotations have the same one-policy marginals as independent
    # uniform selection per block. Each total is additive across the blocks.
    rows = [initial, corrected]
    rows.extend(np.where(P % 8 == k, source, initial) for k in range(8))
    return np.stack([*rows, source])


def _average(sums):
    return np.stack((sums[0], sums[1], sums[2:10].mean(0), sums[10]), axis=-1)


def analyze(pred, rebuilt, stages, target):
    # One source choice selects all four answers for a given policy.
    correct = pred == target[:, None, None, :]
    right = correct[P, :, stages]
    hits = _average(right.sum((1, 3)))
    improve = _average((right & ~right[0]).sum((1, 3)))
    harm = _average((~right & right[0]).sum((1, 3)))
    eq(hits, hits[:, :1] + improve - harm)
    best = correct.sum(3).max(2).sum(0)
    gains = (right[-1, :, 2].sum(1) - right[0, :, 2].sum(1)).reshape(32, 2).sum(1)
    ids = np.random.default_rng(888402).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(row, minlength=32) for row in ids])
    boot = np.sort(counts @ gains) / 256
    ci = np.array([_percentile(boot, q) for q in (0.025, 0.975)])
    return {
        "hits": hits,
        "improved": improve,
        "harmed": harm,
        "hindsight": best,
        "damagedMatch": (rebuilt[:, 0] == pred[P, 2, 1 - stages[0]]).sum(),
        "restoredMatch": (rebuilt[:, 1] == pred[P, 2, stages[0]]).sum(),
        "delta": gains.sum() / 256,
        "ci": ci,
        "passed": gains.sum() >= 6 and ci[0] > 0,
        "possible": best[2] >= hits[0, 3] + 6,
    }


def report():
    lock = data.read(8884)
    fit = ridge.read(8880)
    choice = bulletin.read(8874)["choice"]
    truth = bulletin.labels()
    evidence(lock, bulletin.read(8873), choice, fit["weight"], truth)
    responses = data.responses()
    verify_responses(responses, fit, choice)
    stages = _stages(choice, lock["corrected"], truth["source"])
    source_hits = _average((stages == truth["source"]).sum(1))
    rows = [
        analyze(
            responses["pred"][i, j], responses["rebuild"][i, j], stages, truth["target"]
        )
        for i, j in np.ndindex(2, 2)
    ]
    checks = {}
    for k in rows[0]:
        array = np.stack([r[k] for r in rows])
        checks[k] = array.reshape(2, 2, *array.shape[1:])
    checks.update(
        sourceHits=source_hits,
        sourcePass=np.asarray(source_hits[1] >= source_hits[2] + 2),
    )
    compare(data.read(8885), checks)
    return {
        "run": 8886,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (*range(8873, 8878), 8880, 8881, 8884, 8885)],
        "layout": "Independent clean probes, both trained interventions, exact uniform expected totals, and policy-level hindsight bounds.",
    }, {
        "reproduced": np.ones((2, 2), dtype=bool),
        **{k: checks[k] for k in ("sourcePass", "passed", "possible")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8886, "verify"), *report())
