"""R9233. Audit each posterior from actual replies, then rescore each tenant."""

import numpy as np
import rtm_repair_memodaysoftgate_data as d
from rtm_repair_memodaygate_verify import _join, inn, orchestra
from rtm_repair_memodaylater_verify import _paired

eq = np.testing.assert_array_equal


def _probabilities(log, prior, plan, posterior, p):
    """No change map or grading label participates in reconstructing the five choices."""
    if (
        posterior.shape != (64, 4, 64, 2, 32)
        or p.shape != (64, 4, 64, 5, 32)
        or posterior.dtype != np.float64
        or p.dtype != np.float64
    ):
        raise ValueError("Invalid posterior or mixing weights")
    if log["order"].shape != (64, 32):
        raise ValueError("Expected all public orders")
    for field in ("bits", "sites"):
        eq(log[field][..., 0, :8], log[field][..., 1, :8])
    for i, order in enumerate(log["order"]):
        eq(np.sort(order), np.arange(32))
        inverse = np.empty(32, int)
        inverse[order] = np.arange(32)
        eq(p[i, :, :, 0], 0)
        for arm in (0, 1):
            bits = log["bits"][i, :, :, arm]
            sites = log["sites"][i, :, :, arm]
            used = 8 + arm
            eq(log["counts"][i, :, :, arm], used)
            if (
                not np.isin(bits[..., :used], (0, 1)).all()
                or np.any(sites[..., :used] < 0)
                or np.any(sites[..., :used] >= 32)
            ):
                raise ValueError("Invalid site or intervention response")
            key = np.packbits(bits[..., :8], axis=-1, bitorder="big")[..., 0]
            eq(bits[..., :8], prior["bits"][key])
            eq(sites[..., :8], order[prior["ranks"][key]])
            if arm == 0:
                eq(bits[..., 8], -1)
                eq(sites[..., 8], -1)
                ranked = prior["posterior"][key]
            else:
                if np.any(sites[..., 8:] == sites[..., :8]):
                    raise ValueError("Repeated ninth site")
                rank = inverse[sites[..., 8]]
                ranked = plan["after"][key, rank, bits[..., 8]]
            if not np.all((ranked >= 0) & (ranked <= 1)):
                raise ValueError("Invalid conditional probability")
            # Public site order is addressed through the inverse rank permutation.
            probs = ranked[..., inverse]
            eq(posterior[i, :, :, arm], probs)
            hard = np.round(probs, 12) > 0.5
            eq(log["decision"][i, :, :, arm], hard)
            eq(p[i, :, :, 1 + 2 * arm], hard)
            eq(p[i, :, :, 2 + 2 * arm], probs)


def _truth(bank, reference, labels):
    text = np.asarray(orchestra + inn).reshape(64, 5)
    eq(text[:, 0], bank["questions"])
    expected = _paired(
        922301, text[:, 1:], np.tile([1, 0, 1, 0], (64, 1)), bank["reports"]
    )
    eq(labels, expected)
    signs = _join(bank)
    eq(reference["direction"], signs)
    eq(reference["pred"], reference["scores"] > 0)
    select_b = (signs[0] < 0).astype(int)
    return expected[
        np.arange(64)[None, :, None], np.arange(4), select_b[..., None]
    ].reshape(2, 32, 8)


def _rescore(log, base, p, truth):
    """Score one history at a time. Only grading uses the realized changes."""
    weight, change = log["weight"], log["change"]
    if (
        weight.shape != (64, 32)
        or not np.isin(weight, (1, 9)).all()
        or not (weight.sum(1) == 64).all()
        or change.shape != (64, 4, 64, 32)
        or not np.isin(change, (0, 1)).all()
    ):
        raise ValueError("Invalid public demand or change map")
    counts = np.zeros((64, 4, 4, 5, 2))
    for i, w in enumerate(weight):
        # Each tenant has eight reports at a site. An actual reversal switches
        # to the other tenant's targets even when the two reports agree.
        q = p[i, ..., None]
        for tenant in (0, 1):
            true = truth[change[i] ^ tenant, np.arange(32)][:, :, None]
            for method, values in enumerate(base):
                mixture = (1 - q) * values[tenant] + q * values[1 - tenant]
                hits = ((mixture > 0) == true).sum(axis=(1, 4))
                prob = np.clip(0.5 + 0.5 * mixture, 0, 1)
                losses = np.square(prob - true).sum(axis=(1, 4))
                counts[i, :, method, :, 0] += hits @ w
                counts[i, :, method, :, 1] += losses @ w
    # 64 maps per regime. Divide total demand 64 by two to give 32 sites.
    counts /= 128
    counts[..., 1] /= 512
    return counts


def _contrasts(main):
    changes = []
    for blend in (4, 2):
        changes.extend(
            (
                main[..., blend, 0] - main[..., blend - 1, 0],
                main[..., blend - 1, 1] - main[..., blend, 1],
            )
        )
    return np.stack(changes, axis=-1), main[..., :1, 4, 0] - main[..., 1:, 4, 0]


def _bounds(samples):
    ordered = np.sort(samples, axis=0)
    return np.stack(
        (
            (5 * ordered[102] + 3 * ordered[103]) / 8,
            (3 * ordered[3992] + 5 * ordered[3993]) / 8,
        ),
        axis=-1,
    )


def check(prior, plan, log, bank, reference, labels, data, policy, score):
    _probabilities(log, prior, plan, data["posterior"], policy["p"])
    truth = _truth(bank, reference, labels)
    base = reference["scores"][0, [0, 1, 4, 5]].reshape(4, 2, 32, 8)
    if not np.isfinite(base).all() or policy["base"].dtype != np.float64:
        raise ValueError("Expected finite double-precision base responses")
    eq(policy["base"], base)
    observations = _rescore(log, base, policy["p"], truth)
    histories = observations[:, :3].mean(axis=1)
    primary = histories.mean(0)
    effect, advantage = _contrasts(primary)
    # One resampling unit keeps all three main worlds, methods and outputs.
    draws = np.random.default_rng(923201).integers(64, size=(4096, 64))
    freq = np.stack([np.bincount(row, minlength=64) for row in draws])
    estimates = (freq @ histories.reshape(64, -1) / 64).reshape(-1, 4, 5, 2)
    changes, deltas = _contrasts(estimates)
    ci, adv_ci = _bounds(changes), _bounds(deltas)
    stats = {
        "primary": primary,
        "exceptions": observations[:, 3].mean(0),
        "effect": effect,
        "advantage": advantage,
        "ci": ci,
        "advCI": adv_ci,
    }
    for name, value in stats.items():
        if score[name].shape != value.shape or score[name].dtype.kind != "f":
            raise ValueError(f"Invalid metric {name}")
        np.testing.assert_allclose(
            score[name], value, rtol=1e-12, atol=1e-10, equal_nan=False, err_msg=name
        )
    adopt = effect[0, 0] >= 1 and ci[0, 0, 0] > 0 and effect[0, 1] >= 0
    calibration = effect[0, 1] >= 0.001 and ci[0, 1, 0] > 0 and effect[0, 0] >= -0.5
    candidate = adopt and np.all(advantage >= 8) and np.all(adv_ci[:, 0] > 0)
    flags = {"adopt": adopt, "calibration": calibration, "candidate": candidate}
    for name, flag in flags.items():
        if score[name].shape != () or score[name].dtype.kind != "b":
            raise ValueError(f"Invalid flag {name}")
        eq(score[name], flag)
    return {
        "reproduced": np.asarray(True),
        "ci": ci,
        "advCI": adv_ci,
        **{k: np.asarray(v) for k, v in flags.items()},
    }


def report():
    stages = (9128, 9134, 9214, 9223, 9227, 9230, 9231, 9232)
    return {
        "run": 9233,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in stages],
        "layout": "Transcript-to-posterior verification, matched source choices, site-weighted score replay, mean clipped squared errors, history intervals and gates.",
    }, check(
        d.b.ninth.table.read(9128),
        d.b.ninth.read(9134),
        d.cap.read(9214),
        d.gate.read(9223),
        d.gate.read(9227),
        d.gate.pairing()[1],
        d.read(9230),
        d.read(9231),
        d.read(9232),
    )


if __name__ == "__main__":
    d.io.save(d.file(9233, "verify"), *report())
