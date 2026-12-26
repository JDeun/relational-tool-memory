"""R8909. Source isolation and correction in a shared two-task cache."""

import numpy as np
import rtm_repair_memodaytwoslot_data as data
import rtm_repair_memodayvalve_data as valve
from rtm_repair_memodayonestate_score import _codes

SEED = 890405
SHAPE = (2, 64, 5, 4, 4)


def _select(pred, codes):
    """Choose one two-task instruction per policy for all four requests."""
    return np.take_along_axis(pred, codes[None, :, None, None, None], axis=3).squeeze(3)


def _paired(opposite, correct):
    """Keep both tasks, languages and all requests together for each question pair."""
    positions = (opposite[:, :, 0] - opposite[:, :, 3]) / 512
    counts = correct.sum(-1)
    outcomes = (counts[:, :, :1] - counts[:, :, [5, 2, 1, 4]]) / 256
    diff = np.concatenate((positions[:, :, None], outcomes), axis=-1)
    groups = diff.reshape(2, 2, 16, 2, 5).sum((1, 3))
    draws = np.random.default_rng(SEED).integers(16, size=(4096, 16))
    samples = groups[:, draws].sum(2)
    ci = np.moveaxis(np.quantile(samples, (0.025, 0.975), axis=1), 0, -1)
    return groups.sum(1), ci


def _interventions(pred, reports):
    # Product uses the high bit and sport uses the low bit. Put the current
    # task's instruction first so both tasks share the same comparison axes.
    grid = pred.reshape(2, 64, 5, 2, 2, 4)
    own_first = np.concatenate((grid[:, :32], grid[:, 32:].swapaxes(3, 4)), axis=1)
    follows = own_first == reports.transpose(0, 2, 1)[None, :, None, :, None]
    joint = follows.all(3)
    conflict = (reports[..., 0] != reports[..., 1])[None, :, None, None]
    opposite = follows[..., 0, 1, :].sum(-1) + follows[..., 1, 0, :].sum(-1)
    return opposite, {
        "opposite": opposite.sum(1),
        "joint": joint.sum((1, 3, 4)),
        "conflictJoint": (joint & conflict).sum((1, 3, 4)),
        "otherChanged": (own_first[..., 0, :] != own_first[..., 1, :]).sum((1, 3, 4)),
    }


def summarize(raw, choice, lock, direct, truth):
    choice = _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    target = _codes(truth["target"], (64, 4), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    if not (
        np.sort(2 * reports[..., 0] + reports[..., 1], axis=1) == np.arange(4)
    ).all():
        raise ValueError("Expected all four report pairs per policy")
    pred = _codes(lock["pred"], SHAPE, 2)
    common = _codes(lock["common"], SHAPE, 2)
    direct = _codes(direct, (2, 64, 2, 4), 2)
    codes = np.tile(2 * choice[:32] + choice[32:], 2)
    selected = _select(pred, codes)
    chosen = reports[p, :, choice]
    old = np.where(choice[None, :, None], direct[:, :, 1], direct[:, :, 0])
    observed = np.concatenate((selected, old[:, :, None]), axis=2)
    correct = observed == target[None, :, None]
    hits = correct.sum((1, 3))
    shared = _select(common, codes)
    opposite, effects = _interventions(pred, reports)
    delta, ci = _paired(opposite, correct)

    route = _codes(lock["route"], (2, 32, 20, 2), 2)
    instructions = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    route_hits = (route[:, :, :8].reshape(2, 32, 2, 4, 2) == instructions).sum(
        (1, 3, 4)
    )
    rebuild = _codes(lock["rebuild"], (2, 64, 3, 4), 2)
    rebuilt, flipped, restored = np.moveaxis(rebuild, 2, 0)
    original_match = (rebuilt == selected[:, :, 0]).sum((1, 2))
    flip_match = (flipped == _select(pred, codes ^ 2)[:, :, 0]).sum((1, 2))
    restored_match = (restored == rebuilt).sum((1, 2))
    sports_changed = (flipped[:, 32:] != rebuilt[:, 32:]).sum((1, 2))
    labels = _codes(np.stack([r["arithmetic"] for r in raw]), (2, 64))
    np.testing.assert_array_equal(labels[0], labels[1])
    math = _codes(lock["arithmetic"], (2, 64, 20))
    math_hits = np.stack(
        [(math[:, p, arm] == labels).sum(1) for arm in (16, codes, 4 + codes)], axis=1
    )
    passed = (
        (route_hits[:, 0] >= 248)
        & (effects["otherChanged"][:, 0] <= 5)
        & (effects["opposite"][:, 0] >= effects["opposite"][:, 3] + 24)
        & (ci[:, 0, 0] > 0)
        & (restored_match == 256)
        & (math_hits[:, 1] + 1 >= math_hits[:, 0])
    )
    unique = ((hits[:, :1] >= hits[:, [5, 2, 1, 4]] + 6) & (ci[:, 1:, 0] > 0)).all(1)
    return {
        "hits": hits,
        "fidelity": (observed == chosen[None, :, None]).sum((1, 3)),
        "commonHits": (shared == target[None, :, None]).sum((1, 3)),
        "commonFidelity": (shared == chosen[None, :, None]).sum((1, 3)),
        **effects,
        "routeHits": route_hits,
        "observedMatch": original_match,
        "flipMatch": flip_match,
        "restoredMatch": restored_match,
        "sportsChanged": sports_changed,
        "arithmeticHits": math_hits,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": unique,
    }


def report():
    ep, qwen, gemma, lock = map(data.read, range(8905, 8909))
    direct = valve.read(8898)["pred"][:, :, 0]
    return {
        "run": 8909,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8898, *range(8904, 8909))],
        "seed": SEED,
        "layout": (
            "Model, internal/explicit/external/swapped/neutral. Hits and fidelity "
            "append R8898 direct. Common uses the internal threshold. Opposite counts "
            "instruction adherence for codes 1 and 2 over 512. Joint over 512 and "
            "conflict joint over 256 require both current-task instructions correct. "
            "Other changes compare the two other-task settings over 512. Route hits "
            "over 256 for internal and explicit. Arithmetic neutral/internal/explicit. "
            "Restored compares to rebuilt observed. Paired differences are opposite "
            "internal minus swapped, then actual internal minus direct, external, "
            "explicit and neutral. Sixteen bilingual two-task clusters."
        ),
    }, summarize((qwen, gemma), ep["choice"], lock, direct, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8909, "score"), *report())
