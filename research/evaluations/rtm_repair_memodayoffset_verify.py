"""R8812. Reconstruct the digit graph, holdouts and single-cache decisions."""

import numpy as np
import rtm_repair_memodayfactor_data as factor
import rtm_repair_memodayoffset_data as data
import rtm_repair_memodayonestate_data as prior
from rtm_repair_memodayfactor_verify import effects, outcomes
from rtm_repair_memodayonestate_verify import _check, _pick

eq = np.testing.assert_array_equal
_PAIRS = ((0, 0), (1, 2), (3, 4))


def _system(offers, scores):
    """Use directed source edges instead of sorted candidates or a design matrix."""
    _check(offers, (len(offers), 16, 2), "train", codes=8)
    _check(scores, (len(offers), 5, 16, 8), "trainScores")
    a, b = offers.reshape(-1, 2).T
    if np.any(a == b):
        raise ValueError("Repeated training digit")
    edges = np.zeros((8, 8), dtype=np.int64)
    np.add.at(edges, (a, b), 1)
    edges = edges + edges.T
    laplacian = np.diag(edges.sum(1)) - edges
    # Every connected component has one undetermined constant. Zero sum on
    # each component gives the minimum-norm solution, including isolated digits.
    connected = (edges > 0) | np.eye(8, dtype=bool)
    for k in range(8):
        connected |= connected[:, k, None] & connected[None, k, :]
    rhs = np.zeros((8, 3))
    for head, (i, j) in enumerate(_PAIRS):
        avg = (scores[:, i].astype(np.float64) + scores[:, j]) / 2
        flat = avg.reshape(-1, 8)
        d = flat[np.arange(len(a)), b] - flat[np.arange(len(a)), a]
        np.add.at(rhs[:, head], a, -d)
        np.add.at(rhs[:, head], b, d)
    return laplacian, connected, rhs


def solve(offers, scores):
    laplacian, connected, rhs = _system(offers, scores)
    return np.linalg.solve(laplacian + connected, rhs).T


def _decide(scores, offers, offsets):
    arms = (0, 1, 1, 2, 2, 1, 1)[: scores.shape[1]]
    return np.stack(
        [_pick(scores[:, arm] - offsets[h], offers) for arm, h in enumerate(arms)],
        axis=1,
    )


def _joint(scores, offers, offsets):
    decisions = _decide(scores, offers, offsets)
    return np.asarray(
        [
            np.count_nonzero(
                (decisions[:, a] == offers[..., 0])
                & (decisions[:, b] == offers[..., 1])
            )
            for a, b in _PAIRS
        ]
    )


def training(train, scores, offsets, cv):
    """Check optimality, minimum norm and all four family holdouts."""
    _check(offsets, (3, 8), "offsets")
    if offsets.dtype != np.float64:
        raise ValueError("Expected double-precision offsets")
    laplacian, connected, rhs = _system(train, scores)
    error = np.abs(laplacian @ offsets.T - rhs).max(0)
    np.testing.assert_allclose(error, 0, atol=1e-8)
    np.testing.assert_allclose(connected @ offsets.T, 0, atol=1e-10)
    np.testing.assert_allclose(offsets, solve(train, scores), rtol=1e-10, atol=1e-10)
    replay = np.empty((2, 3, 4), dtype=np.int64)
    for j in range(4):
        left_out = np.arange(j * 16, (j + 1) * 16)
        keep = np.setdiff1d(np.arange(64), left_out)
        fitted = solve(train[keep], scores[keep])
        for k, shifts in enumerate((np.zeros_like(fitted), fitted)):
            replay[k, :, j] = _joint(scores[left_out], train[left_out], shifts)
    eq(cv, replay, strict=True, err_msg="four family holdouts")
    return error, _joint(scores, train, offsets)


def decode(scores, offers, offsets):
    _check(scores, (64, 7, 4, 8), "scores")
    logits = scores.astype(np.float64)
    pred = _decide(logits, offers, offsets)
    native = _decide(logits, offers, np.zeros_like(offsets))
    contrast = np.empty((64, 2, 2, 4), dtype=np.int64)
    for h, (a, b) in enumerate(_PAIRS[1:]):
        diff = logits[:, a] - logits[:, b]
        contrast[:, h, 0] = _pick(diff, offers)
        contrast[:, h, 1] = _pick(-diff, offers)
    return pred, native, contrast


def gates(joint, hits, passed):
    gain = joint[3, :, 1] - joint[3, :, 4]
    kept = hits[3, :, 1] >= hits[3, :, 4]
    return {"transfer": (100 * gain >= 5 * 256) & kept, "adopt": passed.all(axis=0)}


def report():
    train = prior.read(8778)["train"]
    future = factor.read(8803)["future"]
    choice = factor.read(8804)["choice"]
    lock, score = data.read(8810), data.read(8811)
    truth = factor.labels()
    source, target = truth["source"], truth["target"]
    eq(target, future[np.arange(64), :, source])
    eq(score["target"], np.stack([target] * 4))
    eq(score["correctSources"], np.full(4, (source == choice).sum()))
    rows = [[] for _ in range(4)]
    errors, train_joint = [], []
    for m in range(2):
        offsets = lock["offsets"][m]
        residual, counts = training(
            train, prior.read(8780 + m)["trainScores"], offsets, lock["cvJoint"][m]
        )
        errors.append(residual)
        train_joint.append(counts)
        raw = factor.read(8805 + m)
        for c in range(4):
            decisions = decode(raw["scores"][c], future, offsets)
            eq(decisions[0], lock["pred"][c, m], strict=True, err_msg="offset choice")
            rows[c].append(
                outcomes(
                    c,
                    *decisions,
                    future,
                    choice,
                    target,
                    raw["mathScores"][c],
                    raw["arithmetic"][c],
                )
            )
    result = {k: np.array([[r[k] for r in cell] for cell in rows]) for k in rows[0][0]}
    result.update(effects(result["joint"], result["byGroup"], np.stack(train_joint)))
    result.update(gates(result["joint"], result["hits"], result["passed"]))
    for key, value in result.items():
        eq(score[key], value, err_msg=key)
    return {
        "run": 8812,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8778, 8780, 8781, 8803, 8804, 8805, 8806, 8810, 8811)
        ],
        "layout": "Normal-equation maximum absolute residual per model and head. Replayed four family holdouts, decisions, outcomes and gates.",
    }, {
        "residual": np.stack(errors),
        "reproduced": np.ones((4, 2), dtype=bool),
        "transfer": result["transfer"],
        "adopt": result["adopt"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8812, "verify"), *report())
