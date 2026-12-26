"""R5793. Exact conditional attribution of changes in the matched recheck policy."""

from itertools import permutations

import numpy as np
import rtm_regex_backbone_score as score
from rtm_carry_online_budget_confirmation_source_frontier import store_results

REG = "194c72b2838dc8bae0cb2f5906984c14ef9bcbab"
SOURCE = "d06d45df82ffd7af5ea82ef432b61ff4461176f9e04c93abc856123ab21bf67c"
DEST = score.DEST.with_name("rtm-autoresearch-5793-regex-attribution.json")
METHODS = (0, 3, 5)
KEYS = ("run", "registration", "source", "names", "seeds", "methods", "bits")
MASKS = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(bool)


def effects(loss):
    if loss.shape[-2] != 8:
        raise ValueError("Expected eight combinations")
    phi = np.zeros((*loss.shape[:-2], 3, loss.shape[-1]))
    for order in permutations(range(3)):
        mask = 0
        for j in order:
            augmented = mask | (1 << j)
            phi[..., j, :] += (loss[..., mask, :] - loss[..., augmented, :]) / 6
            mask = augmented
    np.testing.assert_allclose(
        phi.sum(-2), loss[..., 0, :] - loss[..., 7, :], rtol=0, atol=1e-12
    )
    return phi


def switch_effects(before, after, gain):
    check = before[..., 0] != after[..., 0]
    branch = (~check) & (before[..., 1:] != after[..., 1:]).any(-1)
    if np.any(np.abs(gain[~(check | branch)]) > 1e-12):
        raise ArithmeticError("Loss changed without policy change")
    flags = np.stack([check, branch], axis=-2)
    return flags, flags * gain[..., None, :]


def report():
    inputs = score.pack.data.base.pred.locked(score.pack.DEST, score.PACK)
    actual = score.pack.data.base.pred.locked(score.DEST, SOURCE)
    actions, prob = score.load_results()
    base = inputs["base"][:, 8192:10240]
    order = actual["order"]
    inverse = np.argsort(order)
    path = actual["path"][order]
    losses = []
    changes = []
    terms = []
    for j in METHODS:
        adjusted = prob[:, :, 8192:10240, j]
        combined = np.where(MASKS[:, None, :], adjusted[:, :, None], base[:, None])
        decision = score.run.decide(combined, actual["c2"], actual["c3"])
        for index, arm in ((0, 7), (-1, j)):
            np.testing.assert_array_equal(
                decision[:, :, index], actions[:, :, arm, :, :, 0]
            )
        selected = decision[:, :, :, 0, 2]
        loss = score.charge(
            selected,
            actual["decoded"],
            path[:, 31],
            path[:, 32],
            actual["c2"],
            actual["c3"],
        )[..., inverse]
        for index, arm in ((0, 7), (-1, j)):
            np.testing.assert_allclose(
                loss[:, :, index], actual["loss"][:, :, arm, 0, 2], atol=1e-12, rtol=0
            )
        diff = loss[:, :, 0] - loss[:, :, 7]
        flags, part = switch_effects(
            selected[:, :, 0][:, :, inverse], selected[:, :, 7][:, :, inverse], diff
        )
        terms.append(part)
        changes.append(flags)
        losses.append(loss)
    loss = np.stack(losses, axis=2)
    phi = effects(loss)
    changed = np.stack(changes, axis=2)
    contribution = np.stack(terms, axis=2)
    np.testing.assert_allclose(
        contribution.sum(axis=-2), phi.sum(axis=-2), atol=1e-12, rtol=0
    )
    novel = actual["novelMask"]
    avg = loss.mean(-1)
    return (
        {
            "run": 5793,
            "registration": REG,
            "source": SOURCE,
            "names": score.NAMES,
            "seeds": score.pack.plan.m.SEEDS,
            "methods": [score.run.ARMS[j] for j in METHODS],
            "bits": ["report", "changed", "retained"],
            "effect": phi.mean(-1).tolist(),
            "novelEffect": phi[..., novel].mean(-1).tolist(),
            "prediction": (avg[:, :, :, 6].mean(1) < avg[:, :, :, 1].mean(1)).tolist(),
            "axes": "loss=backbone,seed,method,mask,history; phi replaces mask with bit; changed and contribution replace mask with [verify,downstream only]; positive indicates reduced loss",
        },
        {
            "loss": loss,
            "phi": phi,
            "changed": changed,
            "contribution": contribution,
            "novel": novel,
            "mask": MASKS,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
