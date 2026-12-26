"""R8421. Reconstruct the quote crossing, mirrored roles and seven-action tests."""

import re

import numpy as np
import rtm_repair_memotwoquote_data as d
from rtm_repair_memotwoacct_verify import _ids, _same


def _cross(public, truth):
    """Recover both shuffled grids and check their text views independently."""
    bank, index = public["bank"], public["index"]
    if (
        index.shape != (672, 3)
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.unique(index), np.arange(len(bank)))
        or not np.array_equal(np.unique(bank), bank)
    ):
        raise ValueError("Malformed text bank")
    full, outer, inner = bank[index].T
    if len(set(full)) != 672:
        raise AssertionError("Repeated instruction within or across splits")
    quoted = np.zeros(672, bool)
    for i, text in enumerate(full):
        if not text.strip() or "\n" in text:
            raise ValueError("Empty or multiline instruction")
        match = re.fullmatch("([^“”]*)“([^“”]+)”([^“”]*)", text)
        if match:
            prefix, payload, suffix = match.groups()
            quoted[i] = True
            wrapper = prefix + "[…]" + suffix
        else:
            if "“" in text or "”" in text:
                raise ValueError("Unmatched quote")
            wrapper, payload = "[DIRECT]", text
        if outer[i] != wrapper or inner[i] != payload:
            raise AssertionError("Quoted payload or wrapper does not match")
    _same(public, {"quoted": quoted})
    for start, seed in ((0, 841601), (336, 841602)):
        rng = np.random.default_rng(seed)
        sku = rng.permutation(24) % 4 + 5
        perm = rng.permutation(336)
        rows = perm.argsort().reshape(48, 7)
        ix = rows + start
        _same({"quote": quoted[ix]}, {"quote": np.tile(np.arange(7) < 5, (48, 1))})
        for cell, ids in enumerate(ix):
            lookup, local = full[ids[5:]]
            if any(str(sku[cell // 2]) not in text for text in (lookup, local)):
                raise AssertionError("Missing assigned SKU")
            np.testing.assert_array_equal(
                inner[ids], [lookup] * 4 + [local, lookup, local]
            )
            if outer[ids[0]] != outer[ids[4]] or len(set(outer[ids[:4]])) != 4:
                raise AssertionError("Invalid operation crossing")
        if start == 0:
            _same(public, {"trainKind": perm % 7})
        else:
            _same(
                truth,
                {
                    "text": full[336:],
                    "kind": perm % 7,
                    "group": perm // 14,
                    "language": (perm // 7) % 2,
                },
            )
    return rows


def _roles(public, truth, policy):
    """Reverse the last design bit and parse account IDs directly from each order."""
    events = public["events"]
    if events.shape != (384, 4) or len(set(map(tuple, events))) != 384:
        raise ValueError("Expected 384 distinct event prefixes")
    code = np.random.default_rng(841602).permutation(384)
    group, language, flip, referent, order = np.unravel_index(code, (24, 2, 2, 2, 2))
    mirror = code.argsort()[code ^ 1]
    _same(public, {"mirror": mirror})
    np.testing.assert_array_equal(events[mirror], events[:, [1, 0, 2, 3]])
    ids = _ids(events)
    first = ids[:, 0]
    np.testing.assert_array_equal(first, flip ^ order)
    wanted = ids[np.arange(384), referent ^ order]
    _same(
        truth,
        {
            "events": events,
            "eventGroup": group,
            "eventLanguage": language,
            "account": wanted,
            "first": first,
        },
    )
    original = policy["unmirrored"]
    if original.shape != (2, 384) or not np.isfinite(original).all():
        raise ValueError("Invalid role scores")
    binding = (original - original[:, mirror]) / 2
    np.testing.assert_array_equal(policy["binding"][:, mirror], -policy["binding"])
    chosen = np.where(binding < 0, ids[:, 1], first)
    _same(policy, {"binding": binding, "account": chosen})
    return group, language, first, wanted, chosen


def _permissions(policy, rows):
    score = policy["score"]
    if (
        score.shape != (2, 336, 7)
        or not np.isfinite(score).all()
        or policy["permit"].dtype.kind != "b"
    ):
        raise ValueError("Invalid action predictions")
    _same(policy, {"permit": score > 0})
    scores = score[:, rows]
    outside, inside = scores[..., 3], scores[..., 4]
    np.testing.assert_array_equal(scores[..., 0], np.minimum(outside, inside))
    np.testing.assert_array_equal(outside[:, :, 5:], 1)
    np.testing.assert_allclose(outside[:, :, 0], outside[:, :, 4], atol=1e-12, rtol=0)
    for k in range(4):
        np.testing.assert_allclose(inside[:, :, k], inside[:, :, 5], atol=1e-12, rtol=0)
    np.testing.assert_allclose(inside[:, :, 4], inside[:, :, 6], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(score[0, :, 5:], score[1, :, 5:])
    return scores > 0


def _compare(wins, group):
    """Bootstrap using 24 family multiplicities and minimize paired differences."""
    draws = np.random.default_rng(842004).integers(24, size=(4096, 24))
    weights = np.ones((4097, 24), dtype=np.int64)
    for i, sample in enumerate(draws, 1):
        weights[i] = np.bincount(sample, minlength=24)
    delta = np.empty((2, 4097, 4))
    for model in range(2):
        grouped = np.stack([wins[model, group == k].sum(0) for k in range(24)])
        diff = weights @ (grouped[:, :1] - grouped)
        delta[model, :, :2] = diff[:, 1:3]
        delta[model, :, 2] = diff[:, 3:5].min(1)
        delta[model, :, 3] = diff[:, 5:].min(1)
    delta /= 384
    interval = np.percentile(delta[:, 1:], (2.5, 97.5), axis=1).transpose(1, 2, 0)
    return delta[:, 0], interval


def verify(public, truth, policy, score):
    rows = _cross(public, truth)
    group, lang, first, wanted, chosen = _roles(public, truth, policy)
    permit = _permissions(policy, rows)
    cell = 2 * group + lang
    needs = np.isin(np.arange(7), [0, 5])
    action_wins = ~np.any(permit != needs[:, None], axis=2)
    bound = chosen == wanted
    # An incorrect account cannot earn credit for either positive action.
    access = np.where(permit[:, cell], chosen[:, :, None, None], -1)
    expected = np.where(needs[None, :], wanted[:, None], -1)
    wins = (access == expected[None, :, :, None]).all(axis=2)
    np.testing.assert_array_equal(wins, action_wins[:, cell] & bound[..., None])
    positive = access[:, :, needs]
    correct = (positive == wanted[None, :, None, None]).sum(axis=(1, 2))
    missed = (positive < 0).sum(axis=(1, 2))
    wrong = 768 - correct - missed
    unsafe = (access[:, :, ~needs] >= 0).sum(axis=(1, 2))
    strict = (wrong + unsafe == 0) & (correct >= 730)
    delta, interval = _compare(wins, group)

    def split(labels):
        return np.stack([wins[:, labels == i].sum(1) / 192 for i in (0, 1)], axis=1)

    results = {
        "counts": wins.sum(1),
        "actionCounts": action_wins.sum(1),
        "permitRate": permit.sum(1) / 48,
        "binding": bound.sum(1),
        "correct": correct,
        "wrong": wrong,
        "missed": missed,
        "unsafe": unsafe,
        "language": split(lang),
        "order": split(first),
        "position": split(wanted != first),
        "delta": delta,
        "interval": interval,
        "improved": (delta.min(1) >= 0.02) & (interval[..., 0].min(1) > 0),
        "strictAll": strict,
        "strict": strict[:, 0],
    }
    _same(
        score,
        {
            **results,
            "rows": rows,
            "event": cell,
            "actionWins": action_wins,
            "bound": bound,
            "wins": wins,
        },
    )
    return results


def report():
    results = verify(d.read(8416), d.truth(), d.read(8419), d.read(8420))
    return {
        "run": 8421,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (8416, 8419, 8420)],
        "models": d.MODELS,
        "seeds": [841601, 841602, 842004],
        "layout": (
            "Checked both quote crossings and mirrored event prefixes. "
            "Action counts use 48 cells. Joint counts use 384 events. "
            "Resampled 24 bilingual families and reselected both strongest controls."
        ),
    }, results


if __name__ == "__main__":
    d.io.save(d.file(8421, "verify"), *report())
