"""R1080. Condition on a signed confirmation even when it repeats an earlier reply."""

import numpy as np
import rtm_age_confirm_score as previous
import torch

verified = previous.verified
full = previous.signed.full
compact = previous.signed.pre.trial.compact.compact
b, digest, root = verified.b, verified.digest, verified.root
PATH = root / "rtm-autoresearch-1080-forecasts.json.gz"


def condition(row, bit, error):
    obs, base, point, reported = row
    assert reported in (0, 1) and bit in (0, 1) and 0 < error <= 0.5
    if error == 0.5:
        return row
    bitmask = (np.arange(base.shape[-1]) >> point) & 1
    likelihood = np.where(bitmask == bit, 1 - error, error)
    same = 1 - error if reported == bit else error
    # The fault term contains the temporary observation likelihood too.
    # Cancel its common scale, then condition the retained rule's bit.
    return obs * same, base * (likelihood / same), point, reported


def update(args, t, bit, error=0.001, omit=False):
    first, prior, rows, ledger, h = args
    assert t in ledger
    augmented = list(rows)
    augmented[t] = condition(rows[t], bit, error)
    evidence = ledger.copy()
    if omit:
        evidence[t] = None
    return compact((first, prior, augmented, evidence, h))[0].clip(0, 1)


def prepare():
    ref, _, altered, plans, _ = previous.load()
    raw = b.fresh.read(previous.signed.RAW)
    idx = plans["immediate"][0].argmax(1)
    step = plans["immediate"][1][np.arange(len(idx)), idx]
    predictions = []
    maxgap = 0.0
    for j, (_, args) in enumerate(full.cases(range(20))):
        t = step[j]
        bit = raw["entries"][j]["replies"][idx[j]]
        diff = args[3][t] != bit
        assert diff == altered[j, idx[j]]
        original = compact(args)[0].clip(0, 1)
        np.testing.assert_array_equal(update(args, t, bit, 0.5), original)
        both = update(args, t, bit)
        new = update(args, t, bit, omit=True)
        weak = update(args, t, bit, 0.05)
        np.testing.assert_array_equal(compact(args)[0].clip(0, 1), original)
        maxgap = max(maxgap, float(abs(original - ref[j]).max()))
        assert maxgap <= 1e-10
        for v in (both, new, weak):
            np.testing.assert_array_equal(v[:t], original[:t])
            v[:t] = ref[j, :t]
        predictions.append(
            np.stack(
                [both, new, weak, both if diff else ref[j], ref[j] if diff else both]
            )
        )
    return {
        "run": 1080,
        "source": previous.LOCK,
        "maxRestoreGap": maxgap,
        "predictions": {
            k: p.tolist()
            for k, p in zip(
                ("both", "newOnly", "weak", "differentOnly", "sameOnly"),
                np.stack(predictions).transpose(1, 0, 2),
                strict=True,
            )
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), doc["maxRestoreGap"])
