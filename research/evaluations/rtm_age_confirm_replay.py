"""R1078. Replay only the one selected signed confirmation and maintain chronology."""

import numpy as np
import rtm_age_confirm_signed as signed
import torch

b, digest, root = signed.b, signed.digest, signed.root
PATH = root / "rtm-autoresearch-1078-forecasts.json.gz"


def prepare():
    raw = b.fresh.read(signed.RAW)
    assert signed.collect(saved=raw) == raw
    doc = b.fresh.read(signed.pre.PATH)
    assert digest(doc) == signed.LOCK
    saved = b.fresh.read(signed.full.PATH)
    assert digest(saved) == doc["source"] == signed.full.LOCK
    output = []
    maxgap = 0.0
    for j, ((i, g), args) in enumerate(signed.full.cases(range(20))):
        row = doc["entries"][j]
        packet = raw["entries"][j]
        assert (i, g) == (row["cohort"], row["group"])
        first, prior, rows, ledger, h = args
        original = np.asarray(saved["forecasts"]["reassess"][j])
        base = signed.pre.trial.compact.compact(args)[0]
        maxgap = max(maxgap, float(abs(original - base).max()))
        assert maxgap < 1e-10
        preds = []
        for step, val, bit in zip(
            row["steps"], row["values"], packet["replies"], strict=True
        ):
            assert ledger[step] == val and bit in (0, 1)
            pred = original.copy()
            if val != bit:
                fixed = ledger.copy()
                fixed[step] = bit
                updated = signed.pre.trial.compact.compact(
                    (first, prior, rows, fixed, h)
                )[0]
                np.testing.assert_array_equal(updated[:step], base[:step])
                pred[step:] = updated[step:].clip(0, 1)
            preds.append(pred)
        output.append(np.stack(preds))
    assert len(output) == 192
    return {
        "run": 1078,
        "choices": signed.LOCK,
        "observations": digest(raw),
        "maxGap": maxgap,
        "corrected": np.stack(output).tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    record = prepare()
    b.fresh.write(PATH, record)
    print(digest(record), record["maxGap"])
