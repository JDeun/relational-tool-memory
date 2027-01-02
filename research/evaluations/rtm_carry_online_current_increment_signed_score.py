"""R3152–3154. Replay the signed policy on R3086 without recalibration."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_signed as signed
import torch

fit, frozen, score = signed.fit, signed.frozen, signed.score
SOURCE = signed.SOURCE.with_name("rtm-autoresearch-3151-signed.json")


def report(lock, old):
    assert fit.trial.seal.sha(SOURCE) == lock
    saved = json.loads(SOURCE.read_text())
    assert tuple(saved["names"]) == score.NAMES
    assert tuple(saved["fullFit"]["trained"]) == signed.prev.TRIALS
    theta = np.array(saved["fullFit"]["theta"])
    prior, doc, y, masks, steps, flips = fit.train.b.delay.load(old)
    d, j, _, _, live, u, idx = frozen.evidence.load()
    _, raw, local = frozen.readouts(u, doc["locks"])
    h, path = np.indices(flips.shape)
    rows = []
    for t, stop in enumerate(doc["stop"]):
        choice = j[h, path, stop]
        np.testing.assert_array_equal(choice, doc["choices"][t])
        neutral = idx[h, path, stop, 1]
        assert not u[neutral][..., 1, 4].any()
        z = fit.signal(raw[neutral], local[neutral])
        x, on = fit.design(steps, stop, flips, choice, d["base"], d["verified"])
        np.testing.assert_array_equal(on, live[h, path, stop])
        p = doc["forecast"][t, fit.trial.NAMES.index("noExtra")]
        rows.append((x, z, p, d["verified"][h, path, choice], on))
    ordered = [masks[k] for k in signed.prev.bounds.PHASES]
    tables, err = signed.evaluate((rows, d["base"], y, ordered, steps, flips), theta)
    result = {}
    for mode, values in tables.items():
        output = {}
        for tag, (count, gain) in values.items():
            assert (
                count > 0
                and abs(gain[-1] - prior["rows"][tag]["noExtra"]["total"]) < 1e-12
            )
            output[tag] = dict(zip(score.NAMES, gain.tolist(), strict=True))
        result[mode] = {"rows": output, "decisions": score.compare(output)}
    return {"run": 3154, "source": lock, "prior": old, "results": result, "prefix": err}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
