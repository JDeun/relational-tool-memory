"""R1098. Replay each single signed action after committing the timing policy."""

import numpy as np
import rtm_age_fault_choice as policy
import torch

trial, b, digest, root = policy.trial, policy.b, policy.digest, policy.root
LOCK = "3f4de1089061544a5b69f958de3b2df61b4228016b6d47b2734c51d1fe63458b"
PATH = root / "rtm-autoresearch-1098-forecasts.json.gz"


def prepare():
    plan = b.fresh.read(policy.PATH)
    assert digest(plan) == LOCK and plan == policy.prepare()
    ref, _, _, plans, _ = policy.old.load()
    raw = b.fresh.read(policy.old.signed.RAW)
    earlier = b.fresh.read(trial.study.PATH)
    assert digest(earlier) == trial.audited.LOCK
    weights, times = plans["immediate"]
    outputs = []
    for j, (_, args) in enumerate(trial.study.full.cases(range(20))):
        predictions = []
        for i, bit in enumerate(raw["entries"][j]["replies"]):
            t = times[j, i]
            v = trial.study.update(args, t, bit)
            np.testing.assert_allclose(v[:t], ref[j, :t], atol=1e-10, rtol=0)
            v[:t] = ref[j, :t]
            predictions.append(v)
        np.testing.assert_array_equal(
            predictions[weights[j].argmax()], earlier["predictions"]["both"][j]
        )
        outputs.append(np.stack(predictions))
        if (j + 1) % 32 == 0:
            print(j + 1, flush=True)
    return {
        "run": 1098,
        "source": LOCK,
        "observations": trial.audited.LOCK,
        "outputs": np.stack(outputs).tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
