"""R1098. Pick one of the first four profiles by sensitivity to inspection faults."""

import numpy as np
import rtm_age_fault_teacher_score as prior
import torch

trial = prior.score.trial
old = trial.prev
b, root, digest = trial.b, trial.root, trial.digest
PATH = root / "rtm-autoresearch-1098-choices.json.gz"


def choose(z):
    u, v, a, c = z.T
    assert z.shape == (4, 4)
    np.testing.assert_allclose(a + c, 1, atol=1e-12, rtol=0)
    lo = np.divide(u, a, out=np.zeros_like(u), where=a > 0)
    hi = np.divide(v, c, out=np.zeros_like(v), where=c > 0)
    value = a * c * (hi - lo) ** 2
    np.testing.assert_allclose(
        value, a * (lo - u - v) ** 2 + c * (hi - u - v) ** 2, atol=1e-12, rtol=0
    )

    def stopping(curve, threshold):
        for i, x in enumerate(curve):
            if x >= threshold or i == 3:
                return i
        raise ValueError

    return {
        "value": value.tolist(),
        "sensitive": stopping(value, 0.01),
        "uncertain": stopping(a * c, 0.16),
    }


def prepare():
    # No signed confirmation or outcome is loaded by the selector.
    source = b.fresh.read(trial.source.PATH)
    assert digest(source) == trial.source.LOCK
    original = b.fresh.read(old.signed.pre.PATH)
    assert digest(original) == old.signed.LOCK
    rows = prior.study.encode(source["held"]["x"])
    z = prior.study.direct.fit.masses(torch.tensor(rows, dtype=torch.float64)).numpy()
    pair = z[:8192].reshape(2, 4, 8, 2, 64, 4).transpose(0, 3, 1, 2, 4, 5)
    raw = np.concatenate([pair.reshape(128, 64, 4), z[8192:].reshape(64, 64, 4)])
    entries = []
    for seq, row in zip(raw, original["entries"], strict=True):
        selected = seq[row["steps"]]
        d = choose(selected)
        for key in ("sensitive", "uncertain"):
            copy = selected.copy()
            copy[d[key] + 1 :] = np.array([0, 0.5, 0.5, 0.5])
            assert choose(copy)[key] == d[key]
        entries.append(d)
    return {
        "run": 1098,
        "base": trial.source.LOCK,
        "steps": old.signed.LOCK,
        "entries": entries,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), flush=True)
