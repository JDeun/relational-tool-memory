"""R1077. One signed repair at the first observed mismatch."""

import numpy as np
import rtm_age_audit_score as old
import torch

trial = old.trial
PATH = trial.root / "rtm-autoresearch-1077-choices.json.gz"


def stop(mismatch):
    for i, flag in enumerate(mismatch):
        if flag or i == 3:
            return i
    raise ValueError("Incomplete stream before the audit")


def prepare():
    doc = trial.b.fresh.read(trial.PATH)
    assert trial.digest(doc) == old.LOCK
    decisions = []
    for j, (_, args) in enumerate(trial.full.cases(range(20))):
        row = doc["entries"][j]
        rows, ledger = args[2:4]
        times = sorted(ledger)[:4]
        assert times == row["steps"]
        choices = []
        for position, t in enumerate(times):
            changed = ledger.copy()
            changed[t] = 1 - changed[t]
            chosen = stop(rows[s][3] != changed[s] for s in times)
            conflict = np.array([rows[s][3] != changed[s] for s in times])
            np.testing.assert_array_equal(
                trial.ties(conflict.astype(float)),
                row["decisions"]["disagreement"][position],
            )
            assert stop(conflict[: chosen + 1]) == chosen
            conflict[chosen + 1 :] = ~conflict[chosen + 1 :]
            assert stop(conflict) == chosen
            choices.append(chosen)
        decisions.append(choices)
    assert len(decisions) == 192
    return {"run": 1077, "source": old.LOCK, "choices": decisions}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    data = prepare()
    trial.b.fresh.write(PATH, data)
    print(trial.digest(data))
