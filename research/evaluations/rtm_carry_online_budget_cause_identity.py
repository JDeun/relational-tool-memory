"""R5268. A constant binding must produce no apparent gain from repair or centering."""

from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_cause_residual as scorer
import torch


def verify():
    prior = scorer.prior
    f = prior.f
    old = prior.archive.forecast
    out, _ = old.export.verify()
    doc, record = old.verify(0, out[0])
    values = old.duration.verify(0)
    _, original = prior.run.original(0)
    same = np.stack([original] * 3)
    y = np.zeros((256, 64))
    print("archive", record["run"], flush=True)
    with patch.object(f, "value", old.value):
        report, error = prior.panel(0, doc, y, values, same)
        assert error == 0
        for part in report.values():
            for arm in part.values():
                for rows in arm.values():
                    for record in rows:
                        assert not np.any(record[2:10]), record
        print("R5267 zero intervention check", error, flush=True)
        w = f.coefficients(0)
        prob, _ = f.inputs(0, doc)
        for t in range(2):
            for j in range(2):
                for order, (odds, raw) in enumerate(
                    scorer.proposals(doc, t, prob[t], values, w, same, j)
                ):
                    _, terms = scorer.contrast(y[:, None], doc["one"][t], odds, raw)
                    assert np.abs(terms[:5]).max() < 1e-14
                assert order == 4
        print("R5268 zero intervention check passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    verify()
