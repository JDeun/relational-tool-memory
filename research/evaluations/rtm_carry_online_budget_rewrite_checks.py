"""Check rewrite axes and all frozen scores with saved forecasts."""

import numpy as np
import rtm_carry_online_budget_rewrite_score as score
import torch

experiment = score.experiment


def check():
    groups = experiment.build()
    bank = {}
    for key, (inputs, ref, use) in groups.items():
        assert (
            inputs["fixed"].shape
            == inputs["updated"].shape
            == (int(use.sum()) * 18, 16)
        )
        bank[key + "_use"] = use
        bank[key + "_fixed"] = ref
    for panel, meta in zip(score.old.prior.panels(), score.old.metadata(), strict=True):
        n = panel[0]
        pair = score.rates(bank, groups, n, "fixed")
        for actual, prior in zip(pair, panel[6:8], strict=True):
            np.testing.assert_allclose(actual, prior, atol=1e-15, rtol=0)
        rows, _ = score.evaluate(panel, meta[2], *pair)
        for key, value in rows.items():
            np.testing.assert_allclose(
                value, [panel[-1][key][k] for k in score.names], atol=1e-15, rtol=0
            )
        print(n, "verified 144 scores")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
