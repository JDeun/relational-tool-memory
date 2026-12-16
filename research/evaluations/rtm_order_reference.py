"""R770. Is the sensitivity to order resolved by knowing the source immediately?"""

import numpy as np
import rtm_regime_orders as orders
import torch


def study(records, observed, ref):
    rng = np.random.default_rng(76901)
    order = np.stack([rng.permutation(32) for _ in range(1024)])
    labels = observed[order]
    masks = orders.regime.assignments()[1]
    result = {}
    for key in ("fall", "rise"):
        mask = masks[key]
        panel = records[order, mask.astype(int)]
        last = panel[:, :, -1, 3]
        rates = orders.regime.population.mixture(last)
        control = orders.pop.starting_trust(last)
        candidate = orders.pop.estimate(panel, rates)
        exact = candidate.copy()
        # Reference uses the given episode for a valid record and otherwise ignores it.
        # Only the eight scopes immediately following the shift receive the indicator.
        exact[:, 16:24] = panel[:, 16:24, :, int(mask[16])]
        losses = [np.mean((p - labels) ** 2, axis=-1) for p in (orders.pop.estimate(panel, control), candidate, exact)]
        constant, model, known = losses

        def improvement(loss, constant=constant):
            return (constant - loss)[:, 16:24].mean(1)

        model_gain = improvement(model)
        oracle_gain = improvement(known)
        passed = model_gain >= 0.002
        passed_ref = oracle_gain >= 0.002
        delta = model - known
        assert np.all(delta[:, :16] == 0) and np.all(delta[:, 24:] == 0)
        result[key] = {
            "earlyPass": int(passed.sum()),
            "knownPass": int(passed_ref.sum()),
            "knownRate": float(passed_ref.mean()),
            "both": int((passed & passed_ref).sum()),
            "neither": int((~passed & ~passed_ref).sum()),
            "modelOnly": int((passed & ~passed_ref).sum()),
            "knownOnly": int((~passed & passed_ref).sum()),
            "firstCost": float(delta[:, 16].mean()),
            "nextSevenCost": float(delta[:, 17:24].mean()),
            "knownQuantiles": np.quantile(oracle_gain, [0.1, 0.5, 0.9]).tolist(),
            "modelQuantiles": np.quantile(model_gain, [0.1, 0.5, 0.9]).tolist(),
        }
    return {
        "run": 770,
        "source": ref["seal"],
        "permutations": len(order),
        "earlyOnly": True,
        "reports": result,
        "bothStable": all(v["knownRate"] >= 0.8 for v in result.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    orders.b.decoder.print_report(study(*orders.read()))
