"""R5667. Execute the target only after checking the committed predictions."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_forecast as old
import rtm_carry_online_budget_confirmation_source_binding_stats as stats

source, check, tool = old.source, old.check, old.tool
REG = old.REG
SEALED = "23d650efb46e86d272460323db5c5b9a67593887"
LOCK = "e4b4e665aaceae70e3e8e666430be2826ae8d745be5996a670966f583f6bb466"
DEST = check.ROOT / "rtm-autoresearch-5667-confirmation-source-binding_outcome.json"
RAW = DEST.with_suffix(".npz")
N = old.N


def outcomes(fetch):
    values = [fetch(i, "target") for i in range(N)]
    if any(type(v) is not int or v not in (0, 1) for v in values):
        raise ValueError("Invalid target")
    return np.array(values, np.int8)


def verify_targets(y, history, feedback):
    """Post-outcome audit of native responses. Never used to select or fit a forecast."""
    truth = np.empty((N, 3), np.int8)
    for i in range(N):
        a, r, c, bad, drift, noise = tool._settings(i)
        truth[i] = bad, drift, noise
        expected = (a, a ^ r ^ bad, a ^ 1, a ^ 1 ^ r ^ bad, c)
        if tuple(history[i]) != expected or y[i] != (c ^ r ^ drift):
            raise ValueError("Native response mismatch")
        if feedback[i, 0] not in (-1, a ^ r) or feedback[i, 1] not in (
            -1,
            r ^ drift ^ noise,
        ):
            raise ValueError("Probe mismatch")
    return truth


def diagnostics(truth, choice, prior, after, spent, y):
    bad, drift, _ = truth.T.astype(bool)
    eps, delta, price = np.array([tool.design(i)[2:] for i in range(N)]).T
    # Grouped inspection on registered mechanisms; preserving episode and seed axes.
    y = y[:, None]
    before = (prior - y) ** 2
    selected = (after - y) ** 2 + spent

    def group(mask):
        if not mask.any():
            return {"n": 0}
        actions = np.stack([(choice[mask] == a).sum(0) for a in range(3)], -1)
        return {
            "n": int(mask.sum()),
            "counts": actions.tolist(),
            "before": before[mask].mean(0).tolist(),
            "withCost": selected[mask].mean(0).tolist(),
            "shift": np.abs(prior[mask] - 0.5).mean(0).tolist(),
            "afterShift": np.abs(after[mask] - 0.5).mean(0).tolist(),
            "improvement": (before[mask] - selected[mask]).mean(0).tolist(),
        }

    masks = {
        "linkedStable": ~bad & ~drift,
        "mislinkedStable": bad & ~drift,
        "linkedChange": ~bad & drift,
        "mislinkedChange": bad & drift,
        "unpredictable": delta == 0.5,
        "lowRisk": (eps == 0.01) & (delta <= 0.01),
        "badAudited": bad & (choice == 1).all(1),
        "goodAudited": ~bad & (choice == 1).all(1),
    }
    for e in sorted(set(eps)):
        for d in sorted(set(delta)):
            for p in sorted(set(price)):
                masks[f"eps{e}_delta{d}_price{p}"] = (
                    (eps == e) & (delta == d) & (price == p)
                )
    return {name: group(m) for name, m in masks.items()}


def report(collect):
    source.prev.verify(old.DEST, LOCK)
    if old.freeze() != LOCK:
        raise ValueError("Forecast replay changed")
    if collect:
        if RAW.exists() or DEST.exists():
            raise FileExistsError("Use replay for existing targets")
        with tool.tools(outcomes=True) as fetch:
            y = outcomes(fetch)
    else:
        with np.load(RAW) as f:
            y = f["targets"]
    with np.load(old.RAW) as f:
        np.testing.assert_array_equal(f["arms"], old.ARMS)
        prior, choice, after, spent = (
            f["table"][..., 0],
            f["choice"],
            f["after"],
            f["spent"],
        )
        d, raw = stats.compare(prior, after, spent, choice, y)
        truth = verify_targets(y, f["history"], f["feedback"])
        d["grouped"] = diagnostics(
            truth, choice[:, :, 0], prior[:, :, 0], after[:, :, 0], spent[:, :, 0], y
        )
        d["sameChoice"] = (choice[:, :, 0] == choice[:, :, -1]).sum(0).tolist()
        d["calls"] = {
            "base": N * 5,
            "optional": int((f["feedback"] >= 0).sum()),
            "target": N,
        }
    d.update(
        run=5667,
        registration=REG,
        sealed=SEALED,
        source=LOCK,
        seeds=old.SEEDS,
        arms=old.ARMS,
        fields=stats.FIELDS,
        actions=old.ACTIONS,
        episodes=N,
        bootstrap=stats.DRAWS,
        axes={
            "mean": "seed arm field",
            "gain": "seed control field. control minus grouped",
            "interval": "seed control field (lower,upper)",
            "draws": "bootstrap seed control field",
            "losses": "episode seed arm field",
            "gains": "episode seed control field",
            "truth": "episode (mislinked,policyChanged,sentinelInverted) after target calls",
            "grouped": "mask, counts seed action, errors and shifts per seed",
            "targets": "episode",
            "actionCounts": "seed arm action",
        },
    )
    raw.update(targets=y, truth=truth)
    return d, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    source.store_results(
        *report(parser.parse_args().collect),
        DEST,
        (
            "run",
            "registration",
            "sealed",
            "source",
            "seeds",
            "arms",
            "fields",
            "actions",
        ),
    )
