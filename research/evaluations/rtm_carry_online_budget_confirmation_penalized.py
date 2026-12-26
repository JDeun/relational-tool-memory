"""R5526. Audit all penalty fits and replay them with no runtime guard labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_penalty as fit
import rtm_carry_online_budget_confirmation_penalty_moments as stats
import torch

prev, r, g = stats.prev, stats.r, stats.g
REG = stats.REG
LOCK = "a189fc9c031b26f2d9ef8cd94cdcef029b5c9cc0a5aced1d1523a9d4219df527"
DEST = r.source.ROOT / "rtm-autoresearch-5526-confirmation-penalized.json"


def certificate(base, groups, den, beta, audit):
    w = np.asarray(audit["weights"])
    if w.shape != (40,) or not ((w >= 0) & (w <= 0.025)).all():
        raise ValueError("Infeasible dual weights")
    moments = np.concatenate((base[None] / fit.DEN, groups / den[:, None, None]))
    # Independent objective evaluation in normalized units.
    grams = moments[:, :, :-1]
    rhs = moments[:, :, -1]
    grams[0] += np.eye(len(beta)) * (0.05 / fit.DEN)
    eig = np.linalg.eigvalsh(grams).min()
    if eig < -1e-12:
        raise ValueError("Indefinite moment")
    values = np.einsum("i,kij,j->k", beta, grams, beta) - 2 * (rhs @ beta)
    upper = values[0] + np.maximum(0, values[1:]).mean()
    weights = np.r_[1.0, w]
    gram = np.einsum("k,kij->ij", weights, grams)
    b = weights @ rhs
    cholesky = np.linalg.cholesky(gram)
    z = np.linalg.solve(cholesky, b)
    lower = -z @ z
    if not (-1e-14 <= upper - lower <= 1e-10):
        raise ValueError("Uncertified training gap")
    np.testing.assert_allclose(
        [upper, lower], [audit["upper"], audit["lower"]], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(values[1:], audit["excess"], atol=1e-12, rtol=0)
    return float(upper - lower), float(eig)


def verify(doc):
    if not (
        doc["registration"] == REG
        and doc["tolerance"] == 1e-10
        and doc["penalty"] == 0.05
        and doc["denominator"] == fit.DEN == 49152
    ):
        raise ValueError("Wrong training problem")
    assert r.source.sha(stats.DEST) == doc["moments"]
    beta = np.array(doc["beta"])
    assert tuple(doc["views"]) == r.VIEWS and beta.shape == (4, 6, 106)
    np.testing.assert_array_equal(beta.mean(0), doc["betaTransfer"])
    with np.load(stats.DEST) as z:
        den = z["counts"]
        base = stats.unpack(z["base"])
        groups = stats.unpack(z["groups"])
        assert np.all(den > 0)
    audits = np.array(
        [
            certificate(
                base[i, j], groups[i, j], den[i], beta[i, j], doc["audit"][i][j]
            )
            for i, j in np.ndindex(4, 6)
        ]
    )
    return beta, audits


@torch.no_grad()
def report(root):
    assert r.source.sha(fit.DEST) == LOCK
    doc = json.loads(fit.DEST.read_text())
    beta, audits = verify(doc)
    assert r.source.sha(prev.DEST) == stats.LOCK == doc["source"]
    old = json.loads(prev.DEST.read_text())
    assert tuple(old["names"]) == prev.NAMES
    assert r.source.sha(r.DEST) == old["anchor"] == g.LOCK
    assert r.source.sha(r.base.DEST) == old["direct"] == g.DIRECT
    data = json.loads(r.DEST.read_text())
    prior = json.loads(r.base.DEST.read_text())
    assert data["files"] == [r.source.sha(r.hidden.path(j)) for j in range(8)]
    bd = np.asarray(prior["beta"][1])[:, -12:, 2]
    br = np.asarray(data["beta"])[:, 5, :54]
    args = (*r.hidden.weights(), torch.from_numpy(bd), torch.from_numpy(br), beta)
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        path = r.source.ROOT / r.pool.fixed.transfer.INPUT if new else r.source.DEST
        assert r.source.sha(path) == r.hidden.LOCKS[new][0]
        with np.load(path) as z:
            test = prev.Study(new, z, *args)
            labs, _ = r.pool.replay(new, root, r.source.ROOT, test)
            run = test.finish(labs, data[name])
        run["previous"] = old[name]["means"][0]
        run["pass"] = run["pass"] and run["means"][0] > run["previous"]
        for key in ("blocks", "guards"):
            cols = [7, 8, 9, 10, 11, 13, 14]
            gap = abs(
                np.asarray(run[key])[..., cols] - np.asarray(old[name][key])[..., cols]
            ).max()
            assert gap < 1e-12
            run["errors"][key + "Fixed"] = float(gap)
        results[name] = run
    return {
        "run": 5526,
        "registration": REG,
        "source": LOCK,
        "names": prev.NAMES,
        "maxGap": float(audits[:, 0].max()),
        "minEigenvalue": float(audits[:, 1].min()),
        "axes": {k: v for k, v in old["axes"].items() if k != "beta"},
        "windows": old["windows"],
        "pass": all(e["pass"] for e in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
