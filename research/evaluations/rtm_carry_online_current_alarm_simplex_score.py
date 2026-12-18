"""R2359–2360. Diagnose the second return panel without selecting a new policy."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_calibration_score as prior
import rtm_carry_online_current_alarm_simplex as simplex
import torch

cal, fit, test, bound = prior.cal, prior.fit, prior.test, prior.bound
TREE = "3555babe7b65d733264c463d50d090c839166308975da8acf7318697ee0ffa07"
REF = "c6232e3419f8ced9d6d9049eb286594b03223a3aaec777cddea864bad106bfbb"


def read(n, sha):
    path = cal.PATH.with_name("rtm-autoresearch-" + n + ".json")
    assert fit.model.sha(path) == sha
    return json.loads(path.read_text())


def report(replay):
    saved = read("2356-calibration", REF)
    old = read("2351-tree", TREE)
    coeff = prior.verify(saved["source"])["internal"]
    ctx = test.prepare(replay)
    z, _ = test.old.verified(test.PATHS["0.8B"], "0.8B", test.LOCKS[0], ctx[0])
    offset = z[1]
    _, held, _, _ = prior.score.train.load(bound.INPUT)
    p = fit.masses(torch.from_numpy(ctx[0])).numpy()
    with np.load(prior.score.train.PATH) as f:
        basis = cal.basis(f["tokens"][0], p, held.numpy())
    loss, base, masks = bound.previous.costs(replay)
    ix = slice(128, 256)
    mask = masks["returnedRule"][1, :, None, :]
    gain = np.moveaxis(((base[ix] - loss[:, ix]) * mask).sum(-1), 0, -1) / mask.sum()
    b = basis[ix]
    off = offset[ix]
    tree = simplex.compress(b, off, gain, ctx[2][ix], test.W)

    def evaluate(c):
        j = test.old.decisions(off + 2 * np.tanh(np.einsum("...k,k->...", b, c)))
        g = (np.take_along_axis(gain, j[..., None], axis=-1)[..., 0] @ test.W).sum()
        fixed = simplex.envelope(tree, c[None], 0.0)[0]
        assert abs(g - fixed) < 1e-13
        return float(g)

    results = np.array([evaluate(c) for c in cal.GRID])
    selection = saved["profiles"]["0.8B"]["protected"]["returnedRule"]["panelMeans"][1]
    assert abs(evaluate(coeff) - selection) < 1e-13
    root = old["bounds"]["value"]["prefix"]["protect"]["returnedRule"]["panelMeans"][1]
    assert abs(simplex.envelope(tree, np.eye(7))[0] - root) < 1e-13
    assert results.max() <= root + 1e-13
    n = int((results >= 0).sum())
    continuous = simplex.search(tree, 7)
    if continuous["status"] == "excluded":
        assert not n and continuous["upper"] >= results.max() - 1e-13
    if continuous["status"] == "feasible":
        w = continuous["witness"]
        assert abs(evaluate(np.array(w["coeff"])) - w["gain"]) < 1e-13
    return {
        "run": 2360,
        "source": REF,
        "tree": TREE,
        "requests": int(mask.sum()),
        "histories": int(mask.any(-1).sum()),
        "grid": results.tolist(),
        "nonnegative": n,
        "continuous": continuous,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
