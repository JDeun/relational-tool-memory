"""R5049. Fit a temporal action gate without the paired evaluation repeats."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_moments as data
import torch
from rtm_revision_gate import RevisionGate

t = data.t
FIT = (*data.METHODS, "initial", "current")
SWAPS = ("off", "dropChange", "substituteCurrent")
TOL = 1e-14
REG = data.REG
REPLAY = "3472de8e4271b991d0c37560224c9a42bd1ff4111dcaf37527ed40f8d4447cbe"


def prepare(z, whole):
    # Merge exact duplicates of observables, never labels, within each panel.
    common = z["common"]
    index = z["indices"]
    _, keep, inv = np.unique(
        np.column_stack((common, index)), axis=0, return_index=True, return_inverse=True
    )
    inv = inv.ravel()
    np.testing.assert_array_equal(common[keep][inv], common)
    np.testing.assert_array_equal(index[keep][inv], index)
    rows, k = z["group"].T
    rows = inv[rows]
    b, c = z["b"], z["c"]
    weight = np.where(whole[k], 0.75 / 4, 0.25 / 20)
    B = np.zeros((len(keep), 6))
    C = np.zeros((len(keep), 6, 6))
    np.add.at(B, rows, b * weight[:, None])
    np.add.at(C, rows, c * weight[:, None, None])
    assert abs(np.sum(B, axis=0) - weight @ b).max() < TOL

    def tensor(x):
        return torch.from_numpy(np.ascontiguousarray(x))

    return {
        "x": tensor(common[keep]),
        "ix": tensor(index[keep]),
        "read": tensor(z["read"]),
        "B": tensor(B),
        "C": tensor(C),
        "rows": tensor(rows),
        "key": tensor(k),
        "b": tensor(b),
        "c": tensor(c),
    }


def features(d, arm, mode):
    idx = d["ix"]
    use = {
        "initial": "internal",
        "current": "internal",
        "off": "relationOff",
        "dropChange": "internal",
        "substituteCurrent": "internal",
    }.get(mode, mode)
    r = d["read"][arm, :, data.METHODS.index(use)]
    first, now = (r[:, j, :].transpose(0, 1) for j in idx.T)
    if mode in ("current", "substituteCurrent"):
        first = now
    if mode in ("initial", "dropChange"):
        now = first
    x = RevisionGate.features(d["x"][:, None].expand(-1, 5, -1), first, now)
    assert torch.isfinite(x).all() and not x[d["x"][:, 3] == 0, :, 9:].any()
    return x


def losses(z, b, c):
    # The seed axis is averaged after the squared loss.
    return (z * ((z @ c) - b[:, None])).sum(-1).mean(1)


def learn(panels, x, train):
    assert len(train) == 6 and len(set(train)) == 6
    gate = RevisionGate()
    opt = torch.optim.Adam(gate.parameters(), lr=0.05)
    X = torch.cat([x[i] for i in train])
    B, C = [torch.cat([panels[i][key] for i in train]) for key in ("B", "C")]
    trace = []
    for iteration in range(80):
        opt.zero_grad(set_to_none=True)
        z = gate.probabilities(X, gate.weight)[..., 1:]
        loss = losses(z, B, C).sum() / 6 + 1e-7 * gate.weight.square().sum()
        if not torch.isfinite(loss):
            raise ArithmeticError("loss")
        loss.backward()
        assert torch.isfinite(gate.weight.grad).all()
        if iteration in (0, 19, 39, 59, 79):
            trace.append(float(loss.detach()))
        opt.step()
    return gate.weight.detach().clone(), trace


@torch.no_grad()
def evaluate(panel, x, w):
    dist = RevisionGate.probabilities(x, w)
    assert abs(dist.sum(-1) - 1).max() < TOL and dist.min() >= 0
    z = dist[..., 1:]
    values = -losses(z[panel["rows"]], panel["b"], panel["c"])
    score = torch.zeros(24, dtype=torch.float64).index_add_(0, panel["key"], values)
    joint = -losses(z, panel["B"], panel["C"]).sum()
    return score.numpy(), float(joint)


def report(folder):
    audit = data.report(folder)
    ref = data.references()
    assert t.sha(t.path("5039-branch-replay.json")) == REPLAY
    previous = json.loads(t.path("5039-branch-replay.json").read_text())
    assert ref["keys"] == previous["keys"]
    whole = np.array([k.endswith("/all") for k in ref["keys"][:24]])
    assert whole.sum() == 4
    metric = np.where(whole, 0.75 / 4, 0.25 / 20)
    main = np.tile(whole, 2)
    panels = []
    for n in range(8):
        with np.load(data.path(n, folder)) as z:
            panels.append(prepare(z, whole))
    all_scores = {}
    trained = {}
    peak = 0.0
    results = {}
    reuse = {}
    for a, arm in enumerate(t.ARMS):
        by_method = {}
        fitted = {}
        for mode in FIT:
            x = [features(d, a, mode) for d in panels]
            folds = []
            tests = (mode, *SWAPS) if mode == "internal" else (mode,)
            for j in tests:
                by_method[j] = np.zeros((8, 24))
            for held in range(4):
                train = [i for i in range(8) if i % 4 != held]
                shared = (mode, held)
                if (
                    mode in ("relationOff", "direct", "untied", "mlp")
                    and shared in reuse
                    and all(torch.equal(x[i], reuse[shared][0][i]) for i in train)
                ):
                    _, w, trace = reuse[shared]
                else:
                    w, trace = learn(panels, x, train)
                    if mode in ("relationOff", "direct", "untied", "mlp"):
                        reuse[shared] = (x, w, trace)
                folds.append(
                    {
                        "held": [held, held + 4],
                        "trained": train,
                        "weights": w.tolist(),
                        "trace": trace,
                    }
                )
                for n in (held, held + 4):
                    for j in tests:
                        obs = x[n] if j == mode else features(panels[n], a, j)
                        score, loss = evaluate(panels[n], obs, w)
                        peak = max(peak, abs(loss - score @ metric))
                        by_method[j][n] = score
            fitted[mode] = folds
            print(arm, mode, flush=True, file=sys.stderr)
        assert peak < 1e-12
        trained[arm] = fitted
        means = {k: v.reshape(2, 4, 24).mean(1).ravel() for k, v in by_method.items()}
        old = [
            previous["results"][f"six/expanded/internal/{arm}/{mode}"]["gain"]
            for mode in t.MODES
        ]
        current = means["internal"]
        controls = {k: v for k, v in means.items() if k != "internal"}
        controls["F"] = np.array(ref["fixed"])
        wins = {
            k: int((current[main] > v[main] + TOL).sum()) for k, v in controls.items()
        }
        ties = {
            k: int((abs(current[main] - v[main]) <= TOL).sum())
            for k, v in controls.items()
        }
        joint = np.vstack(
            [means[k][main] for k in ("initial", "current", "dropChange")]
        )
        losses_ = [
            k
            for k, q in zip(ref["keys"], current, strict=True)
            if not k.endswith("/all") and q < -TOL
        ]
        results[arm] = {
            "wins": wins,
            "ties": ties,
            "changeWins": int((current[main] > joint.max(0) + TOL).sum()),
            "gain": float(current[main].mean()),
            "previous": old,
            "losses": losses_,
            "pass": min(wins.values()) == 8 and not losses_,
        }
        all_scores[arm] = {
            k: {"means": means[k].tolist(), "panels": v.tolist()}
            for k, v in by_method.items()
        }
    return {
        "registration": REG,
        "run": 5049,
        "keys": ref["keys"],
        "replay": REPLAY,
        "checks": audit,
        "trainScoreError": peak,
        "weights": trained,
        "scores": all_scores,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, default=t.ROOT)
    if not __debug__:
        parser.error("Assertions required")
    torch.set_num_threads(4)
    print(
        json.dumps(
            report(parser.parse_args().folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
