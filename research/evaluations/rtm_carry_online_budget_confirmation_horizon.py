"""R5555–5556. Alter only the candidate endpoint in the matched trust problem."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_reversal as previous
import torch

m = previous.m
score = m.score
source = m.source
REG = "6a3fef5ad3ab695d123f0cac2a3e86a32786ab54"
LOCK = "1f3cecc8e80904cbf1193ecd64f147f2b6710c94a081e6b1e31fa2d479bd6264"
DIRECT = "bef764ef4f94d5da77ec5f2dea8ffead9a0311f97b9163913ec6805d57f40944"
VIEWS = {5555: "allFour", 5556: "shortBoth"}


def path(run):
    if run not in VIEWS:
        raise ValueError("Unknown duration experiment")
    return source.ROOT / f"rtm-autoresearch-{run}-confirmation-horizon.json"


class Study(m.Study):
    endpointName = "allFour"

    def endpoint(self, t, h, b, k, u, v):
        old = np.stack([u, v])
        flat = self.flat[:, 1, t][:, h, b, k]
        log = self.log[:, :, t][:, :, h, b, k]
        duration = self.duration[1, t][h, b, k]
        return score.alternatives(old, flat, log, duration)[
            score.NAMES.index(self.endpointName)
        ]


class Short(Study):
    endpointName = "shortBoth"


def compare(case, retained, flip, other=None):
    peak = max(max(retained["means"]), max(flip["means"]), case["externalMax"])
    if other is not None:
        peak = max(peak, other["means"][0])
    case["thresholdExcludingTarget"] = peak
    case["pass"] = bool(case["pass"] and case["means"][0] > peak)
    case["environmentChange"] = (
        np.array(case["byEnvironment"])[:, 0]
        - np.array(retained["byEnvironment"])[:, 0]
    ).tolist()


@torch.no_grad()
def report(root, run):
    if run not in VIEWS:
        raise ValueError("Invalid endpoint")
    assert source.sha(previous.DEST) == LOCK and source.sha(m.DEST) == previous.PARENT
    assert source.sha(score.DEST) == DIRECT and source.sha(m.prior.DEST) == m.LOCK
    assert source.sha(score.span.DEST) == score.LOCK
    direct, span, penalty, retained, flip = [
        json.loads(p.read_text())
        for p in (score.DEST, score.span.DEST, m.prior.DEST, m.DEST, previous.DEST)
    ]
    files = m.hashes()
    assert files == retained["files"] and direct["files"] == files["onset.npz"]
    assert (
        tuple(direct["names"]) == score.NAMES and tuple(flip["names"]) == previous.NAMES
    )
    assert tuple(retained["names"]) == m.NAMES and retained["source"] == DIRECT
    assert flip["parent"] == previous.PARENT
    other = None
    peer = None
    if run == 5555:
        peer = source.sha(path(5556))
        other = json.loads(path(5556).read_text())
        assert (
            other["run"] == 5556
            and other["registration"] == REG
            and other["files"] == files
        )
        assert other["endpoint"] == VIEWS[5556] and other["source"] == LOCK
    cls = Study if run == 5555 else Short
    assert cls.endpointName == VIEWS[run]
    results, beta, ref = m.g.evaluate(root, cls, fit=m.solve)
    for name, x in results.items():
        m.audit(
            x,
            direct[name],
            span[name],
            penalty[name],
            index=score.NAMES.index(cls.endpointName),
        )
        compare(x, retained[name], flip[name], other[name] if other else None)
    assert files == m.hashes()
    if peer:
        assert source.sha(path(5556)) == peer
    return {
        "run": run,
        "registration": REG,
        "source": LOCK,
        "parent": previous.PARENT,
        "direct": DIRECT,
        "endpoint": cls.endpointName,
        "peer": peer,
        "files": files,
        "names": m.NAMES,
        "windows": ref["windows"],
        "axes": retained["axes"],
        "views": m.VIEWS,
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "penalty": m.r.base.PENALTY,
        "pass": all(v["pass"] for v in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("run", type=int, choices=VIEWS)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = report(a.root, a.run)
    m.r.pool.prev.cache.write(path(a.run), result)
    print(result["pass"])
