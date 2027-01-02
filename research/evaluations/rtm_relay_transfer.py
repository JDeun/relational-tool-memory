"""Independent transfer with frozen estimators. Fit states are the only checkpoint inputs."""

import hashlib
import json
import lzma
import math
import sys
from pathlib import Path

import numpy as np
import torch
from rtm_relay_models import latent, source_logits
from rtm_relay_protocol import Evidence
from rtm_relay_revision import Shift
from rtm_relay_shift import _historical, _quality
from rtm_relay_update import FAMILIES, decisions
from rtm_relay_world import Probe, World
from torch.nn.functional import logsigmoid

ROOT = Path("research/results/rtm-relay-500")
METHODS = (
    "learn",
    "fixed",
    "mute",
    "once",
    "uniform",
    "rewire",
    "misbind",
    "shift",
    "estimated",
    "half",
    "blind",
    "known",
)


class Independent(Shift):
    """Independent prior over the age of the two historical sources."""

    def forward(self, tags, reports, audit, mode="estimated"):
        pref, same, rows = latent(tags, reports, audit)
        reliability = self.confidence.double()[tags][:, None]
        z = reliability[..., 0, None] + pref.double() * (
            reliability[..., 1, None] - reliability[..., 0, None]
        )
        yes = logsigmoid(z)
        no = logsigmoid(-z)
        likelihood = (audit[:, None] * yes + (1 - audit[:, None]) * no).sum(-1)
        cube = likelihood.reshape(-1, 3, 3, 2)
        # Vary only the relevant stage's hypothetical historical role.
        audit_mass = []
        for i in (0, 1):
            scores = cube[..., i]
            diff = torch.logaddexp(
                scores.roll(-1, 1 + i), scores.roll(1, 1 + i)
            ) - math.log(2)
            odds = (
                self.log_odds.double()
                if mode == "estimated"
                else torch.zeros((), dtype=torch.double)
            )
            audit_mass.append(
                torch.logaddexp(scores + logsigmoid(-odds), diff + logsigmoid(odds))
            )
        checks = sum(audit_mass).reshape(-1, 9)
        if mode == "blind":
            checks = torch.zeros_like(checks)
        bad = no - math.log(3)
        votes = source_logits(rows, yes - bad)
        mass = votes.logsumexp(-1) + bad[:, :, [0, 0, 1, 1, 1, 1]].sum(-1)
        w = (checks + mass.sum(-1) + self.coupling.double() * same.double()).softmax(-1)
        return w, votes.softmax(-1), checks


def reference():
    q = Independent().double()
    high = torch.tensor([0.96, 0.89, 0.94, 0.98], dtype=torch.double)
    low = torch.tensor([0.28, 0.47, 0.39, 0.34], dtype=torch.double)
    with torch.no_grad():
        q.confidence.copy_(torch.logit(torch.stack((low, high), 1)))
        q.coupling.fill_(math.log((0.74 + 0.26 / 3) / (0.26 / 3)))
        q.log_odds.zero_()
    return q.eval()


def models(fit):
    result = {}
    for key in ("learn", "fixed", "once", "shift", "estimated", "blind", "half"):
        model = FAMILIES[key]() if key in FAMILIES else Independent()
        checkpoint = fit[key if key in FAMILIES else "shift"]["weights"]
        model.load_state_dict(
            {name: torch.tensor(value) for name, value in checkpoint.items()},
            strict=True,
        )
        result[key] = model.eval()
    result["known"] = reference()
    return result


def draw(seed, size=2048):
    rng = np.random.default_rng(seed)
    tags = np.repeat(rng.integers(0, 4, (size, 1)), 2, axis=1)
    current = rng.integers(3, size=(size, 2))
    current[:, 1] = np.where(rng.random(size) < 0.74, current[:, 0], current[:, 1])
    task = rng.integers(4, size=size)
    past = _historical(current, task, rng)
    audit = (rng.random((size, 2, 3)) < _quality(tags, past)).astype(int)
    truth = rng.integers(4, size=(size, 6))
    probs = _quality(tags, current)[:, [0, 0, 1, 1, 1, 1]]
    reports = (
        truth[:, :, None]
        + (rng.random((size, 6, 3)) >= probs) * rng.integers(1, 4, (size, 6, 3))
    ) % 4
    return World(Evidence(tags, reports, audit), truth, task, np.zeros(size, dtype=int))


def trial(rep):
    checkpoint = (ROOT / f"second{rep}.json.xz").read_bytes()
    nets = models(json.loads(lzma.decompress(checkpoint))["fresh"]["fit"])
    seed = 498501001 + 10000 * (rep - 1)
    world = draw(seed)
    records = {}
    for mode in METHODS:
        bank = [[Probe(r) for r in world.truth] for _ in range(2)]
        values, _ = decisions(
            nets, mode, world.evidence, lambda k, i, a, tools=bank: tools[k][i](a)
        )
        assert all(t.used for t in bank[0])
        assert [t.used for t in bank[1]] == (values[:, 4] >= 0).tolist()
        records[mode] = values.tolist()
    return {
        "rep": rep,
        "seed": seed,
        "source": hashlib.sha256(checkpoint).hexdigest(),
        "truth": world.truth.tolist(),
        "task": world.task.tolist(),
        "evidence": {k: v.tolist() for k, v in vars(world.evidence).items()},
        "records": records,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            trial(int(sys.argv[1])),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
