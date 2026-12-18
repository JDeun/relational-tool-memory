"""R1895. Does a factual context about change in support help a joint RTM write?"""

import json
import sys
from math import log
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_probe_impact as prior
import torch

study = prior.study
base = study.net.base
LOCK = "94708ca2069b3f8fbac3e1ae23ea9d3563ed94c0b973dbed469426990fca4c9d"
PATH = prior.PATH.with_name("rtm-autoresearch-1895-context.npz")
TIMES = PATH.with_name("rtm-autoresearch-1895-times.json")
KINDS = study.KINDS + ("reverse",)
READS = KINDS + ("exchanged", "neutral")
PROMPTS = tuple(
    base.PROMPT.replace(
        " State:", f" Later evidence {verb} support for the past report. State:"
    )
    for verb in ("weakens", "maintains", "strengthens")
)


def direction(x):
    a = x[..., 1, 6]
    assert torch.isfinite(a).all()
    return (a > log(1.1)).long() - (a < -log(1.1)).long()


def route(x, kind):
    assert kind in READS
    category = direction(x)
    if kind == "neutral":
        return torch.zeros_like(category)
    return -category if kind in ("reverse", "exchanged") else category


class Reader:
    def __init__(self, path, prompts=PROMPTS):
        self.model = base.attention.qwen.Frozen(path)
        self.before = self.model.ordinary()
        self.readers = []
        self.prompts = prompts
        self.positions = []
        for prompt in prompts:
            ids = self.model.tokenizer(prompt, return_tensors="pt").input_ids[0]
            words = [self.model.tokenizer.decode(int(tok)) for tok in ids]
            assert words.count(" experience") == words.count(" relation") == 1
            positions = [words.index(w) for w in (" experience", " relation")]
            assert positions[0] < positions[1]
            if prompts == PROMPTS:
                assert positions == base.attention.POSITIONS
            self.positions.append(positions)
            with (
                patch.object(base.attention, "POSITIONS", positions),
                patch.object(base, "PROMPT", prompt),
                patch.object(base.attention.qwen, "Frozen", return_value=self.model),
            ):
                self.readers.append(study.net.Reader(path))
        assert len(set(prompts)) == 3 and all(
            r.base.net is self.model for r in self.readers
        )

    def context_score(self, z, kind, x):
        category = route(x, kind)
        assert len(z) == len(x)
        outputs = []
        indices = []
        for direction_id, reader in zip((-1, 0, 1), self.readers, strict=True):
            idx = torch.where(category == direction_id)[0]
            if len(idx) == 0:
                continue
            s = reader.score(z[idx], kind if kind in study.KINDS else "internal")
            if kind == "direct":
                s = s.roll(direction_id, -1)
            outputs.append(s)
            indices.append(idx)
        return torch.cat(outputs)[torch.argsort(torch.cat(indices))]

    @torch.no_grad()
    def audit(self, x, b, w):
        checks = []
        for j, (r, prompt) in enumerate(zip(self.readers, self.prompts, strict=True)):
            idx = torch.where(direction(x) == j - 1)[0]
            assert len(idx) >= 8
            idx = idx[torch.linspace(0, len(idx) - 1, steps=8).long()]
            a = x[idx]
            z = study.write(a, w)
            with (
                patch.object(base, "PROMPT", prompt),
                patch.object(base.attention, "POSITIONS", self.positions[j]),
            ):
                checks.append(study.check(r, a, b[idx], w))
            s = self.context_score(z, "internal", a)
            torch.testing.assert_close(s, r.score(z, "internal"), rtol=0, atol=1e-11)
            for name in ("neutral", "exchanged", "internal"):
                for mask in ([1, 0], [0, 1], [0, 0]):
                    score = self.context_score(z * z.new_tensor(mask), name, a)
                    assert score.abs().max() < 1e-9
        return list(checks[0]), np.asarray([list(c.values()) for c in checks])


@torch.no_grad()
def read(reader, x, b, w, kind):
    scores = torch.cat(
        [reader.context_score(study.write(t, w), kind, t) for t in x.split(256)]
    )
    p = study.predict(b, scores).reshape(2, -1)
    assert p.shape == (2, 15746) and 0 <= p.min() <= p.max() <= 1
    return p.numpy()


def prepare(path, *, reader_type=Reader):
    assert study.sha(prior.PATH) == LOCK
    fit = prior.fit
    tx, tb, y = study.training(fit.data.PATH, fit.LOCK, fit.data.LOCK)
    inputs = (prior.previous.checked(tx), tb, y)
    hx, hb, lag = study.held()
    a = prior.previous.checked(hx).reshape(-1, 2, 8)
    b = hb.reshape(-1, 3, 2)
    with np.load(prior.PATH, allow_pickle=False) as f:
        schedule = torch.from_numpy(f["schedule"])
        np.testing.assert_array_equal(f["lag"], lag)
        assert str(f["held"]) == study.HELD and str(f["source"]) == fit.LOCK
    start = perf_counter()
    reader = reader_type(path)
    times = {"load": perf_counter() - start, "train": {}, "read": {}}
    print("load", times["load"], flush=True)
    weights = []
    losses = []
    forecasts = []
    for kind in READS:
        if kind in KINDS:
            start = perf_counter()
            w, loss = study.fit(reader, kind, inputs, schedule, contextual=True)
            times["train"][kind] = perf_counter() - start
            weights.append(w)
            losses.append(loss)
        else:
            w = weights[0]
        start = perf_counter()
        forecasts.append(read(reader, a, b, w, kind))
        times["read"][kind] = perf_counter() - start
        print(kind, times["train"].get(kind), times["read"][kind], flush=True)
        if kind == "internal":
            keys, checks = reader.audit(a, b, w)
    after = reader.model.ordinary()
    assert after.shape == (6, 248320) and torch.equal(after, reader.before)
    assert all(v.grad is None for v in reader.model.model.parameters())
    return {
        **getattr(reader, "diagnostics", {}),
        "prior": np.array(LOCK),
        "held": np.array(study.HELD),
        "source": np.array(fit.LOCK),
        "names": np.array(READS),
        "trained": np.array(KINDS),
        "prompts": np.array(reader.prompts),
        "checks": checks,
        "checkNames": np.array(keys),
        "ordinary": np.array([len(after), 0]),
        "weights": torch.stack(weights).numpy(),
        "loss": np.asarray(losses),
        "predictions": np.stack(forecasts),
        "lag": lag,
        "schedule": schedule.numpy(),
        "trainContext": direction(tx).numpy(),
        "heldContext": direction(hx).numpy(),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(study.sha(PATH), doc["checks"])
