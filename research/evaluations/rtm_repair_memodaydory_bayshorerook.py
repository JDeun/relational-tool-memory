"""One late test may be moved into the intended context. The scored event remains fresh."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_reedharborwren as f
from rtm_repair_memodaydory_reedharborwren import q, s

SEEDS = range(158201001, 158201005)


class Device:
    def __init__(self, rng, n, low):
        t = q.World(rng, n, 1)
        self.original = t
        self.x = t.x._replace(left=t.x.right, right=t.x.left) if low else t.x
        self._new = t.origin ^ int(low)

    def past(self):
        t = self.original
        mode, left, right = t.obs
        req = (np.where(t.pick, left, right) + 1) % 4
        reply = np.stack([t.intervene(i, t.pick[i], req[i]) for i in range(7)])
        return q.Log(mode[:7], left[:7], right[:7], t.pick[:7], req[:7], reply)

    def final(self, log, move):
        t = copy.copy(self.original)
        switch = move & (t._source[7] != self._new)
        mode, left, right = (row.copy() for row in t.obs)
        left[7], right[7] = (
            np.where(switch, right[7], left[7]),
            np.where(switch, left[7], right[7]),
        )
        mode[7] = move
        t._source = t._source.copy()
        t._source[7] = np.where(move, self._new, t._source[7])
        t.obs = (mode, left, right)
        req = (np.where(t.pick[7], left[7], right[7]) + 1) % 4
        ans = t.intervene(7, t.pick[7], req)
        assert t.calls == 8 * len(move)
        latest = (mode[7], left[7], right[7], t.pick[7], req, ans)
        return q.Log(*(np.concatenate((a, b[None])) for a, b in zip(log, latest)))

    def grade(self, votes):
        return {
            k: q.score(self.original.answer, votes["memory"], y)
            for k, y in votes.items()
        }


def value(model, dist, context):
    group = q.STATES[:, 1] == 0
    val = 0.0
    for side in (0, 1):
        rates = np.where(q.STATES[:, context] == side, model.high, model.low)
        for likelihood in (rates, 1 - rates):
            val += 0.5 * np.maximum(
                dist @ (likelihood * group), dist @ (likelihood * ~group)
            )
    return val


def pick(gain, coin):
    gap = gain[1::2] - gain[::2]
    side = np.where(abs(gap) <= 1e-12, coin, gap > 0)
    return np.column_stack((~side, side)).ravel()


def trial(seed, k, trained, n=2048):
    rng = np.random.default_rng(seed)
    model, base, ops = trained
    peers = q.World(rng, 7 * n, 3 if k % 2 else 0)
    device = Device(rng, n, k in (1, 2))
    plog = peers.record()
    history = device.past()
    alternatives = np.array([model.switch, 1 - model.switch])
    peer_mass = q.factors(q.evidence(model, q.counts(plog))) @ f.prior(alternatives).T
    weights = peer_mass.reshape(-1, 14, 2).prod(1)
    w = weights / weights.sum(1, keepdims=True)
    prior = f.prior(np.repeat(w, 2, axis=0) @ alternatives)
    before = q.factors(q.evidence(model, q.counts(history))) * prior
    dist = before / before.sum(1, keepdims=True)
    error = 0.0
    gain = value(model, dist, 1) - value(model, dist, 0)
    confidence = abs(q.trust(device.x, dist))
    coin = rng.random(n) < 0.5
    policy = {
        "memory": pick(gain, coin),
        "random": pick(0 * gain, coin),
        "weak": pick(-confidence, coin),
        "strong": pick(confidence, coin),
        "old": np.zeros(2 * n, bool),
    }
    actual = f.prior(
        np.repeat(w, 2, axis=0) @ np.array([model.switch, 1 - model.switch])
    )
    answers = {}
    picks = {}
    for key, move in policy.items():
        if key != "old":
            assert np.all(move.reshape(n, 2).sum(1) == 1)
        picks[key] = (
            int((move[::2] != policy["memory"][::2]).sum()) if key != "old" else n
        )
        trace = device.final(history, move)
        weight = q.factors(q.evidence(model, q.counts(trace))) * actual
        post = weight / weight.sum(1, keepdims=True)
        r = q.trust(device.x, post)

        def predict(r, arm="memory"):
            return s.forward(base, *s.inputs(device.x), r, ops[arm], arm)[0]

        p = predict(r)
        answers[key] = p.argmax(1)
        if key == "memory":
            _, ref, _, e = f.update(model, plog, trace)
            direct = s.hidden(
                base, device.x, q.trust(device.x, ref), ops["memory"], "direct"
            )[0]
            error = max(error, e, float(np.max(abs(direct - p))))
            answers.update(
                direct=direct.argmax(1),
                alone=predict(q.margin(model, trace, device.x)).argmax(1),
                rule=q.choose(device.x, r),
                adapter=predict(r, "adapter").argmax(1),
                output=predict(r, "output").argmax(1),
            )
    assert error < 2.0e-12
    np.testing.assert_array_equal(answers["direct"], answers["memory"])
    assert peers.calls == 112 * n
    return {"scores": device.grade(answers), "error": error, "picks": picks}


def batch(seed):
    trained = s.train(seed)
    return [trained[0], [trial(seed + 100 * k, k, trained) for k in range(4)]]


def study(seeds):
    return [batch(t) for t in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
