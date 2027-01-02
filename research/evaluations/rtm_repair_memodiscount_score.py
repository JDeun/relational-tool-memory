"""R8258. Execute the scheduled current checks once all five policies are locked."""

import numpy as np
import rtm_repair_memodiscount_data as p
from rtm_repair_memoauditwhich_policy import DEST as AUDIT
from rtm_repair_memodiscount_metrics import metrics
from rtm_repair_memodispute_score import outcomes, submit
from rtm_repair_memohardpass_policy import DEST as STRICT
from rtm_repair_memopeerfix_policy import DEST as PEER
from rtm_repair_memosplit_metrics import interference
from rtm_repair_memostaleone_policy import DEST as STALE

io, PINS = p.io, p.PINS
LOCK = "6c7966ce878d27873eb6d16371817b902163e9b985e5fac0df5b93a853af3a5d"
COMMIT = "d931821eb8c753722a5cd8a23ee38b17d0177a26"
SECOND = "1886511bce004223e64ae58ca0d49b025262116a23df7d258c84cb592ae23194"
THIRD = "1e7b11253126920354da1282cd59cb1e55a3aa6f07816d2619fb25c9e62743ad"
FOURTH = "3d2c5858cf65ae40ba17cc3edf9499a5fc1a0c4cab6882c7165b4ab9a5cfdbe9"
FIFTH = "997a8f110ed23380b4fac32c4cf0471f7177f4b85fb9920fed843abb4dddd738"
DEST = p.file(8258, "score")


def observe(d, h, source, call):
    ix = 128 + np.random.default_rng(p.SEED).permutation(128)
    kind = source["kind"][ix]
    group = source["group"][ix]
    bits = d["bits"][128:]
    np.testing.assert_array_equal(bits, p.states())
    where = h["states"] == h["choice"][..., None]
    np.testing.assert_array_equal(where.sum(-1), 1)
    reply = np.empty((2, 128), np.int64)
    for m, i in np.ndindex(2, 128):
        j = ix[i]
        receipt = bits[i, where[m, i].argmax()].copy()
        reply[m, i] = call(kind[i], receipt, source["transport"][j], source["lane"][j])
    # Only the scorer can read the unqueried labels.
    t = p.old.old.answers(bits, kind)
    np.testing.assert_array_equal(t[None].repeat(2, 0)[where].reshape(2, 128), reply)
    return reply, t, ~where, group, kind


def report():
    for n, f, digest in (
        (8257, p.file(8257, "policy"), LOCK),
        (8260, STALE, SECOND),
        (8263, STRICT, THIRD),
        (8266, AUDIT, FOURTH),
        (8269, PEER, FIFTH),
    ):
        if PINS.get(n) != digest:
            raise ValueError("All five policies must already be locked")
        io.load(f, digest)
    h = io.load(p.file(8257, "policy"), LOCK)
    d = io.load(p.DEST, PINS[8254])
    source = io.load(p.old.old.DEST, PINS[8167])
    reply, t, keep, g, k = observe(d, h, source, submit)
    top = h["topRule"][np.arange(2)[:, None], np.arange(128), reply, :, 0:1]
    a = np.concatenate((outcomes(h["actions"], reply), top), axis=-1)
    z = metrics(a, t, keep, g, h["restored"], h["general"])
    z.update(interference(h["top"], h["kl"]))
    z.update(reply=reply, target=t, keep=keep, group=g, kind=k)
    return {
        "run": 8258,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8254, 8257, 8260, 8263, 8266, 8269)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Adaptive minus always add, never add, no similarity, no reply, wrong reply, external, off, best direct and adaptive rule read.",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
