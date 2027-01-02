"""Run paired trials and record complete trajectories without access to grading."""

import hashlib
import json
import sys

from rtm_preserve_layer import indices, load
from rtm_preserve_observe import Observe
from rtm_preserve_world import new
from rtm_preserve_writer import MODES, edit, initial


def bits(values):
    return "".join(str(int(v)) for v in values)


def stamp(w):
    return hashlib.sha256(w.astype("<f8").tobytes()).hexdigest()


def install_read(model, query, w):
    model.install(w)
    v = model.coeff.numpy()[: len(w)]
    assert v.tobytes() == w.tobytes()
    logits = model(query)[0]
    return [stamp(v), bits(logits.argmax(1).numpy() == 0)]


def run_world(model, seed, family, budget):
    world = new(seed, family)
    history = world.history()
    observer = Observe(history)
    past, query = indices(observer.labels)
    b = model.base.numpy()
    bx = b[past]
    f = model.features.numpy()
    events = []
    states = {}
    tracks = {}
    for d in (48, 16):
        w0 = initial(f[past, :d], bx, observer.belief)
        states[d] = {k: w0.copy() for k in MODES}
        tracks[str(d)] = {"first": w0.tolist(), "waves": []}

    for _ in range(4):
        anchor, reported = world.next_alert()
        old = observer.belief
        provisional = list(old)
        provisional[anchor] = reported
        journals = {}
        proposals = {}
        for d, m in states.items():
            x = f[past, :d]
            before = m["select"]
            dirty = edit(x, bx, before, old, provisional, "select")
            proposals[d] = dirty.tolist()
            journals[d] = [
                install_read(model, query, w) for w in (before, dirty, before)
            ]
            assert journals[d][0] == journals[d][2]

        info = observer.resolve(anchor, reported, world.check, budget)
        events.append({"anchor": anchor, "reported": reported, "observation": info})
        for d, m in states.items():
            x = f[past, :d]
            prior = m["select"].copy()
            for k in MODES:
                m[k] = edit(x, bx, m[k], old, observer.belief, k)
            applied = m["select"]
            j = journals[d]
            j.extend(install_read(model, query, w) for w in (applied, prior))
            replay = edit(x, bx, prior, old, observer.belief, "select")
            j.append(install_read(model, query, replay))
            assert j[4] == j[0] and j[5] == j[3]
            votes = dict(
                zip(
                    MODES,
                    map(bits, model.decisions(query, list(m.values()))),
                    strict=True,
                )
            )
            assert votes["select"] == j[3][1]
            # No MLP edit needed to read the external dual result.
            external = bits(b[query] + f[query, :d] @ m["kernel"] >= 0)
            assert votes["kernel"] == external
            tracks[str(d)]["waves"].append(
                {
                    "states": {k: w.tolist() for k, w in m.items()},
                    "predictions": votes,
                    "journal": j,
                    "provisional": proposals[d],
                }
            )
    return {
        "seed": seed,
        "family": family,
        "budget": budget,
        "history": history,
        "events": events,
        "tracks": tracks,
    }


def main(which):
    model, meta = load(("06", "17")[which])
    trials = [
        run_world(
            model, 504101001 + batch * 1000 + i, "linked" if i < 24 else "noisy", budget
        )
        for batch in range(2)
        for i in range(48)
        for budget in (1, 2)
    ]
    print(
        json.dumps(
            {"model": meta, "trials": trials}, allow_nan=False, separators=(",", ":")
        )
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
