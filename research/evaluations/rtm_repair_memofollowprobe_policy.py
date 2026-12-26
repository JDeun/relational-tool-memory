"""R8188. Choose which original to check for the downstream request."""

import numpy as np
import rtm_repair_memofollowblock_data as source
import rtm_repair_memolinkfeedback_policy as stream
from rtm_repair_memofollowuse_policy import ordering

io, PINS = source.io, source.PINS
REG = "4d6215224c8b631c4d156007030b35bd1e09b5ad"
SEED = 818801


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofollowprobe-{label}.json"


DEST = file(8188, "policy")


def prepare(bits, actions):
    idx = ordering(bits)
    if actions.shape != (2, 128, 8, 23) or not np.isin(actions, (0, 1)).all():
        raise ValueError("Unexpected policy")
    return (
        np.take_along_axis(actions, idx[None, :, :, None], axis=2)
        .reshape(2, 128, 2, 4, 23)
        .astype(bool)
    )


def act(prob, count, calibration, original, flips, table, index, infer):
    reports = original[:, 2:4] ^ flips
    record = []
    exact = np.column_stack((original, original[:, 2:4]))

    def reveal(choice):
        if (
            record
            or choice.shape != (2, 8192, 2, 23)
            or choice.dtype.kind not in "iu"
            or not np.isin(choice, [0, 1, 4, 5, 6]).all()
        ):
            raise ValueError("Expected a single batch of legal checks")
        selected = exact[np.arange(8192)[None, :, None, None], choice]
        record.append((choice.copy(), selected.copy()))
        return selected

    h = infer(
        prob.copy(),
        count.copy(),
        calibration.copy(),
        reports.copy(),
        table.copy(),
        index.copy(),
        reveal,
    )
    if len(record) != 1:
        raise ValueError("Expected exactly one final check")
    np.testing.assert_array_equal(h["choice"], record[0][0])
    np.testing.assert_array_equal(h["answer"], record[0][1])
    return dict(reports=reports, **h)


def report():
    from rtm_repair_memofollowprobe_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = source.public(io.load(source.DEST, PINS[8182]))
    a = io.load(source.file(8185, "policy"), PINS[8185])["actions"]
    table = prepare(d["bits"][128:], a)
    original = io.load(stream.source.DEST, PINS[8143])
    env, count, _, _ = stream.previous.world(True, SEED)
    public, archive, observations = stream.old.measure(original, env, accepts)
    prob = stream.old.base.prepare(public)
    public["currentFlags"] = public.pop("current")
    *_, calibration, flips = stream.noise(SEED)
    rng = np.random.default_rng(SEED + 7)
    index = np.concatenate([rng.permutation(128) for _ in range(64)])
    chosen = act(prob, count, calibration, observations, flips, table, index, infer)
    return {
        "run": 8188,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[i] for i in (8143, 8182, 8185)],
        "layout": "Choose the last source before seeing a trusted response. Each method sees two singleton reports and one original. Forecast current and all three future states.",
    }, dict(
        **public,
        archive=archive,
        calibration=calibration,
        count=count,
        prob=prob,
        index=index,
        **chosen,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
