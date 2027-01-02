"""R8852. Check delayed monitoring, then replay both frozen two-cache tasks."""

import numpy as np
import rtm_repair_memodaycadence_verify as cadence
import rtm_repair_memodayplatform_data as platform
import rtm_repair_memodaypush_data as room
import rtm_repair_memodayrepeatflip_data as data
from rtm_repair_memodayopposite_verify import table

SOURCES = (8813, 8815, 8816, 8817, 8826, 8828, 8829, 8830, 8848, 8849, 8850, 8851)
eq = np.testing.assert_array_equal


def reader_tables(study, base, key):
    """Check the raw native and contrast digits before using any frozen answer."""
    future = study.read(base)["future"]
    lock = study.read(base + 4)
    tables = []
    for i in range(2):
        scores = study.read(base + 2 + i)["scores"]
        counts = table(future, scores, lock[key][i], lock["contrast"][i])
        # Only paired codes are allowed: 4 + 2*chosen_source + actual_source.
        tables.append(counts[:, 4:])
    return np.stack(tables)


def reader_hits(tables, choice, source):
    """Each stream cycles through all 64 prompt positions sixteen times."""
    eq(tables.shape, (2, 2, 3, 4, 64))
    eq(choice.shape, (4, 64, 128, 8))
    eq(source.shape, (64, 128, 8))
    positions = np.arange(64).reshape(8, 8)[np.arange(128) % 8]
    code = 2 * choice + source
    result = np.empty((2, 2, 4, 4, 64), dtype=np.int64)
    result[:, :, :3] = tables[:, :, :, code, positions].sum((-1, -2), dtype=np.int64)
    result[:, :, 3] = 4 * np.count_nonzero(choice == source, axis=(-1, -2))
    return result


def compare(hits):
    """Signal versus ignore, direct, explicit and disabled on paired streams."""
    eq(hits.shape, (2, 2, 4, 4, 64))
    internal = hits[:, :, 0, 3]
    baselines = np.stack(
        (hits[:, :, 0, 0], hits[:, :, 3, 3], hits[:, :, 1, 3], hits[:, :, 2, 3]), axis=2
    )
    diff = internal[:, :, None] - baselines
    delta, ci = cadence._paired(diff, 4096)
    total = diff.sum(-1)
    unit = 64 * 4096
    return {
        "readerHits": hits,
        "readerDelta": delta,
        "readerCI": ci,
        "transfer": (200 * total[:, :, 0] >= unit) & (ci[:, :, 0, 0] > 0),
        "unique": ((100 * total[:, :, 1:] >= unit) & (ci[:, :, 1:, 0] > 0)).all(-1),
    }


def report():
    public, policy, hidden, score = map(data.read, range(8848, 8852))
    result = cadence.summarize(*cadence.check(public, policy, hidden), hidden["regime"])
    tables = np.stack(
        [
            reader_tables(room, 8813, "pred"),
            reader_tables(platform, 8826, "native"),
        ]
    )
    # The first observation panel is the 75% condition. The direct path is
    # identical across the two tasks and the two backbones for every stream.
    hits = reader_hits(tables, policy["choice"][0], hidden["source"])
    eq(hits[0, 0, 3], 4 * result["hits"][0])
    result.update(compare(hits))
    for name, expected in result.items():
        eq(score[name].shape, expected.shape, err_msg=name)
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[name], expected, atol=1e-14, rtol=1e-13, err_msg=name
            )
        else:
            eq(score[name], expected, err_msg=name)
    return {
        "run": 8852,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in SOURCES],
        "layout": "Delayed-source replay and raw two-cache contrasts on room and platform prompts. Reader verdicts by task and backbone.",
    }, {
        "reproduced": np.ones((2, 4), dtype=bool),
        **{k: result[k] for k in ("passed", "efficient", "transfer", "unique")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8852, "verify"), *report())
