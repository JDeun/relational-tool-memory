"""R9619. Losslessly pool six past panels without transferring the test text."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m


def pack(x):
    rows = np.ascontiguousarray(x.reshape(-1, x.shape[-1]))
    if (
        x.dtype != np.float32
        or x.shape[:3] != (2, 96, 16)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Expected FP32 historical endpoints")
    # Preserve signed zeros as well. No quantization or approximate deduplication.
    values, inverse = np.unique(rows.view(np.uint32), axis=0, return_inverse=True)
    return values.view(np.float32), inverse.reshape(2, 96, 16).astype(np.int32)


def unpack(data):
    result = {"labels": data["labels"]}
    for key in ("q_x", "q_z", "g_x", "g_z"):
        result[key] = data[key][data[key + "_rows"]]
    return result


def report():
    y = []
    sources = []
    for mod, n, raw in m.TRAIN:
        y.append(m.focus.labels(mod.read(n)["index"]))
        sources.extend((n, raw, raw + 1))
    out = {"labels": np.stack(y).reshape(96, 16, 2).astype(bool)}
    for i, name in enumerate("qg"):
        panels = [mod.read(n + i) for mod, _, n in m.TRAIN]
        for k in "xz":
            key = name + "_" + k
            v = np.concatenate([row[k] for row in panels], axis=1).reshape(
                2, 96, 16, -1
            )
            out[key], out[key + "_rows"] = pack(v)
            np.testing.assert_array_equal(
                out[key][out[key + "_rows"]].view(np.uint32), v.view(np.uint32)
            )
    return {
        "run": 9619,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in sources],
        "layout": "Six previously scored panels. FP32 X/Z tables and exact row indices by model, side, context, item. Signed targets derived only from their own historical report bits. No evaluation inputs.",
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9619, "pack"), *report())
