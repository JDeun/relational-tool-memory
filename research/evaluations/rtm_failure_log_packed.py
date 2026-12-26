"""Restore prompt order and pack read-only inputs for the reliability adapter."""

import json

import numpy as np
import rtm_failure_log_calibration as source

io = source.io
LOCK = "8fa046a65b789721134a07fad5ec70e3d44af729"
LABELS = "a816d36d9a826018fa2ffc2e4d8a00bd072eec97dd7fbddc572083b8fe5892e0"
TEXT = "47b4e5dd96607189ac27abebe7e84c04edf7c681d395d7211bf6e965be2c9739"
SHA = (
    "16b54baf13d1e171b7915f5ba55993ab45d2739c4626d4118b3b4c54820edee7",
    "a8051f9977029e83fb9fbeabf12224b20eba4c656e82363fe6feacd06da16769",
)
DEST = io.ROOT / "rtm-autoresearch-5824-failure-log-packed.json"


def report():
    idx = np.argsort(source.order())
    train = io.load(source.DEST, LABELS)
    prompts = io.load(source.TEXT, TEXT)
    np.testing.assert_array_equal(
        prompts["messages"][idx].reshape(8, 2), train["messages"]
    )
    data = {"calibration": train["calibration"]}
    for j, name in enumerate(("qwen", "gemma")):
        path = DEST.with_name(f"rtm-autoresearch-{5822 + j}-failure-log-{name}.json")
        raw = io.load(path, SHA[j])
        meta = json.loads(path.read_text())
        if (
            meta["source"] != TEXT
            or meta["name"] != name
            or meta["ordinary"] != [6, 0]
            or meta["registration"] != source.REG
            or raw["lengths"].sum() != len(raw["tokens"])
        ):
            raise ValueError("Unverified language readout")
        cap = meta["softcap"]
        logits = raw["projected"]
        np.testing.assert_allclose(
            raw["logits"],
            cap * np.tanh(logits / cap) if cap else logits,
            rtol=0,
            atol=1e-3,
        )
        data[name] = raw["mlpInput"][idx].reshape(8, 2, 2, -1).astype(float)
    return (
        {
            "run": 5824,
            "registration": source.REG,
            "lock": LOCK,
            "models": SHA,
            "source": LABELS,
            "text": TEXT,
            "axes": "calibration=development tool,sequence,match including label; qwen and gemma=tool,original setting,option order,coordinate",
        },
        data,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
