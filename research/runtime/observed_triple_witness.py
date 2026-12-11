import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

from qwen_physical_readout import decoder_job
from two_mode_factorized import verify_or_print


def physical_cases():
    evidence = sha256()
    cases, calls = [], 0
    for tool in ("compression", "csv"):
        for world in (0, 1):
            observations, saved_inputs = [], []
            for a in (0, 1):
                for b in (0, 1):
                    for repeat in range(4):
                        expected = a, b, a ^ b ^ world ^ int(repeat == 0)
                        observed = []
                        for role, bit in zip(("a", "b", "c"), expected, strict=True):
                            draw = sha256(f"rtm/156/{tool}/{world}/{a}/{b}/{repeat}/{role}".encode()).digest()
                            config = draw[0] & 1
                            option = config ^ bit
                            decode = decoder_job(tool, config, draw[1:])
                            actual = decode(option)
                            assert actual == bit
                            calls += 1
                            evidence.update(draw + bytes((0, option, actual)))
                            observed.append(actual)
                            if role == "c" and repeat in (1, 2):
                                saved_inputs.append((len(observations), draw, option, decode))
                        observations.append(observed)
            dirty = [(index, 1 - observations[index][2]) for index, *_ in saved_inputs]
            rereads = []
            for (index, draw, option, decode), (_, wrong) in zip(saved_inputs, dirty, strict=True):
                restored = decode(option)
                assert restored == 1 - wrong
                calls += 1
                evidence.update(draw + bytes((1, option, restored)))
                rereads.append((index, restored))
            cases.append({"tool": tool, "world": world, "observations": observations,
                          "dirty": dirty, "rereads": rereads})
    assert calls == 224
    return {"evidenceDigest": evidence.hexdigest(), "calls": calls, "cases": cases}


def witness():
    started = monotonic()
    script = Path(__file__).resolve().parents[1] / "reference" / "m4-joint-triple-witness.mjs"
    raw = subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(script)],
                                  input=json.dumps(physical_cases()).encode(), timeout=25)
    result = json.loads(raw)
    assert monotonic() - started < 30 and result["keep"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    verify_or_print(witness(), args.verify)


if __name__ == "__main__":
    main()
