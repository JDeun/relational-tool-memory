import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import signal
from time import monotonic

from rtm_schema_container_soak import container, docker, volume_for
from rtm_schema_release import append, deployment_fixture, responses, train
from rtm_schema_transports import http_endpoint, mcp_endpoint


FILE = Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-229.json"
COPY = """
import os, shutil
from pathlib import Path
names = (
    'config.json', 'model.safetensors-00001-of-00001.safetensors', 'model.safetensors.index.json',
    'tokenizer.json', 'tokenizer_config.json',
)
size = 0
for name in names:
    source, target = Path('/source') / name, Path('/staged') / name
    with source.open('rb') as original, target.open('xb') as output:
        shutil.copyfileobj(original, output, 1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    target.chmod(0o444)
    size += target.stat().st_size
print(size)
"""


@contextmanager
def staged_model(image, checkpoint):
    volume = docker("volume", "create", "rtm-soak-model-" + secrets.token_hex(5))
    try:
        began = monotonic()
        size = int(docker("run", "--rm", "--network", "none", "--user", "0:0",
                          "--mount", f"type=bind,src={checkpoint.resolve()},dst=/source,readonly",
                          "--mount", f"type=volume,src={volume},dst=/staged", "--entrypoint", "python", image, "-c", COPY))
        yield volume, size, monotonic() - began
    finally:
        docker("volume", "rm", volume)


def evaluate(image, checkpoint):
    with staged_model(image, checkpoint) as (model, size, staging), http_endpoint() as http, mcp_endpoint() as mcp:
        cases, manifest = deployment_fixture(http, mcp)
        read_token, write_token = secrets.token_hex(32), secrets.token_hex(32)
        with volume_for(image, manifest, read_token, write_token) as database:
            with container(image, database, checkpoint, read_token, write_token, checkpoint_volume=model) as (name, read, write, startup):
                trained = {scope: train(read, write, scope, *setup) for scope, setup in cases.items()}
                expected = responses(read, cases, trained)
                docker("kill", "--signal", "KILL", name)
                assert docker("inspect", name, "--format", "{{.State.ExitCode}}") == "137"
            with container(image, database, checkpoint, read_token, write_token, checkpoint_volume=model) as (_name, read, write, recovery):
                assert responses(read, cases, trained) == expected
                for scope, (receipt, _, _) in trained.items():
                    saved = append(write, scope, receipt, expected=200)
                    assert saved == {"revision": receipt["expected_revision"] + 1, "replayed": True}
    return {"stagingSeconds": staging, "checkpointBytes": size, "startupSeconds": startup, "recoverySeconds": recovery,
            "readOnlyCheckpoint": True, "realProbeAndKillRecoveryExact": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(420)
    began = monotonic()
    previous = json.loads(FILE.read_text())
    image_id = json.loads(docker("image", "inspect", args.image))[0]["Id"]
    assert image_id == previous["containerImage"], "Expected the exact workload image from run 229."
    measured = evaluate(args.image, args.checkpoint)
    passed = (measured["startupSeconds"] <= 60 and measured["recoverySeconds"] <= 60
              and measured["recoverySeconds"] <= 0.8 * previous["recoverySeconds"])
    print(json.dumps({"run": 231, "seconds": monotonic() - began, "decision": "keep" if passed else "discard",
                      "containerImage": image_id, "baselineRecoverySeconds": previous["recoverySeconds"], **measured}, indent=2))


if __name__ == "__main__":
    main()
