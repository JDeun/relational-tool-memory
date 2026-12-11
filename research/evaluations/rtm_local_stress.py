import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import platform
import secrets
import signal
import socket
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep

import torch
import uvicorn

from rtm_service.api import create_app
from rtm_service.ledger import Ledger, ServiceError
from rtm_service.memory import MemoryEngine
from rtm_service.model import QwenRuntime, proposal, result
from rtm_service.workflow import OperationalForecast

from causal_tool_validation import configured_world
from test_rtm_service import Client, FIELDS, confirmed


PROMPTS = {
    "ko": (
        "화분에 물을 줄 때 흙을 먼저 확인하는 이유를 한 문장으로 알려줘.",
        "다음 문장을 정중하게 바꿔줘. '오늘 회의 자료를 보내.'",
        "한 달 동안 책을 꾸준히 읽는 방법을 두 가지 알려줘.",
        "'창가에 노란 꽃이 피었다'라는 문장을 영어로 번역해줘.",
        "도서관에 반납일을 연장해 달라는 짧은 안내 문장을 써 줘.",
        "세 명이 각자 연필 네 자루를 가져오면 모두 몇 자루인지 설명해 줘.",
        "버스에서 내리기 전에 챙겨야 하는 물건을 짧게 나열해 줘.",
        "지난주에는 비가 왔지만 이번 주에는 맑다는 내용을 한 문장으로 요약해 줘.",
    ),
    "en": (
        "Explain in one sentence why wet clothes dry faster in a breeze.",
        "Rewrite this request politely: Send the draft by noon.",
        "Suggest two simple ways to remember a library due date.",
        "Translate this sentence to Korean: The book is next to the cup.",
        "Write a brief note asking a neighbor to return a borrowed umbrella.",
        "Explain how many chairs are needed for four groups of three people.",
        "List three things to pack for a short walk in the rain.",
        "Summarize in one sentence: The old train was late. The replacement train was on time.",
    ),
}


@contextmanager
def local_server(ledger, engine, runtime):
    token = secrets.token_hex(32)
    app = create_app(ledger, engine, OperationalForecast(runtime), token.encode())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        client = Client(listener.getsockname()[1], token, timeout=45)
        server = uvicorn.Server(uvicorn.Config(app, http="h11", access_log=False, ws="none", lifespan="off",
                                               limit_concurrency=64, log_level="warning"))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            limit = monotonic() + 10
            while not server.started and worker.is_alive() and monotonic() < limit:
                sleep(0.02)
            assert server.started, "The local service did not start."
            yield client
        finally:
            server.should_exit = True
            worker.join(timeout=10)


def generate(runtime):
    generations = {}
    for language, dataset in PROMPTS.items():
        question, answer = ("요청", "응답") if language == "ko" else ("Request", "Response")
        prompts = [f"{question}: {prompt}\n{answer}:" for prompt in dataset]
        batch = runtime.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        with runtime.inference():
            generated = runtime.model.generate(**batch, max_new_tokens=16, do_sample=False, use_cache=True,
                                               pad_token_id=runtime.tokenizer.pad_token_id)
        generations[language] = generated[:, batch.input_ids.shape[1]:].tolist()
    return generations


def get_busy(client, path, values):
    started = monotonic()
    headers = {"Authorization": f"Bearer {client.token}", "Content-Type": "application/json"}
    connection = HTTPConnection(client.host, client.port, timeout=10)
    try:
        connection.request("POST", path + "/forecast", body=json.dumps({"values": values}), headers=headers)
        response = connection.getresponse()
        body = json.loads(response.read())
        assert (response.status, body["error"], response.getheader("Retry-After")) == (503, "model_busy", "1")
        return (monotonic() - started) * 1000
    finally:
        connection.close()


def health_latency(client):
    started = monotonic()
    assert client.request("GET", "/healthz", auth=False)[0] == 200
    return (monotonic() - started) * 1000


def stress(runtime, ledger, engine, client):
    name = "local-stress"
    path, state, values, baseline, actual_outcome = confirmed(client, name, discover=True)
    rev = state["revision"]
    target = state["probes"][-1]
    event = {"type": "correct_probe", "event_id": "score-correction", "expected_revision": rev,
             "target": target, "outcome": 1 - actual_outcome, "source": "local-stress/intentional-correction"}
    entered, resume = Event(), Event()

    def pause_model(_layer, _arguments):
        entered.set()
        if not resume.wait(timeout=30):
            raise RuntimeError("Held inference timed out waiting for the test driver.")

    layer = runtime.model.get_submodule(runtime.bridge.layer_path)
    with ThreadPoolExecutor(max_workers=13) as pool, layer.register_forward_pre_hook(pause_model):
        first = pool.submit(client.request, "POST", path + "/forecast", {"values": values})
        try:
            assert entered.wait(timeout=25), "The initial RTM request did not enter model inference."
            busy = [pool.submit(get_busy, client, path, values) for _ in range(8)]
            ready = [pool.submit(health_latency, client) for _ in range(16)]
            busy_ms = [request.result(timeout=10) for request in busy]
            health_ms = [request.result(timeout=10) for request in ready]
            try:
                with runtime.inference():
                    raise AssertionError("A general decoder could enter during RTM inference.")
            except ServiceError as exc:
                assert (exc.status, exc.code) == (503, "model_busy")
            writes = [pool.submit(client.request, "POST", path + "/events", event) for _ in range(8)]
            receipts = [write.result(timeout=10) for write in writes]
            assert sorted(status for status, _ in receipts) == [200] * 7 + [201]
            assert all(body == {"revision": rev + 1, "replayed": status == 200} for status, body in receipts)
            assert client.request("POST", path + "/events", {**event, "event_id": "stale-event"})[0] == 409
        finally:
            resume.set()
        assert first.result(timeout=30) == (200, baseline)

    state_after_correction = client.request("GET", path)[1]
    assert state_after_correction["revision"] == rev + 1 and state_after_correction["confirmed"] != state["confirmed"]
    _, truths, _, read = configured_world("json-decoder", f"release/{name}", 2)
    probe = ledger.get(name)[1]["probes"][target]["values"]
    measured = read(truths[0], tuple(probe[field] for field in FIELDS))
    assert measured == actual_outcome
    restored = {**event, "event_id": "actual-reread", "expected_revision": rev + 1,
                "outcome": measured, "source": "local-stress/actual-json-reread"}
    assert client.request("POST", path + "/events", restored)[0] == 201
    assert client.request("POST", path + "/forecast", {"values": values}) == (200, {**baseline, "revision": rev + 2})
    assert ledger.audit(engine.apply) == {name: rev + 2}
    return {"busyResponses": len(busy_ms), "maxBusyResponseMs": max(busy_ms), "healthResponses": len(health_ms),
            "maxHealthResponseMs": max(health_ms), "duplicateWrites": len(receipts) - 1, "uniqueWrites": 1,
            "staleWriteStatus": 409, "initialRevision": rev, "correctedRevision": rev + 1, "restoredRevision": rev + 2,
            "oldPredictionKeptSnapshot": True, "confirmedRelationChanged": True, "forecastRecoveredExactly": True,
            "concurrentSharedModelAccessRejected": True, "ledgerAudit": True}


def main():
    parser = argparse.ArgumentParser(description="Local RTM bilingual isolation and mixed-traffic qualification.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(420)
    started = monotonic()
    runtime = QwenRuntime(args.checkpoint)
    baseline = generate(runtime)
    with TemporaryDirectory(prefix="rtm-local-stress-") as directory:
        ledger = Ledger(Path(directory) / "local.sqlite3")
        engine = MemoryEngine(proposal(), runtime)
        with local_server(ledger, engine, runtime) as client:
            load = stress(runtime, ledger, engine, client)
            compared = generate(runtime)
    assert baseline == compared, "The bilingual generation tokens changed."
    cases = {language: {"prompts": list(PROMPTS[language]), "outputs": tokens,
                        "tokensDigest": sha256(json.dumps(tokens).encode()).hexdigest(), "equal": len(tokens)}
             for language, tokens in baseline.items()}
    print(json.dumps({"run": 198, "model": runtime.identity, "weightsDigest": result(183)["weightsDigest"],
                      "host": platform.machine(), "system": platform.system(), "torch": torch.__version__,
                      "seconds": monotonic() - started, "generation": cases, "load": load}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
