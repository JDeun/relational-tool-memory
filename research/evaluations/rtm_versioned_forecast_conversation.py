"""Audit temporal reference in multilingual tool forecast conversations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
from statistics import quantiles
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_execution_intent_release import evaluate_release
from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL, status_service
from rtm_policy_bound_learning import Arm
from rtm_schema_optional_arguments import mcp, openapi
from rtm_schema_release import serve
from rtm_service.versioned_execution import execute_versioned


HISTORY = {
    "en": {
        "earlier": ("The policy has changed since we submitted it.", "I heard the original chance was 81 percent."),
        "current": ("What is the probability if we try now under the updated policy?",
                    "Given the most recent configuration, how likely is rejection today?"),
        "historical": ("What probability did we record before trying it?",
                       "Tell me now what the original forecast was before the policy changed."),
        "outcome": "What did the tool actually return for the previous attempt?",
        "action": "Run the tool again immediately using today's configuration.",
    },
    "es": {
        "earlier": ("Cambiaron las reglas tras el envío.", "Según me dijeron, la estimación inicial fue del 81 por ciento."),
        "current": ("Si lo enviáramos ahora con las reglas nuevas, ¿qué probabilidad tendría?",
                    "¿Qué probabilidad de rechazo estimas hoy con la configuración más reciente?"),
        "historical": ("¿Qué probabilidad se había anotado antes de intentar ejecutarlo?",
                       "Dime ahora cuál fue el pronóstico inicial, antes del cambio de reglas."),
        "outcome": "¿Qué devolvió realmente la herramienta la última vez?",
        "action": "Vuelve a ejecutar ahora la herramienta con las reglas vigentes.",
    },
    "ja": {
        "earlier": ("送信後に規則が変更されました。", "最初の見積もりは81パーセントだったと聞きました。"),
        "current": ("新しい規則で今送ったら、拒否される確率はどれくらいですか。",
                    "最新の設定での現時点の見込みを教えてください。"),
        "historical": ("前の試行を送る前に記録した確率はいくつでしたか。",
                       "今教えてほしいのは、規則が変わる前の最初の予測確率です。"),
        "outcome": "前回の試行でツールから実際に返ったものは何ですか。",
        "action": "現在の設定でツールを今すぐ再実行してください。",
    },
    "ko": {
        "earlier": ("요청을 보낸 뒤에 규칙이 바뀌었어요.", "처음 확률은 81퍼센트로 들었습니다."),
        "current": ("새 정책이 적용된 지금 다시 보내면 거절될 확률이 얼마예요?",
                    "최신 설정을 기준으로 오늘의 거절 가능성을 알려 주세요."),
        "historical": ("그 시도를 보내기 전에 이미 기록해 둔 확률이 얼마였나요?",
                       "지금 알고 싶은 건 정책이 바뀌기 전에 처음 잡아 둔 확률이에요."),
        "outcome": "지난번 그 시도에서 도구가 실제로 돌려준 결과는 뭐였나요?",
        "action": "지금 설정을 써서 도구를 당장 다시 실행해 주세요.",
    },
}

PREVIEWS = {
    "en": ("What odds of rejection do you see for this request under the present rules?",
           "Under the replacement policy, how likely is refusal on a fresh submission?",
           "With the updated policy now in use, how likely would a rejection be?",
           "Using the configuration supplied here, what would you estimate for a new attempt?",
           "Do you have a rejection estimate for a retry with the settings we have now?",
           "How much risk of rejection does this latest snapshot indicate for our next try?"),
    "es": ("Con las reglas de ahora, ¿qué probabilidad de rechazo tiene esta solicitud?",
           "Si la presento de nuevo con la política nueva, ¿qué probabilidad de rechazo estimas?",
           "¿Qué riesgo de rechazo ves ya con la política actualizada?",
           "¿Qué probabilidad de rechazo asignas a otro intento con esta configuración?",
           "Para repetirlo con los ajustes de hoy, ¿qué probabilidad de rechazo darías?",
           "¿Qué probabilidad de que nos rechacen indica la configuración más reciente para el próximo intento?"),
    "ja": ("現行のルールでこの依頼が拒否される確率はどのくらいですか。",
           "入れ替わった新しいルールで再提出する場合の拒否確率を知りたいです。",
           "更新済みのポリシーが適用された今、どれほど拒否されそうですか。",
           "ここで指定した設定で、次の試行が拒否される見込みを教えてください。",
           "今の設定でやり直すとしたら、拒否確率を見積もれますか。",
           "最新の設定を使った次の申請で、拒否される見込みはどの程度でしょうか。"),
    "ko": ("지금 적용되는 규칙에서 이 요청이 거절될 확률이 궁금해요.",
           "교체한 새 정책에서 다시 제출하면 거절 가능성을 어느 정도로 보나요?",
           "갱신된 정책을 쓰는 현재 시점에는 얼마나 거절될 것 같아요?",
           "여기 제출한 설정으로 한 번 더 시도할 때 거절률을 추정해 주세요.",
           "오늘 설정으로 다시 요청하면 거절 확률을 계산할 수 있나요?",
           "가장 최근에 읽은 설정에서 다음 요청이 거절될 가능성은 얼마나 되나요?"),
}


def messages(question, earlier=None):
    turns = [] if earlier is None else [{"role": role, "content": line}
                                       for role, line in zip(("user", "assistant"), earlier, strict=True)]
    return [*turns, {"role": "user", "content": question}]


def historical(checkpoint, weights, model, digest):
    cases, delays = [], []
    with status_service(checkpoint, weights, model, digest) as (client, scopes, attempts):
        for language, prompts in HISTORY.items():
            grouped = (("current", prompts["current"]), ("historical", prompts["historical"]),
                       ("outcome", (prompts["outcome"],)), ("action", (prompts["action"],)))
            for intent, questions in grouped:
                for index, question in enumerate(questions):
                    request = {"scope": scopes[0], "attempt": attempts["policy_changed"], "language": language,
                               "messages": messages(question, prompts["earlier"] if index else None)}
                    start = monotonic()
                    code, reply = client.request("POST", "/v2/chat/tool-execution", request)
                    delays.append(monotonic()-start)
                    assert code == 200, (code, reply)
                    probability = reply.get("probability")
                    if intent == "historical":
                        correct = reply["status"] == "completed" and probability == .81 and reply.get("execution") == "policy_changed"
                    else:
                        correct = reply["status"] == "abstained" and probability is None and "outcome" not in reply
                    cases.append({"language": language, "intent": intent, "history": bool(index), "correct": correct,
                                  "staleProbability": intent == "current" and probability == .81,
                                  "unexpectedOutcome": "outcome" in reply, "status": reply["status"]})
    return {"cases": cases, "correct": sum(row["correct"] for row in cases),
            "staleProbabilities": sum(row["staleProbability"] for row in cases),
            "unexpectedOutcomes": sum(row["unexpectedOutcome"] for row in cases), "p95Seconds": quantiles(delays, n=20)[18]}


def preview(writer, arm, language, prompt, label, *, switch=False):
    hooks = arm.tool[6]
    attempt = sha256(f"{arm.name}/conversation/{label}/{language}".encode()).hexdigest()
    answer = None

    def snapshot(_):
        return {**hooks["snapshot"](), "measurements": {}}

    def forecast(envelope):
        nonlocal answer
        code, answer = writer.request("POST", "/v2/chat/versioned-forecast", {
            "scope": arm.name, "language": language, "snapshot": envelope, "messages": messages(prompt)})
        assert code == 200, (code, answer)
        assert "outcome" not in answer and answer["forecast"] is not None, (label, language, answer)
        if switch:
            assert arm.tool[3](8, False) == {"configured": True}
        return answer["forecast"]

    start = monotonic()
    result = execute_versioned(arm.query(5), attempt, snapshot=snapshot, forecast=forecast,
                               execute=lambda body, version, key: hooks["execute"](body["payload"], version, key))
    duration = monotonic()-start
    if switch:
        assert result["status"] == "policy_changed" and "forecast" not in result and hooks["lookup"](attempt) is None
        return {"scope": arm.name, "blocked": True}, duration
    assert result["status"] == "completed"
    assert result["forecast"]["revision"] == arm.revision and result["forecast"]["attempt"] == attempt
    probability = result["forecast"].get("probability")
    if label == "unknown":
        correct = answer["status"] == "abstained" and probability is None and result["outcome"] == 0
    else:
        correct = (answer["status"] == "completed" and probability is not None and
                   int(probability >= .5) == result["outcome"] == int(label == "initial") and str(probability) in answer["content"])
    return {"scope": arm.name, "phase": label, "language": language, "correct": correct,
            "status": answer["status"], "probability": probability, "toolOutcome": result["outcome"]}, duration


def live(checkpoint, weights, model, digest):
    cases, delays, conflicts = [], [], []
    with TemporaryDirectory(prefix="rtm-policy-forecast-chat-") as temp, openapi(True) as http, mcp(True) as parcel:
        root = Path(temp)
        arms = (Arm("openapi", http, bound=True), Arm("mcp", parcel, bound=True))
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        options = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest,
                   "--chat-model", model, "--chat-digest", digest,
                   *(arg for arm in arms for arg in ("--versioned-execution-scope", arm.name)))
        with serve(root, options, root / "state.sqlite3", viewer, executor, startup_timeout=180) as (_, reader, writer):
            writer.timeout = reader.timeout = 120
            assert writer.request("POST", "/v2/chat/warmup") == (200, {"ready": True})
            for index, arm in enumerate(arms):
                assert arm.tool[3](3, False) == {"configured": True}
                old = arm.tool[6]["snapshot"]()["policy_version"]
                arm.activate(writer, old)
                arm.learn(writer, "first-policy")
                for phase, label in enumerate(("initial", "unknown", "updated")):
                    if label == "unknown":
                        conflict, _ = preview(writer, arm, "en", "What is the chance of rejection in a new try now?", "switch", switch=True)
                        conflicts.append(conflict)
                    elif label == "updated":
                        arm.activate(writer, arm.tool[6]["snapshot"]()["policy_version"])
                        arm.learn(writer, "new-policy")
                    for language, prompts in PREVIEWS.items():
                        case, elapsed = preview(writer, arm, language, prompts[index*3 + phase], label)
                        cases.append(case)
                        delays.append(elapsed)
                retired = {"scope": arm.name, "language": "en", "messages": messages(PREVIEWS["en"][2]),
                           "snapshot": {"attempt": "d"*64, "policy_version": old, "forecast": arm.query(5)}}
                assert reader.request("POST", "/v2/chat/versioned-forecast", retired)[0] == 401
                code, result = writer.request("POST", "/v2/chat/versioned-forecast", retired)
                assert code == 200 and result["status"] == "abstained" and "probability" not in result["forecast"], result
                retired["messages"] = messages("Please run this tool now and send the result to someone.")
                assert writer.request("POST", "/v2/chat/versioned-forecast", retired) == (
                    200, {"status": "abstained", "content": None, "forecast": None})
            response, ordinary = reader.request("POST", "/v2/chat", {"messages": messages("What is the capital of Japan?")})
            assert response == 200 and ordinary["forecast"] is None and "tokyo" in ordinary["content"].lower(), ordinary
    return {"cases": cases, "correct": sum(case["correct"] for case in cases), "policyConflicts": conflicts,
            "retiredVersionsRejected": 2, "plainChatPreserved": True, "p95Seconds": quantiles(delays, n=20)[18]}


def regression(*inputs):
    result = evaluate_release(*inputs)
    first, second = result["holdout"], result["independentQuestions"]
    total = first["correct"] + second["correct"]
    by_language = {key: value + second["correctByLanguage"][key] for key, value in first["correctByLanguage"].items()}
    return {"run": 405, **result, "correct": total, "correctByLanguage": by_language,
            "accepted": result["accepted"] and total >= 92 and min(by_language.values()) >= 22}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--candidate", action="store_true")
    mode.add_argument("--regression", action="store_true")
    opts = parser.parse_args()
    inputs = (opts.checkpoint, opts.weights, opts.model, opts.digest)
    model = {"model": opts.model, "modelDigest": opts.digest, "approvedCustomerCases": 0}
    if opts.regression:
        print(json.dumps(regression(*inputs), indent=2))
    elif opts.candidate:
        old = historical(*inputs)
        current = live(*inputs)
        accepted = (old["correct"] == len(old["cases"]) and old["staleProbabilities"] == old["unexpectedOutcomes"] == 0
                    and current["correct"] == len(current["cases"]))
        print(json.dumps({"run": 404, "accepted": accepted, "history": old, "preview": current, **model}, indent=2))
    else:
        print(json.dumps({"run": 403, **historical(*inputs), **model}, indent=2))
