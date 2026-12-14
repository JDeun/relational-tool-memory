"""Audit temporal reference in multilingual tool forecast conversations."""

import argparse
import json
from pathlib import Path
from statistics import quantiles
from time import monotonic

from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL, status_service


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    opts = parser.parse_args()
    print(json.dumps({"run": 403, **historical(opts.checkpoint, opts.weights, opts.model, opts.digest),
                      "model": opts.model, "modelDigest": opts.digest, "approvedCustomerCases": 0}, indent=2))
