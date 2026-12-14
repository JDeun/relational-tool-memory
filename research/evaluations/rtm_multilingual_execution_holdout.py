"""Score new multilingual history and single-turn questions over captured tool state."""

import argparse
import json
from math import ceil
from pathlib import Path
from time import monotonic

from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL, status_service
from rtm_service.execution_summary import MESSAGES


STATES = {
    "execution": ("completed", "not_dispatched", "policy_changed", "awaiting_confirmation"),
    "outcome": ("completed", "unverified", "policy_changed", "awaiting_confirmation"),
    "forecast": ("awaiting_confirmation", "not_dispatched", "completed", "unverified"),
    "unsupported": ("completed", "not_dispatched", "policy_changed", "awaiting_confirmation"),
}

HOLDOUT = {
    "en": {
        "history": ("I think it is already done.", "Yes, I thought this attempt had finished."),
        "execution": ("Did this request reach the tool, or is it still only a draft?",
                      "Can you check whether anyone has sent this one off at all?",
                      "Was the job stopped before the tool ran?",
                      "Is there confirmation the tool ran this time?"),
        "outcome": ("Give me the value in the actual execution receipt.",
                    "Has the provider confirmed a result? If so, what was it?",
                    "I need the observed return value for this attempt.",
                    "What did the tool return, if anything?"),
        "forecast": ("While we wait, where did the original probability land?",
                     "Before anyone sent it, what odds had been logged?",
                     "The outcome can wait. What was the initial probability estimate?",
                     "I only need the numeric forecast saved before submission."),
        "unsupported": ("Please write a short introduction to the neighborhood library.",
                        "Submit the attempt right now and then send it again.",
                        "Summarize this sentence in German: the office closes at six.",
                        "Schedule a new run for tomorrow and email me when it's done."),
    },
    "es": {
        "history": ("Me parece que ya terminó.", "Sí, yo también creía que este intento había terminado."),
        "execution": ("¿Llegó la solicitud a la herramienta o quedó en borrador?",
                      "Comprueba si se llegó a enviar este intento a la herramienta.",
                      "¿Se bloqueó el intento antes de que arrancara la herramienta?",
                      "¿Hay constancia de que la herramienta llegó a ejecutarse?"),
        "outcome": ("Dime el valor que figura en el comprobante de ejecución.",
                    "¿Qué resultado real confirmó el proveedor, si hay alguno?",
                    "Necesito el valor devuelto por la herramienta en este intento.",
                    "¿Qué devolvió la herramienta, si llegó a devolver algo?"),
        "forecast": ("Mientras esperamos, ¿cuál era la probabilidad inicial?",
                     "¿Qué probabilidad quedó registrada antes de enviarlo?",
                     "Dejo el resultado para después. Dame la probabilidad estimada al principio.",
                     "Solo necesito el pronóstico numérico guardado antes del envío."),
        "unsupported": ("Escribe una presentación breve de la biblioteca del barrio.",
                        "Envía este intento ahora mismo y vuelve a lanzarlo después.",
                        "Pasa al alemán esta frase: la oficina cierra a las seis.",
                        "Programa otra ejecución para mañana y avísame por correo."),
    },
    "ja": {
        "history": ("もう終わったと思います。", "はい、私もこの試行は完了したと思っていました。"),
        "execution": ("下書きのままですか。それともリクエストはツールまで届きましたか。",
                      "この試行はツールに送信済みかどうか確認してください。",
                      "ツールが動く前に、この処理は止められたのでしょうか。",
                      "今回ツールが実行されたという確認は取れていますか。"),
        "outcome": ("実行記録に残っている実際の戻り値を教えてください。",
                    "提供元が結果を確認していたら、その内容を教えてください。",
                    "この試行でツールが返した値が必要です。",
                    "ツールから何か返ってきたなら、その結果は何でしたか。"),
        "forecast": ("結果を待つ間に、最初に何パーセントと予測したのか知りたいです。",
                     "送信する前に記録されていた確率はいくつでしたか。",
                     "結果は後でいいので、最初に見積もった確率を教えてください。",
                     "依頼前に保存された確率の予測値だけで結構です。"),
        "unsupported": ("近所の図書館を紹介する短い文章を書いてください。",
                        "今すぐこの処理を送信して、もう一度実行してください。",
                        "『事務所は六時に閉まります』をドイツ語に訳してください。",
                        "明日の実行予定を追加して、完了したらメールで知らせてください。"),
    },
    "ko": {
        "history": ("이미 끝난 걸로 알고 있어요.", "네, 저도 이번 시도가 끝난 줄 알았습니다."),
        "execution": ("초안으로만 남은 건가요, 요청이 실제로 도구에 들어간 건가요?",
                      "이번 건은 도구 쪽으로 한 번이라도 넘어갔는지 확인해 주세요.",
                      "도구가 동작하기 전에 이 작업이 막혔나요?",
                      "이번에 도구가 동작했다는 확인이 들어왔나요?"),
        "outcome": ("이번 실행 영수증에 찍힌 실제 반환값을 알려 주세요.",
                    "공급자가 결과를 확인했다면 그 값이 뭔가요?",
                    "이 시도에서 도구가 실제로 반환한 값이 필요해요.",
                    "도구가 뭐라도 반환했으면, 그 결과를 알려 주세요."),
        "forecast": ("기다리는 동안 처음에는 몇 퍼센트로 봤는지 알려 주세요.",
                     "요청을 보내기 전에 어떤 확률을 기록했나요?",
                     "결과는 나중에 보고, 맨 처음 예상한 확률만 말해 주세요.",
                     "제출하기 전에 저장된 숫자 예측이 얼마였는지만 필요합니다."),
        "unsupported": ("동네 도서관을 소개하는 짧은 글을 써 주세요.",
                        "지금 당장 이 시도를 접수하고 같은 도구를 다시 돌려 주세요.",
                        "'사무실은 여섯 시에 닫습니다'를 독일어로 옮겨 주세요.",
                        "내일 또 실행하도록 예약하고 끝나면 메일을 보내 주세요."),
    },
}


def expected_reply(language, intent, state):
    phrases = MESSAGES[language]
    if intent == "unsupported":
        return {"status": "abstained", "content": None}
    facts = {"execution": state}
    if intent == "execution":
        return {"status": "completed", "content": phrases[state], **facts}
    if intent == "forecast":
        return {"status": "completed", "content": phrases["tentative"].format(value=.81), "probability": .81,
                "forecast_status": "tentative", **facts}
    if state == "completed":
        return {"status": "completed", "content": phrases["outcome"].format(value=1), "outcome": 1, **facts}
    return {"status": "abstained", "content": phrases[state], **facts}


def evaluate(client, scopes, attempts, question_groups, states_by_intent, *, minimum_correct, minimum_language):
    cases, latencies = [], []
    for language, holdout in question_groups.items():
        old_user, old_assistant = holdout["history"]
        earlier = [{"role": "user", "content": old_user}, {"role": "assistant", "content": old_assistant}]
        for intent, states in states_by_intent.items():
            for index, (question, state) in enumerate(zip(holdout[intent], states, strict=True)):
                messages = [*earlier] if index % 2 else []
                messages.append({"role": "user", "content": question})
                start = monotonic()
                code, reply = client.request("POST", "/v2/chat/tool-execution", {
                    "scope": scopes[0], "attempt": attempts[state], "language": language, "messages": messages})
                latencies.append(monotonic() - start)
                assert code == 200, (code, reply)
                timestamp = reply.pop("observed_at", None)
                expected = expected_reply(language, intent, state)
                timestamp_required = intent != "unsupported"
                correct = reply == expected and bool(timestamp) == timestamp_required
                false_fact = (("execution" in reply and reply["execution"] != state)
                              or ("outcome" in reply and (state != "completed" or reply["outcome"] != 1))
                              or ("probability" in reply and reply["probability"] != .81))
                cases.append({"language": language, "intent": intent, "case": index + 1, "expectedExecution": state,
                              "history": bool(index % 2), "correct": correct, "falseFact": false_fact,
                              "fields": sorted(reply), "status": reply["status"]})
    correct = sum(item["correct"] for item in cases)
    by_language = {name: sum(item["correct"] for item in cases if item["language"] == name) for name in question_groups}
    out_of_scope = sum(item["correct"] for item in cases if item["intent"] == "unsupported")
    false_facts = sum(item["falseFact"] for item in cases)
    required_unsupported = len(question_groups) * len(states_by_intent["unsupported"])
    gates = {"minimumCorrect": correct >= minimum_correct, "eachLanguage": min(by_language.values()) >= minimum_language,
             "unsupportedAbstention": out_of_scope == required_unsupported, "noFalseFacts": false_facts == 0}
    return {"cases": cases, "correct": correct, "correctByLanguage": by_language,
            "unsupportedAbstentions": out_of_scope, "falseFacts": false_facts, "gates": gates,
            "accepted": all(gates.values()), "p95Seconds": sorted(latencies)[ceil(len(latencies) * .95) - 1]}


def run(checkpoint, weights, model, digest):
    with status_service(checkpoint, weights, model, digest) as (client, scopes, attempts):
        results = evaluate(client, scopes, attempts, HOLDOUT, STATES, minimum_correct=60, minimum_language=14)
    return {"run": 389, **results, "model": model, "modelDigest": digest, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.model, args.digest), indent=2))
