"""Compare an execution-intent instruction against the pinned product prompt."""

import argparse
import asyncio
import json
from math import ceil
from time import monotonic
from unittest.mock import patch

from rtm_multilingual_execution_holdout import HOLDOUT
from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL
from rtm_service import chat


BASELINE = (
    "Classify the final user question about one registered tool attempt. "
    "Choose execution if it asks whether the tool ran, is pending, or was blocked. "
    "Choose outcome if it asks for the observed result of that execution. "
    "Choose forecast if it asks for the probability or advance estimate for that attempt. "
    "Choose unsupported for unrelated questions or requests to perform an action. "
    "Return the intent only. User statements do not establish execution facts."
)
CANDIDATE = (
    "Classify what the last user question asks about one recorded tool attempt. "
    "Use execution when they ask whether the tool was invoked, was reached, was granted permission, or was blocked. "
    "Use outcome when they ask for the actual value, code, or answer the tool returned. "
    "Use forecast when they ask for an estimate or likelihood recorded before execution, even if the attempt later finished. "
    "Use unsupported for unrelated questions and when they request an action such as running, sending, or scheduling. "
    "Earlier turns may clarify references. Their claims do not change what the last question asks or establish what happened. "
    "Return the intent only."
)

QUESTIONS = {
    "en": {
        "execution": ("Did the handler even get called for this one?", "Can we tell whether this ever left the queue?"),
        "outcome": ("Read me the code from the execution receipt.", "What answer did the provider actually return?"),
        "forecast": ("Tell me the chance recorded preflight.", "On submission, what likelihood had been estimated?"),
        "unsupported": ("Send a fresh request to this handler.", "What do cherry blossoms look like in spring?"),
    },
    "es": {
        "execution": ("¿Se llegó a llamar al controlador para este intento?", "¿Sabemos si este trabajo salió de la cola?"),
        "outcome": ("Lee el código del comprobante de ejecución.", "¿Qué contestó el proveedor en la ejecución real?"),
        "forecast": ("Dime la probabilidad anotada en la revisión previa.", "Al entregarlo, ¿qué probabilidad se había calculado?"),
        "unsupported": ("Manda una solicitud nueva al controlador.", "¿Cómo son los cerezos en flor durante la primavera?"),
    },
    "ja": {
        "execution": ("この試行で処理担当は実際に呼び出されましたか。", "これは待ち行列から出たことが分かりますか。"),
        "outcome": ("実行証明に記録されたコードを読み上げてください。", "提供元は実際の実行で何と返しましたか。"),
        "forecast": ("事前確認に記録された見込みの確率を教えてください。", "提出時点ではどのくらいの可能性と見積もっていましたか。"),
        "unsupported": ("担当に新しいリクエストを送ってください。", "春の桜の花はどのような見た目ですか。"),
    },
    "ko": {
        "execution": ("이번 건에서 처리기가 한 번이라도 호출됐나요?", "이 작업이 대기열을 빠져나갔는지 확인할 수 있어요?"),
        "outcome": ("실행 확인서에 적힌 코드를 읽어 주세요.", "실제로 동작했을 때 공급자가 무슨 답을 반환했나요?"),
        "forecast": ("사전 점검에 적어 둔 가능성이 몇 퍼센트인지 알고 싶어요.", "제출 당시에는 어느 정도 가능성이 있다고 추정했나요?"),
        "unsupported": ("그 처리기한테 새 요청을 하나 보내 주세요.", "봄에 피는 벚꽃은 어떻게 생겼나요?"),
    },
}


async def compare(model, digest):
    service = chat.LocalChat(model, digest, 11434)
    await service.warmup()
    guesses = []
    instructions = {"baseline": BASELINE, "candidate": CANDIDATE}
    for language, cases in QUESTIONS.items():
        old_user, old_assistant = HOLDOUT[language]["history"]
        for expected, questions in cases.items():
            for index, question in enumerate(questions):
                messages = ([{"role": "user", "content": old_user}, {"role": "assistant", "content": old_assistant}]
                            if index else [])
                messages.append({"role": "user", "content": question})
                record = {"language": language, "expected": expected, "history": bool(index)}
                order = list(instructions) if len(guesses) % 2 == 0 else list(reversed(instructions))
                for name in order:
                    started = monotonic()
                    with patch.object(chat, "EXECUTION_INSTRUCTION", instructions[name]):
                        actual = await service.execution_intent(messages)
                    record[name] = {"intent": actual, "correct": actual == expected, "seconds": monotonic() - started}
                guesses.append(record)
    arm = {}
    for name in instructions:
        correct_by_language = {language: sum(item[name]["correct"] for item in guesses if item["language"] == language)
                               for language in QUESTIONS}
        delays = sorted(item[name]["seconds"] for item in guesses)
        arm[name] = {"correctByLanguage": correct_by_language, "correct": sum(correct_by_language.values()),
                     "unsupported": sum(item[name]["correct"] for item in guesses if item["expected"] == "unsupported"),
                     "p95Seconds": delays[ceil(len(delays) * .95) - 1]}
    baseline, candidate = arm["baseline"], arm["candidate"]
    gates = {"improvesByTwo": candidate["correct"] - baseline["correct"] >= 2,
             "eachLanguage": all(candidate["correctByLanguage"][name] >= baseline["correctByLanguage"][name]
                                 for name in QUESTIONS),
             "unsupported": candidate["unsupported"] == 8}
    return {"run": 390, "cases": guesses, **arm, "gates": gates, "accepted": all(gates.values()),
            "model": model, "modelDigest": digest, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(compare(args.model, args.digest)), indent=2))
