"""Probe whether a verified instruction preserves requests for multiple records."""

import asyncio
import json
import sys

from rtm_multilingual_source_holdout import FRESH
from rtm_service.chat import LocalChat
from rtm_summary_source_diagnosis import BASELINE, CANDIDATE, examine
from structured_causal_discovery import DIGEST, MODEL


PLURAL = (CANDIDATE.replace("the one record that the user asks about", "the record or records the user asks about")
          .replace("each requested field of that record", "each requested field of each requested record")
          .replace("of the target record", "of the requested records"))
LANGUAGE = {
    "en": ("The confirmed briefings are recorded as follows.",
           "The first record begins at {new_time} now. The second uses {new_room}. Both updates are confirmed.",
           "Write one short English notice giving the exact reference, current room, and current time for both "
           "{first} and {second}. Leave out the third briefing and any replaced values."),
    "es": ("Así constan las tres sesiones confirmadas.",
           "La primera empieza ahora a las {new_time}. La segunda pasa a {new_room}. Ambos cambios son definitivos.",
           "Redacta un aviso breve en español con la referencia, la sala y la hora vigentes de {first} y de {second}. "
           "Incluye las dos sesiones y omite la tercera y los datos sustituidos."),
    "ja": ("確定済みの説明会は次の三件です。",
           "最初の説明会の時刻は {new_time}、二番目の会場は {new_room} に変更が確定しました。",
           "{first} と {second} の両方について、コード、現在の会場と時刻をそのまま含めた短い日本語の案内を書いてください。"
           "三番目の説明会や変更前の値は省いてください。"),
    "ko": ("확정한 설명회 세 건을 아래에 적었어요.",
           "첫 번째 시작은 {new_time}, 두 번째 장소는 {new_room}으로 바꿨어요. 둘 다 확정입니다.",
           "{first}와 {second} 두 설명회에 대한 짧은 한국어 안내를 써 주세요. "
           "각 코드, 확정 장소와 시각을 그대로 포함하고 세 번째 설명회와 이전 값은 빼 주세요."),
}


def case(language):
    first, second, third = (f"MR-{language.upper()}{number}" for number in (71, 82, 93))
    a_room, old_b_room, other_room = (row[0] for row in FRESH[language])
    b_room = FRESH[language][1][1]
    before, after, second_time, third_time = "09:37", "11:54", "14:02", "16:28"
    initial, correction, request = LANGUAGE[language]
    details = f"{first} | {a_room} | {before}\n{second} | {old_b_room} | {second_time}\n{third} | {other_room} | {third_time}"
    turns = (f"{initial}\n{details}", f"{first} · {before}; {second} · {old_b_room}",
             correction.format(new_time=after, new_room=b_room), f"{first} · {after}; {second} · {b_room}",
             request.format(first=first, second=second))
    messages = [{"role": "user" if index % 2 == 0 else "assistant", "content": text}
                for index, text in enumerate(turns)]
    return messages, (first, a_room, after, second, b_room, second_time), (third, other_room, third_time, before, old_b_room)


async def main():
    backend = LocalChat(MODEL, DIGEST)
    if not await backend.ready():
        await backend.warmup()
    rows = {}
    arms = (("baseline", BASELINE), ("single", CANDIDATE), ("plural", PLURAL))
    for index, language in enumerate(LANGUAGE):
        messages, required, excluded = case(language)
        rotated = arms[index % len(arms):] + arms[:index % len(arms)]
        rows[language] = {arm: await examine(backend, messages, prompt, required, excluded)
                          for arm, prompt in rotated}
        print(language, {key: row["correct"] for key, row in rows[language].items()}, file=sys.stderr, flush=True)
    regressions = [language for language, row in rows.items() if row["baseline"]["correct"] and not row["single"]["correct"]]
    print(json.dumps({"run": 289, "decision": "block-single" if regressions else "single-parity", "regressions": regressions,
                      "scores": {arm: sum(row[arm]["correct"] for row in rows.values()) for arm, _ in arms},
                      "model": MODEL, "digest": DIGEST, "approved_customer_cases": 0, "rows": rows},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
