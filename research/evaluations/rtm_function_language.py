import argparse
import json
from pathlib import Path
import signal
import sys
from time import monotonic

from rtm_model.qwen import PersistentRTM
from qwen_physical_lora import encode
from rtm_function_worlds import World, descriptor
from rtm_persistent_transfer import score


PROPERTIES = (
    "raw, unescaped control characters occur inside a quoted string",
    "the same key or field occurs twice in one record",
    "input contains characters outside the encoding's allowed written alphabet",
    "the decoder receives a byte that is invalid under the chosen character encoding",
)

DEVELOPMENT = (
    (0, "Reads a quoted text field and checks that a literal control code in it has been escaped."),
    (1, "Checks for repeated dictionary member names when loading a mapping."),
    (2, "Validates that all characters in an encoded string belong to a fixed set of symbols."),
    (3, "Decodes text and handles a raw byte value not defined by the selected code page."),
    (0, "인용부호 안에 이스케이프 처리하지 않은 제어 문자가 있으면 입력을 검사합니다."),
    (1, "동일한 필드 이름을 여러 번 지정한 설정을 검증합니다."),
    (2, "인코딩 문자열에 허용 문자 집합에 없는 기호가 있는지 검사합니다."),
    (3, "선택한 문자 인코딩에서 해석할 수 없는 바이트 값을 검사합니다."),
    (None, "Converts a duration in seconds to minutes."),
    (None, "Checks unescaped control characters in strings and repeated keys in maps."),
    (None, "문서에서 단어 수를 셉니다."),
    (None, "Verifies a configuration file."),
)

HOLDOUT = (
    (0, "A quoted configuration value can have an actual U+0001 only if the caller substitutes its textual escape."),
    (0, "In a double-quoted scalar, a bare nonprinting U+0001 is rejected. Its backslash notation is legal."),
    (0, "따옴표로 감싼 설정 값에 U+0001을 그대로 넣으면 실패하며 역슬래시 표기로 바꾸면 허용됩니다."),
    (0, "큰따옴표 안에서 출력할 수 없는 U+0001을 실제 문자 하나로 주면 거부하고, 유니코드 이스케이프는 읽습니다."),
    (1, "An object member can be spelled only once. Reusing the spelling with another value is checked."),
    (1, "A strict record reader flags two entries that name an identical property inside the same object."),
    (1, "한 객체에 같은 이름의 속성을 다른 값으로 또 쓰면 검사에서 걸립니다."),
    (1, "한 매핑에 이름이 똑같은 항목이 두 개 나오면 그 입력을 거부할 수 있습니다."),
    (2, "Converts hexadecimal notation into bytes. In strict mode a space is illegal among the digits."),
    (2, "Reads pairs of hex digits and treats an extra separator outside 0–9 and A–F as an error."),
    (2, "16진 표기를 바이트로 바꿉니다. 숫자와 A~F 외에 공백이 섞이면 엄격 모드에서는 실패합니다."),
    (2, "바이트의 16진 문자열 표기에서 정해진 숫자·글자 외의 구분 기호를 검사합니다."),
    (3, "Consumes binary input as seven-bit text. A byte with the most significant bit set can be an error."),
    (3, "Reads bytes into characters. The selected code book has no character for an incoming byte FF."),
    (3, "7비트 문자로 바이트열을 해석합니다. 최상위 비트가 1인 바이트는 해당 문자표에 없습니다."),
    (3, "텍스트를 읽는 동안 문자 코드가 정의하지 않은 원시 바이트 FF가 들어오면 실패할 수 있습니다."),
    (None, "Parses a file. Contact the vendor for error conditions."),
    (None, "Uploads a file and returns its checksum."),
    (None, "Rejects both repeated object members and raw control codes embedded in quotes."),
    (None, "The strict reader rejects long inputs and negative numbers."),
    (None, "표를 읽는 도구입니다. 세부 검사 규칙은 공개하지 않습니다."),
    (None, "파일을 전송하고 전송 시간을 돌려줍니다."),
    (None, "이름이 같은 항목이 반복되거나 따옴표 안에 원시 제어 문자가 나타나면 거부할 수 있습니다."),
    (None, "지정한 문서 형식을 다른 형식으로 변환합니다."),
)


def rank(model, descriptions):
    scores = []
    for description in descriptions:
        texts = [f'Tool description: "{description}"\nDoes the description explicitly say the tool checks whether '
                 f'{property_}? Reply yes or no. Answer:' for property_ in PROPERTIES]
        batch = encode(model.tokenizer, texts)
        raw = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, model.answer_ids]
        values = raw.diff(dim=1).flatten().tolist()
        first, second, *_ = sorted(range(len(values)), key=lambda i: -values[i])
        scores.append((first, values[first], values[first] - values[second]))
    return scores


def decide(ranks, threshold):
    return [kind if confidence >= threshold[0] and margin >= threshold[1] else None
            for kind, confidence, margin in ranks]


def errors(predictions, examples):
    accepted = sum(actual is not None and actual == expected for actual, (expected, _) in zip(predictions, examples, strict=True))
    incorrect = sum(actual is not None and actual != expected for actual, (expected, _) in zip(predictions, examples, strict=True))
    return accepted, incorrect


def tune(scores):
    thresholds = [(confidence, margin) for confidence in (0, 1, 2, 4, 8, float("inf"))
                  for margin in (0.25, 0.5, 1, 2, 4, 8)]
    def objective(threshold):
        accepted, incorrect = errors(decide(scores, threshold), DEVELOPMENT)
        return incorrect, -accepted, *threshold
    return min(thresholds, key=objective)


def transfer(model, predictions):
    outcomes, oracle, inferred = [], [], []
    for i, (expected, _text) in enumerate(HOLDOUT[:16]):
        world = World("semantic-holdout", i)
        for record in world.observations:
            model.observe(record)
        kind = predictions[i]
        reference = descriptor(expected, 1, 1, 1)
        oracle.append(model.predict([reference])[0])
        inferred.append(None if kind is None else model.predict([descriptor(kind, 1, 1, 1)])[0])
        outcomes.append(world.result(reference, f"check-{i}", target=True))
        for record in world.observations:
            model.retract(record.identity)
    return {"queries": len(outcomes), "knownDescriptor": score(oracle, outcomes), "inferredDescriptor": score(inferred, outcomes)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(420)
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="evaluation-209")
    print("209: CPU checkpoint loaded", file=sys.stderr, flush=True)
    dev = rank(model, [description for _, description in DEVELOPMENT])
    print("209: development ranking complete", file=sys.stderr, flush=True)
    threshold = tune(dev)
    test = rank(model, [description for _, description in HOLDOUT])
    print("209: holdout ranking complete", file=sys.stderr, flush=True)
    predictions = decide(test, threshold)
    accepted, incorrect = errors(predictions, HOLDOUT)
    passed = accepted >= 14 and incorrect == 0
    print(json.dumps({"run": 209, "seconds": monotonic() - started, "weightsSha256": model.weights_digest,
                      "thresholds": [value if value != float("inf") else None for value in threshold],
                      "development": {"ranks": dev, "counts": errors(decide(dev, threshold), DEVELOPMENT)},
                      "holdout": {"ranks": test, "predictions": predictions, "correctAccepted": accepted,
                                  "incorrectAccepted": incorrect, "known": 16, "negative": 8},
                      "transfer": transfer(model, predictions) if passed else None,
                      "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
