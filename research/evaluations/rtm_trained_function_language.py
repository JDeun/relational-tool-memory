import argparse
from collections import Counter
import json
from pathlib import Path
import signal
import sys
from time import monotonic
import unicodedata

import torch
from torch.nn import functional as F

from rtm_model.qwen import PersistentRTM
from qwen_physical_lora import encode
from rtm_function_language import DEVELOPMENT, errors
from rtm_function_worlds import World, descriptor
from rtm_persistent_transfer import score


SOURCE = (
    ((0,), "Reading a quoted JSON string can fail when a literal control code is unescaped."),
    ((0,), "In a string literal, a tab or line feed has to be represented by an escape."),
    ((0,), "The parser accepts control codes encoded as escape sequences inside quotes, and checks their raw form."),
    ((0,), "JSON 문자열에서 따옴표 안에 제어 코드가 직접 들어오면 이스케이프가 필요합니다."),
    ((0,), "인용 문자열 안에 개행이나 탭을 문자 그대로 쓰면 거절하는 검사입니다."),
    ((0,), "따옴표로 감싼 텍스트 값에서 이스케이프하지 않은 제어 문자를 금지합니다."),
    ((1,), "In the same INI section, an option name cannot occur more than once."),
    ((1,), "The mapping reader checks repeated keys across the entries of an individual record."),
    ((1,), "The validator can fail when two values are assigned to a field with the same name."),
    ((1,), "INI 구역에서 옵션 이름 중복을 검사합니다."),
    ((1,), "같은 섹션에서 한 설정 키를 두 번 쓰면 거절합니다."),
    ((1,), "단일 레코드 안에서 이름이 겹치는 속성이 있는지 확인합니다."),
    ((2,), "Validates that every Base64 character belongs to the allowed alphabet."),
    ((2,), "A strict Base64 decoder rejects punctuation that is outside its set of encoding symbols."),
    ((2,), "The serialized input is accepted only if written in legal symbols for the encoding."),
    ((2,), "Base64 인코딩 문자열에 허용 알파벳 외의 기호가 있는지 검사합니다."),
    ((2,), "인코딩 표기에서 정해진 문자 집합을 벗어나는 입력 문자를 거절합니다."),
    ((2,), "문자열을 바이트로 풀기 전 인코딩에 쓰는 기호만 들어 있는지 확인합니다."),
    ((3,), "Converts raw bytes to UTF-8 text and checks byte patterns that the encoding cannot decode."),
    ((3,), "A text decoder rejects an invalid byte sequence for the selected character encoding."),
    ((3,), "Checks whether the incoming bytes correspond to defined characters in a code page."),
    ((3,), "원시 바이트를 UTF-8 문자로 읽으면서 해당 인코딩에서 잘못된 바이트열을 확인합니다."),
    ((3,), "정해진 문자표에 존재하지 않는 바이트를 텍스트로 읽을 때 오류를 일으킵니다."),
    ((3,), "문자 디코더가 표현할 수 없는 바이트 값을 유효성 검사합니다."),
    ((), "Returns a file hash to help verify whether it was transmitted correctly."),
    ((), "Reads a settings file with a strict validation option."),
    ((), "Verifies the error count below a reporting threshold."),
    ((), "문자 인코딩을 선택한 뒤 문서 길이를 돌려줍니다."),
    ((), "보고서를 작성하면서 파일 형식을 검사합니다."),
    ((), "기록을 분석한 뒤 진단 메시지를 표시합니다."),
    ((0, 1), "Rejects a repeated option and checks for unescaped control characters in strings."),
    ((0, 1), "키 중복과 인용 문자열 안의 미이스케이프 제어 코드를 모두 검사합니다."),
    ((2, 3), "Validates the written encoding alphabet and decodes the binary output into UTF-8, rejecting bad bytes."),
    ((2, 3), "인코딩 기호가 허용 목록에 속하는지 검사한 뒤 결과 바이트열이 유효한 UTF-8인지 확인합니다."),
)

NEW = (
    (0, "Inside a quoted value, the literal BEL character must be escaped to produce valid input."),
    (0, "A configuration parser rejects CR physically embedded in a doubly quoted text value."),
    (0, "인용부호 안에서 BEL을 실제 문자로 두면 안 되므로 이스케이프 표기를 요구합니다."),
    (0, "문자열 리터럴의 따옴표 사이에 CR 제어 문자를 그대로 적으면 파서가 오류를 내는지 확인합니다."),
    (1, "The record consumer treats a second occurrence of an already declared field name as an error."),
    (1, "Within one object, the parser rejects another entry that repeats an existing member identifier."),
    (1, "이미 선언한 필드 이름을 한 레코드에서 한 번 더 쓰면 오류로 처리합니다."),
    (1, "객체 내부에서 이름이 일치하는 속성을 두 번째로 지정할 수 있는지 검사합니다."),
    (2, "For strict hex conversion, each character in the written string must be a legal base-16 digit."),
    (2, "The hex reader can reject printable separators outside the set of allowed digits."),
    (2, "문자열 입력을 변환하기 전에 정식 16진수 자릿수에 속하지 않는 기호를 찾아냅니다."),
    (2, "바이너리용 표기 문자열에서는 허용된 16진 문자 외에 화면에 보이는 구분자가 섞여도 오류입니다."),
    (3, "A byte outside the seven-bit range cannot be decoded as a character in this text encoding."),
    (3, "At the binary-to-text boundary, a byte unavailable in the active code page is treated as an error."),
    (3, "문자 인코딩의 범위 밖에 있는 바이트는 텍스트 문자가 될 수 없어 오류가 납니다."),
    (3, "바이너리 입력을 텍스트로 변환할 때 현재 코드페이지에서 정의하지 않은 바이트를 검사합니다."),
    (None, "Reads a configuration package and reports the number of settings."),
    (None, "Options include an unspecified strict mode for the data converter."),
    (None, "Verifies that repeated fields and raw control codes in quoted values are absent."),
    (None, "Converts an identifier to lowercase before storing it."),
    (None, "문서의 줄 개수와 단어 수를 출력합니다."),
    (None, "설정 입력에 대해 엄격 모드를 제공합니다."),
    (None, "인코딩에 맞지 않는 바이트와 잘못된 인코딩 기호가 각각 있으면 검사에서 실패합니다."),
    (None, "문서에 포함된 설정값을 나열합니다."),
)


def representations(model, texts):
    values = []
    with torch.inference_mode():
        for start in range(0, len(texts), 6):
            batch = encode(model.tokenizer, texts[start:start + 6])
            output = model.backbone.model(**batch, use_cache=False, output_hidden_states=True, return_dict=True)
            mask = batch.attention_mask.unsqueeze(-1)
            values.append(torch.cat([F.normalize((output.hidden_states[i] * mask).sum(1), dim=1) for i in (12, 24)], dim=1))
    return torch.cat(values)


def ngrams(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return Counter(text[i:i+n] for n in (2, 3, 4) for i in range(len(text) - n + 1))


def lexical(texts):
    grams = [ngrams(text) for text in texts]
    vocabulary = sorted(set().union(*grams[:len(SOURCE)]))
    return F.normalize(torch.tensor([[counts[token] for token in vocabulary] for counts in grams], dtype=torch.float32), dim=1)


def fitted_scores(features):
    count = len(SOURCE)
    center = features[:count].mean(dim=0)
    features = F.normalize(features - center, dim=1)
    target = torch.tensor([[float(i in labels) for i in range(4)] for labels, _ in SOURCE])
    head = torch.nn.Linear(features.shape[1], 4)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=60, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(features[:count]), target) + 0.003 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return head(features[count:]).sigmoid().detach()


def decisions(scores, threshold):
    values, indices = scores.topk(2)
    minimum, margin = threshold
    return [i if p >= minimum and q < minimum and p - q >= margin else None
            for (p, q), (i, _) in zip(values.tolist(), indices.tolist(), strict=True)]


def calibrate(scores):
    search = [(p, margin) for p in (0.35, 0.45, 0.5, 0.55, 0.65, 0.75, 0.9, 1.1)
              for margin in (0.1, 0.15, 0.2, 0.3)]

    def objective(threshold):
        correct, wrong = errors(decisions(scores, threshold), DEVELOPMENT)
        return wrong, -correct, *threshold

    return min(search, key=objective)


def transfer(model, predictions):
    outcome, actual, reference = [], [], []
    for i, (kind, _description) in enumerate(NEW[:16]):
        world = World("trained-semantic", i)
        for record in world.observations:
            model.observe(record)
        query = descriptor(kind, 1, 1, 1)
        expected = [query] if predictions[i] is None else [query, descriptor(predictions[i], 1, 1, 1)]
        forecasts = model.predict(expected)
        reference.append(forecasts[0])
        actual.append(forecasts[1] if len(forecasts) == 2 else None)
        outcome.append(world.result(query, f"check-{i}", target=True))
        for record in world.observations:
            model.retract(record.identity)
    return {"knownDescriptor": score(reference, outcome), "inferredDescriptor": score(actual, outcome)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(420)
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="evaluation-216")
    texts = [description for _, description in SOURCE + DEVELOPMENT + NEW]
    report = {}
    for name, features in (("characterNGram", lexical(texts)), ("qwen", representations(model, texts))):
        scores = fitted_scores(features)
        threshold = calibrate(scores[:len(DEVELOPMENT)])
        predictions = decisions(scores[len(DEVELOPMENT):], threshold)
        correct, wrong = errors(predictions, NEW)
        print(f"216: scored {name}, accepted {correct} correct and {wrong} wrong", file=sys.stderr, flush=True)
        report[name] = {"threshold": threshold, "development": errors(decisions(scores[:len(DEVELOPMENT)], threshold), DEVELOPMENT),
                        "correctAccepted": correct, "incorrectAccepted": wrong, "predictions": predictions,
                        "holdoutScores": scores[len(DEVELOPMENT):].tolist()}
    qwen = report["qwen"]
    passed = qwen["correctAccepted"] >= 14 and qwen["incorrectAccepted"] == 0
    print(json.dumps({"run": 216, "seconds": monotonic() - started, "known": 16, "negative": 8, "arms": report,
                      "transfer": transfer(model, qwen["predictions"]) if passed else None,
                      "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
