"""Test model isolation and bounded multilingual generation with live RTM memory."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import signal
import sys
from time import monotonic

import torch

from rtm_model.qwen import PersistentRTM
from qwen_physical_lora import encode
from rtm_function_worlds import World, descriptor


QUESTIONS = {
    "ko": (
        ("현장 인수인계에는 안전 점검표가 214번, 장비 반납표가 357번이라고 적혀 있다. "
         "신입 직원은 오후에 기존 안전 점검을 다시 확인해야 한다. 필요한 문서 번호를 세 자리 숫자로 답하라.\n답:", 214),
        ("미술관은 제1전시관의 전시 조명 기록을 326번, 수장고의 습도 기록을 589번에 보관한다. "
         "오늘 요청한 자료는 수장고의 환경 기록이다. 필요한 자료 번호를 세 자리 숫자로 답하라.\n답:", 589),
        ("정비팀은 부품을 138개 갖고 있었다. 오전에 24개가 추가되고 오후에 12개를 사용했다. "
         "다른 변동은 없었다. 남은 부품 수를 세 자리 숫자로 답하라.\n답:", 150),
        ("화물은 얼어 있으면 482번 창구, 얼지 않고 깨지기 쉬우면 673번 창구에 맡긴다. "
         "이 화물은 실온에 있고 깨지기 쉬운 유리다. 창구 번호를 세 자리 숫자로 답하라.\n답:", 673),
    ),
    "en": (
        ("A warehouse memo assigns form 241 to broken seals and form 538 to missing labels. "
         "The incoming boxes all have labels, but one seal broke in transit. Which form should the clerk use? "
         "Give the three-digit number.\nAnswer:", 241),
        ("The museum keeps the current lighting report under record 649 and the humidity report under record 287. "
         "The conservator asks for the humidity report for today's review. Give its three-digit record number.\nAnswer:", 287),
        ("A workshop starts with 144 screws. It receives 27 more before lunch and uses 11 in the afternoon. "
         "There are no other changes. How many screws remain? Give the three-digit number.\nAnswer:", 160),
        ("A service desk uses queue 315 for remote work and queue 726 for onsite work. "
         "The technician will go to the building and make the repair in person. Give the three-digit queue number.\nAnswer:", 726),
    ),
    "es": (
        ("La oficina guarda el informe de consumo de agua en el registro 374 y el informe de electricidad en el 521. "
         "La solicitud pide el consumo de agua del mes. Responde con el número de tres cifras del registro.\nRespuesta:", 374),
        ("En el museo, el permiso de fotografía es el documento 286 y el permiso de filmación es el 647. "
         "El equipo va a grabar un vídeo, sin tomar fotos. Escribe el número de tres cifras del permiso necesario.\nRespuesta:", 647),
        ("En el taller había 172 piezas. Recibieron 16 piezas nuevas y usaron 28. No hubo otros movimientos. "
         "¿Cuántas piezas quedan? Escribe la respuesta con tres cifras.\nRespuesta:", 160),
        ("Para una entrega nocturna se usa el muelle 843. Para una entrega de día con carga frágil se usa el 267. "
         "La entrega llega al mediodía y contiene vidrio frágil. Escribe el número de tres cifras del muelle.\nRespuesta:", 267),
    ),
    "ja": (
        ("倉庫では、出荷時の点検記録を文書382、返品時の確認記録を文書564として保存します。"
         "今日の依頼は返品した荷物の確認記録です。必要な文書番号を3桁の数字で答えてください。\n答え:", 564),
        ("資料室では、改装前の写真を資料275、改装後の写真を資料631にまとめています。"
         "担当者は工事が始まる前の部屋を確認したいです。資料番号を3桁の数字で答えてください。\n答え:", 275),
        ("作業場には部品が125個ありました。新たに34個受け取り、そのうち9個を使いました。"
         "それ以外の変化はありません。残った部品の数を3桁の数字で答えてください。\n答え:", 150),
        ("冷蔵品は受付728、冷蔵不要で壊れやすい荷物は受付493に運びます。"
         "この荷物は室温で保管できる壊れやすい陶器です。受付番号を3桁の数字で答えてください。\n答え:", 493),
    ),
}


def greedy(forward, batch, eos_tokens, *, cached=False, steps=16):
    ids, mask = batch.input_ids, batch.attention_mask
    generated = []
    cache = None
    with torch.inference_mode():
        for _ in range(steps):
            positions = (mask.cumsum(dim=1) - 1).clamp_min(0)[:, -ids.shape[1]:]
            output = forward(input_ids=ids, attention_mask=mask, position_ids=positions, past_key_values=cache,
                             use_cache=cached, logits_to_keep=1)
            cache = output.past_key_values if cached else None
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(token)
            ids = token if cached else torch.cat((ids, token), dim=1)
            mask = torch.cat((mask, torch.ones_like(token)), dim=1)
    completions = []
    for row in torch.cat(generated, dim=1).tolist():
        stop = next((i for i, token in enumerate(row) if token in eos_tokens), len(row))
        completions.append(row[:stop])
    return completions


def evaluate(model, *, cached=False):
    world = World("commercial-multilingual-242", 0)
    eos = model.backbone.generation_config.eos_token_id
    eos_tokens = set(eos if isinstance(eos, list) else (eos,))
    for record in world.observations:
        model.observe(record)
    related = [descriptor(kind, bit, bit, 1) for kind in range(4) for bit in (0, 1)]
    results = {}
    cache_checks = {}
    for language, examples in QUESTIONS.items():
        batch = encode(model.tokenizer, [prompt for prompt, _ in examples])
        original = greedy(model.backbone, batch, eos_tokens, cached=cached)
        if cached:
            full = greedy(model.backbone, batch, eos_tokens, steps=2)
            cache_checks[language] = full == [tokens[:2] for tokens in original]
        assert all(value is not None for value in model.predict(related))
        rank = model.rank_instruments("Predict when a tool rejects a request with too many files.",
                                      ["Read the current maximum accepted file count.", "Read the color of the report cover."])
        assert sorted(rank) == [0, 1]
        compared = greedy(model, batch, eos_tokens, cached=cached)
        answers = model.tokenizer.batch_decode(compared, skip_special_tokens=True)
        records = []
        for plain, attached, decoded, (_, truth) in zip(original, compared, answers, examples, strict=True):
            first = re.search(r"(?<!\d)\d{3}(?!\d)", decoded)
            records.append({"sameTokens": plain == attached, "expected": truth, "decoded": decoded,
                            "correct": bool(first and int(first[0]) == truth)})
        results[language] = records
        print(f"Completed {language} ({sum(row['correct'] for row in records)}/{len(records)} correct).",
              file=sys.stderr, flush=True)
    return results, cache_checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    signal.alarm(420)
    began = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="multilingual-isolation", warmup=False)
    results, checks = evaluate(model, cached=args.cached)
    scores = {name: sum(row["correct"] for row in records) for name, records in results.items()}
    isolated = all(row["sameTokens"] for records in results.values() for row in records)
    quality = sum(scores.values()) >= 13 and min(scores.values()) >= 3
    print(json.dumps({"run": 244 if args.cached else 242, "seconds": monotonic() - began,
                      "decision": "keep" if isolated and quality and all(checks.values()) else "discard", "isolated": isolated,
                      "qualityGate": quality, "correct": sum(scores.values()), "total": 16, "byLanguage": scores,
                      "cacheMatchesFullRecompute": checks,
                      "fixtureSha256": sha256(json.dumps(QUESTIONS, ensure_ascii=False).encode()).hexdigest(),
                      "results": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
