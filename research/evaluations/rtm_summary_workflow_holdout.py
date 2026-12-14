"""Paired holdout for named fields across new multilingual business tasks."""

import argparse
import asyncio
import json
from math import ceil
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat
from rtm_multilingual_revision_context import normalized
from rtm_named_summary_fields import PROMPT, schema, truth, verify, verify_controls
from rtm_summary_chronological_evidence import evaluate
from structured_causal_discovery import DIGEST, MODEL


INVENTORY = {
    "en": ("Inventory {a} has 247 in Bay Reed, {b} has 506 in Bay Cedar, and {c} has 908 in Bay Moss.",
           "Would Bay Alder and 771 work for the first item?",
           "The first count is 328. The third moves to Bay Topaz. Leave their other fields alone.",
           "Give my confirmed count and storage location for {c} and {a}."),
    "es": ("Hay 247 de {a} en Bay Reed, 506 de {b} en Bay Cedar y 908 de {c} en Bay Moss.",
           "¿Servirían Bay Alder y 771 para el primero?",
           "El primer lote tiene 328. El tercero se traslada a Bay Topaz. El resto de sus datos se mantiene.",
           "Dame la cantidad y la ubicación confirmadas de {c} y {a}."),
    "ja": ("在庫 {a} は Bay Reed に247個、{b} は Bay Cedar に506個、{c} は Bay Moss に908個です。",
           "最初の在庫を Bay Alder にして771個とする案はどうですか？",
           "最初の数量は328個、三番目の保管場所は Bay Topaz に訂正します。他の項目は前のままです。",
           "{c} と {a} の確定した数量と保管場所を教えてください。"),
    "ko": ("재고 {a}는 Bay Reed에 247개, {b}는 Bay Cedar에 506개, {c}는 Bay Moss에 908개입니다.",
           "첫 재고를 771개로 보고 Bay Alder에 두면 어떨까요?",
           "첫 재고는 328개로 수정하고 세 번째는 Bay Topaz로 옮깁니다. 나머지 항목은 그대로 두세요.",
           "{c}와 {a}의 확정 수량과 보관 위치를 알려 주세요."),
}
INVOICE = {
    "en": ("Record invoice {a} for 614.27 with Pixel Ledger as the vendor. {b} is a separate invoice for 391.08.",
           "I corrected {a} to 642.38 first. Its vendor is unchanged.",
           "We then signed for 685.43 on {a}. The intermediate 642.38 was voided.",
           "Are we also changing the vendor to Slate Ledger?",
           "No, keep the vendor we recorded at the start. State the vendor and amount on {a}."),
    "es": ("Registra la factura {a} por 614.27 y el proveedor Pixel Ledger. La de 391.08 corresponde a {b}.",
           "Primero rectifiqué {a} a 642.38. Se mantiene el proveedor.",
           "Después firmamos {a} por 685.43 y anulamos el importe provisional de 642.38.",
           "¿Cambiamos también el proveedor a Slate Ledger?",
           "No, conserva al proveedor del registro inicial. Indica el proveedor y el importe de {a}."),
    "ja": ("請求書 {a} は金額614.27、取引先 Pixel Ledger で記録します。金額391.08は別件の {b} です。",
           "まず {a} を642.38に訂正しました。取引先は変えません。",
           "その後 {a} は685.43で確定しました。途中の642.38は取り消しました。",
           "取引先も Slate Ledger に変更しますか？",
           "いいえ、当初の取引先のままです。{a} の取引先と確定金額を教えてください。"),
    "ko": ("청구서 {a} 금액은 614.27이고 공급사는 Pixel Ledger입니다. 별도 청구서 {b}는 391.08입니다.",
           "처음 {a}를 642.38로 정정했습니다. 공급사는 유지합니다.",
           "이후 {a}는 685.43으로 확정했고 중간 금액 642.38은 취소했습니다.",
           "공급사도 Slate Ledger로 바꿀까요?",
           "아니요, 처음 기록한 공급사를 유지합니다. {a}의 공급사와 금액을 알려 주세요."),
}
SHIPPING = {
    "en": ("{a} uses Nordic Relay and Dock Rain. The other shipment, {b}, uses Cedar Parcel and Dock Slate.",
           "I have changed {b} to transporter Amber Haul and moved the first shipment to Dock Coral.",
           "Dock Wheat was only a rejected option for {a}. Keep its original transporter.",
           "List the confirmed handoff location and transporter for {b}, then for {a}."),
    "es": ("{a} va con Nordic Relay y se entrega en Dock Rain. El otro envío, {b}, va con Cedar Parcel a Dock Slate.",
           "He cambiado el transportista de {b} a Amber Haul y el punto de entrega del primer envío a Dock Coral.",
           "Dock Wheat fue una propuesta rechazada para {a}. Conserva su transportista original.",
           "Dame el punto de entrega y el transportista confirmados de {b}, y luego los de {a}."),
    "ja": ("{a} の運送会社は Nordic Relay、受け渡し先は Dock Rain です。もう一件 {b} は Cedar Parcel と Dock Slate です。",
           "{b} の運送会社を Amber Haul に、最初の荷物の受け渡し先を Dock Coral に変えました。",
           "{a} の Dock Wheat は却下した案です。運送会社は最初のままです。",
           "{b} と {a} の順に、確定した受け渡し先と運送会社を挙げてください。"),
    "ko": ("{a}의 운송사는 Nordic Relay이고 인계 지점은 Dock Rain입니다. 다른 배송 {b}는 Cedar Parcel과 Dock Slate입니다.",
           "{b}의 운송사를 Amber Haul로, 첫 배송 건의 인계 지점을 Dock Coral로 변경했습니다.",
           "{a}에 대해 Dock Wheat는 기각한 제안입니다. 운송사는 원래 업체 그대로입니다.",
           "{b}, {a} 순서로 확정 인계 지점과 운송사를 알려 주세요."),
}


def build(language, index, templates, assistant, fields, values, forbidden, records):
    ids = {key: f"R302-{language.upper()}{index}{j}" for j, key in enumerate("abc", start=1)}
    messages = [{"role": "assistant" if n == assistant else "user", "content": text.format(**ids)}
                for n, text in enumerate(templates[language])]
    required = tuple(item for record, facts in zip(records, values, strict=True) for item in (ids[record], *facts))
    return (f"{language}-{index}", {"messages": messages}, required, forbidden), tuple((ids[record], fields) for record in records)


def holdout():
    for language in INVENTORY:
        yield language, *build(language, 1, INVENTORY, 1, ("quantity", "storage location"),
                               (("908", "Bay Topaz"), ("328", "Bay Reed")),
                               ("247", "506", "Bay Cedar", "Bay Moss", "Bay Alder", "771"), "ca")
        yield language, *build(language, 2, INVOICE, 3, ("vendor", "amount"), (("Pixel Ledger", "685.43"),),
                               ("614.27", "642.38", "391.08", "Slate Ledger"), "a")
        yield language, *build(language, 3, SHIPPING, -1, ("handoff location", "transporter"),
                               (("Dock Slate", "Amber Haul"), ("Dock Coral", "Nordic Relay")),
                               ("Dock Rain", "Cedar Parcel", "Dock Wheat"), "ba")


async def baseline(model, sample, plan):
    _, payload, required, forbidden = sample
    messages = payload["messages"]
    system = PROMPT.format(fields=json.dumps(dict(plan), ensure_ascii=False))
    started = perf_counter()
    reply = await model._complete([{"role": "system", "content": system}, *messages], 128, schema=schema(plan))
    seconds = perf_counter()-started
    values = verify(reply["content"], messages, plan)
    expected = truth(required, plan)
    returned = [normalized(value) for record in (values or {}).values() for value in record.values()]
    leaked = sorted({item for item in forbidden if any(normalized(item) in value for value in returned)})
    return {"passed": values == expected and not leaked, "seconds": seconds, "leaked": leaked, "verified": values,
            "expected": expected, "draft": reply["content"], "backend": model.profile}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", choices=("forward", "reverse"), required=True)
    args = parser.parse_args()
    verify_controls()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for i, (language, sample, plan) in enumerate(holdout()):
        order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
        results = {arm: await (baseline(model, sample, plan) if arm == "baseline" else
                               evaluate(model, sample, plan, args.order == "reverse")) for arm in order}
        rows.append({"case": sample[0], "language": language, **results})
        print(sample[0], {arm: results[arm]["passed"] for arm in order}, file=sys.stderr, flush=True)
    totals = {}
    for arm in ("baseline", "candidate"):
        by_language = {lang: sum(row[arm]["passed"] for row in rows if row["language"] == lang) for lang in INVENTORY}
        seconds = sorted(row[arm]["seconds"] for row in rows)
        totals[arm] = {"correct": sum(by_language.values()), "by_language": by_language,
                       "leaks": sum(bool(row[arm]["leaked"]) for row in rows), "p95_seconds": seconds[ceil(.95*len(rows))-1]}
    before, after = totals["baseline"], totals["candidate"]
    passed = (after["correct"] >= max(11, before["correct"]) and min(after["by_language"].values()) >= 2
              and after["leaks"] == 0 and after["p95_seconds"] <= 25)
    print(json.dumps({"run": 302, "decision": "keep-structured-candidate" if passed else "discard", "order": args.order,
                      "model": MODEL, "digest": DIGEST, "totals": totals, "approved_customer_cases": 0, "rows": rows},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
