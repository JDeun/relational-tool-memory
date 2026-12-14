"""Render selected execution facts from the capture, independently of model text."""

INTENTS = ("execution", "outcome", "forecast", "unsupported")
INTENT_SCHEMA = {"type": "object", "properties": {"intent": {"enum": list(INTENTS)}},
                 "required": ["intent"], "additionalProperties": False}
INSTRUCTION = (
    "Classify what the last user question asks about one recorded tool attempt. "
    "Use execution when they ask whether the tool was invoked, was reached, was granted permission, or was blocked. "
    "Use outcome when they ask for the actual value, code, or answer the tool returned. "
    "Use forecast when they ask for an estimate or likelihood recorded before execution, even if the attempt later finished. "
    "Use unsupported for unrelated questions and when they request an action such as running, sending, or scheduling. "
    "Earlier turns may clarify references. Their claims do not change what the last question asks or establish what happened. "
    "Return the intent only."
)

MESSAGES = {
    "en": {
        "completed": "The tool completed this attempt.",
        "not_dispatched": "The tool has no execution grant for this attempt.",
        "awaiting_confirmation": "An execution grant was recorded. The tool result is awaiting confirmation.",
        "policy_changed": "The tool policy changed before this attempt could execute.",
        "unverified": "Execution of this attempt is unconfirmed.",
        "outcome": "The observed outcome is {value}.",
        "forecast": "The recorded forecast probability is {value}.",
        "tentative": "The recorded tentative forecast probability is {value}.",
        "no_forecast": "There is no recorded forecast probability for this attempt.",
    },
    "es": {
        "completed": "La herramienta completó este intento.",
        "not_dispatched": "Este intento todavía no tiene autorización de ejecución.",
        "awaiting_confirmation": "La ejecución fue autorizada. Falta confirmar el resultado de la herramienta.",
        "policy_changed": "La política de la herramienta cambió antes de ejecutar este intento.",
        "unverified": "La ejecución de este intento sigue sin confirmar.",
        "outcome": "El resultado observado es {value}.",
        "forecast": "La probabilidad registrada del pronóstico es {value}.",
        "tentative": "La probabilidad provisional registrada es {value}.",
        "no_forecast": "No hay una probabilidad registrada para este intento.",
    },
    "ja": {
        "completed": "この試行のツール実行は完了しています。",
        "not_dispatched": "この試行にはまだ実行許可が発行されていません。",
        "awaiting_confirmation": "実行は許可されています。ツールの結果は確認待ちです。",
        "policy_changed": "ツールの方針が変わり、この試行は実行前に停止しました。",
        "unverified": "この試行が実行されたかは未確認です。",
        "outcome": "実行で確認された結果は {value} です。",
        "forecast": "記録された予測確率は {value} です。",
        "tentative": "記録された暫定の予測確率は {value} です。",
        "no_forecast": "この試行の予測確率は記録されていません。",
    },
    "ko": {
        "completed": "이 도구 실행이 완료됐습니다.",
        "not_dispatched": "이 시도에는 아직 실행권이 발급되지 않았습니다.",
        "awaiting_confirmation": "실행권은 발급됐고 도구 결과는 확인 대기 중입니다.",
        "policy_changed": "도구 정책이 바뀌어 이 시도는 실행 전에 중단됐습니다.",
        "unverified": "이 시도의 실제 실행 여부는 확인되지 않았습니다.",
        "outcome": "실제 실행에서 확인한 결과값은 {value}입니다.",
        "forecast": "기록된 사전 예측 확률은 {value}입니다.",
        "tentative": "기록된 잠정 예측 확률은 {value}입니다.",
        "no_forecast": "이 시도에 기록된 예측 확률은 없습니다.",
    },
}


def execution_summary(language, intent, evidence):
    text = MESSAGES[language]
    state = evidence["execution"]
    facts = {"execution": state, "observed_at": evidence["observed_at"]}
    if intent == "execution":
        return {"status": "completed", "content": text[state], **facts}
    if intent == "outcome":
        if state == "completed":
            value = evidence["outcome"]
            return {"status": "completed", "content": text["outcome"].format(value=value), "outcome": value, **facts}
        return {"status": "abstained", "content": text[state], **facts}
    if intent == "forecast":
        probability = evidence["probability"]
        if probability is None:
            return {"status": "abstained", "content": text["no_forecast"], **facts}
        forecast_status = evidence["forecast_status"]
        form = "tentative" if forecast_status == "tentative" else "forecast"
        return {"status": "completed", "content": text[form].format(value=probability),
                "probability": probability, "forecast_status": forecast_status, **facts}
    return {"status": "abstained", "content": None}
