"""Render selected execution facts from the capture, independently of model text."""

INTENTS = ("execution", "outcome", "forecast", "current_forecast", "unsupported")
INTENT_SCHEMA = {"type": "object", "properties": {"intent": {"enum": list(INTENTS)}},
                 "required": ["intent"], "additionalProperties": False}
INSTRUCTION = (
    "Classify the last user question about a tool attempt or forecast. "
    "Use execution when they ask whether the tool was invoked, was reached, was granted permission, or was blocked. "
    "Use outcome when they ask for the actual value, code, or answer the tool returned. "
    "Use forecast when they explicitly ask for the original estimate recorded before an earlier attempt, even if it later finished. "
    "Use current_forecast when they want a fresh estimate for a prospective attempt, a retry, the latest settings, or the current policy. "
    "An old estimate mentioned earlier does not turn a request for a new estimate into forecast. "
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
        "forecast": "Before this attempt, the recorded forecast probability was {value}.",
        "tentative": "Before this attempt, the recorded tentative forecast probability was {value}.",
        "no_forecast": "There is no recorded forecast probability for this attempt.",
        "snapshot_required": "A current estimate requires a new tool policy snapshot.",
        "snapshot_abstained": "There is no supported estimate for the supplied policy snapshot.",
        "snapshot_forecast": "For the supplied policy snapshot, the estimated probability of rejection is {value}.",
        "snapshot_tentative": "For the supplied policy snapshot, the tentative probability of rejection is {value}.",
    },
    "es": {
        "completed": "La herramienta completó este intento.",
        "not_dispatched": "Este intento todavía no tiene autorización de ejecución.",
        "awaiting_confirmation": "La ejecución fue autorizada. Falta confirmar el resultado de la herramienta.",
        "policy_changed": "La política de la herramienta cambió antes de ejecutar este intento.",
        "unverified": "La ejecución de este intento sigue sin confirmar.",
        "outcome": "El resultado observado es {value}.",
        "forecast": "Antes de este intento se registró una probabilidad de {value}.",
        "tentative": "Antes de este intento se registró una probabilidad provisional de {value}.",
        "no_forecast": "No hay una probabilidad registrada para este intento.",
        "snapshot_required": "Para hacer una estimación actual se necesita una nueva lectura de la política de la herramienta.",
        "snapshot_abstained": "La política proporcionada no tiene una estimación respaldada por los datos.",
        "snapshot_forecast": "Con la política proporcionada, la probabilidad estimada de rechazo es {value}.",
        "snapshot_tentative": "Con la política proporcionada, la probabilidad provisional de rechazo es {value}.",
    },
    "ja": {
        "completed": "この試行のツール実行は完了しています。",
        "not_dispatched": "この試行にはまだ実行許可が発行されていません。",
        "awaiting_confirmation": "実行は許可されています。ツールの結果は確認待ちです。",
        "policy_changed": "ツールの方針が変わり、この試行は実行前に停止しました。",
        "unverified": "この試行が実行されたかは未確認です。",
        "outcome": "実行で確認された結果は {value} です。",
        "forecast": "この試行の前に記録された予測確率は {value} でした。",
        "tentative": "この試行の前に記録された暫定の予測確率は {value} でした。",
        "no_forecast": "この試行の予測確率は記録されていません。",
        "snapshot_required": "現在の予測には、ツールのポリシーを改めて取得する必要があります。",
        "snapshot_abstained": "提示されたポリシーで根拠のある予測はまだできません。",
        "snapshot_forecast": "提示されたポリシーでの拒否確率の推定値は {value} です。",
        "snapshot_tentative": "提示されたポリシーでの暫定の拒否確率は {value} です。",
    },
    "ko": {
        "completed": "이 도구 실행이 완료됐습니다.",
        "not_dispatched": "이 시도에는 아직 실행권이 발급되지 않았습니다.",
        "awaiting_confirmation": "실행권은 발급됐고 도구 결과는 확인 대기 중입니다.",
        "policy_changed": "도구 정책이 바뀌어 이 시도는 실행 전에 중단됐습니다.",
        "unverified": "이 시도의 실제 실행 여부는 확인되지 않았습니다.",
        "outcome": "실제 실행에서 확인한 결과값은 {value}입니다.",
        "forecast": "이 시도 전에 기록한 예측 확률은 {value}였습니다.",
        "tentative": "이 시도 전에 기록한 잠정 예측 확률은 {value}였습니다.",
        "no_forecast": "이 시도에 기록된 예측 확률은 없습니다.",
        "snapshot_required": "현재 예측에는 도구 정책을 새로 확인한 값이 필요합니다.",
        "snapshot_abstained": "제출한 정책 상태에서 근거가 충분한 예측을 제공할 수 없습니다.",
        "snapshot_forecast": "제출한 정책 상태에서 예상 거절 확률은 {value}입니다.",
        "snapshot_tentative": "제출한 정책 상태에서 잠정 거절 확률은 {value}입니다.",
    },
}


def execution_summary(language, intent, evidence):
    text = MESSAGES[language]
    if intent == "current_forecast":
        return {"status": "abstained", "content": text["snapshot_required"]}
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


def forecast_summary(language, decision):
    if decision is None:
        return {"status": "abstained", "content": None, "forecast": None}
    text = MESSAGES[language]
    if decision["status"] == "abstained":
        return {"status": "abstained", "content": text["snapshot_abstained"], "forecast": decision}
    style = "snapshot_tentative" if decision["status"] == "tentative" else "snapshot_forecast"
    return {"status": "completed", "content": text[style].format(value=decision["probability"]), "forecast": decision}
