# RTM 배포 후보와 운영 검증

배포 후보는 승인된 입력 범위에서 도구 결과를 예측하는 단일 노드 서비스입니다. 학습형 관계 기억과 도구 결과 예측을 [원래 구상](concept-freeze-v0.3.md)에 맞춰 유지합니다. 새 스키마 경로는 실제 실행 결과를 영속 저널에 저장하고, 증거가 달라지면 검증된 관계와 모델 내부 판독 상태를 다시 구성합니다. [스키마 탐색 범위](schema-discovery.md)

이번 연구의 완료 범위는 Mac과 GB10에서 재현할 수 있는 배포 후보입니다. 공개·통제 표본으로 관계의 학습과 복원, 미사용 입력과 다국어, 동일 근거의 비교군, 동시 부하와 장애 복구를 검증합니다. 고객 트래픽과 고객 환경에서만 확인할 수 있는 채택 조건은 이번 연구 목표에서 제외합니다. [원래 구상별 검증 범위](README.md#원래-구상과-현재-검증-범위)

능동 검사 후보는 연결 시점과 운영 중의 품질을 따로 확인합니다. Mac과 GB10의 통제 스코프 32개에서 독립된 실제 결과를 대조하자 정상 및 단서 신뢰도 저하 16개를 통과시키고 처음부터 정보가 없는 8개를 보류했습니다. 판정 직후 무통보로 정보가 사라진 8개는 기존 판정을 유지했고, 학습형 확률의 오차가 허용 한도를 넘었습니다. 이 검증에서 기존 판정을 재사용하는 방식은 채택 기준에 미달했습니다. [스코프별 실제 검사와 상태 전환](../research-history/rolling-contrast-probes-autoresearch.md#r559-결과)

신규 스코프의 순차 품질 확인은 두 장치의 48개 통제 스코프에서 참여 조건을 만족했고, 고정 시험 대비 정상에서 65.5%, 신뢰도가 낮아진 경우 42.6% 적은 호출을 사용했습니다. 조회가 서로 독립인 검증기의 후속 48개 스코프에서는, 두 결과가 이미 같을 때 기준점 호출을 생략해 승인 상태와 실제 참조 영수증을 유지하면서 호출을 약 13% 더 줄였습니다. 운영 중 무통보 전환은 승인 시 확인과 별개이며, 유한 기간 감시 시험에서 정한 검출 기준이 남아 있습니다. [순차 품질 확인](../research-history/rolling-contrast-probes-autoresearch.md#r561-결과) · [초기 검사 생략](../research-history/rolling-contrast-probes-autoresearch.md#r563-결과)

후속 통제 시험에서는 두 후보 개입의 실제 결과를 읽는 감시가 늦은 무통보 전환을 더 많이 감지했습니다. 실제 호출 336회 안에 두 전환 분할 각각 27/32개와 24/32개를 감지했고, 두 번째 분할에서 80% 검출 기준에 미달했습니다. [두 후보 개입의 실측 비교](../research-history/rolling-contrast-probes-autoresearch.md#r565-결과)

참조 결과를 한 건 더 읽은 후속 128개 스코프 시험에서는 두 전환 분할에서 각각 38/48개와 44/48개를 감지했습니다. 첫 분할은 한 건 차이로 80% 기준에 미달했습니다. 별도 시험에서 실제 참조를 관계 판독에 반영하자 정보가 없는 스코프의 확률 오차는 줄었으며, 같은 참조를 읽은 직접 계산이 전체에서 더 정확했습니다. [후속 감시 실측](../research-history/rolling-contrast-probes-autoresearch.md#r566-결과) · [모델과 직접 판독의 비교](../research-history/rolling-contrast-probes-autoresearch.md#r569-결과)

## 서비스 시작

Linux 이미지는 [고정 Dockerfile](../deploy/rtm/Dockerfile)과 [스키마 의존성 해시](../deploy/rtm/schema-requirements.lock)로 빌드합니다. 실행 계정은 UID `10001`이며 모델은 읽기 전용으로 마운트할 수 있습니다. 기존 1.0 경로와 스키마 경로는 각각의 SQLite 파일을 사용합니다. 읽기 토큰과 증거 기록 토큰을 별도 파일에 두고, 읽기 토큰은 예측 클라이언트에, 실행기 토큰은 실제 도구 결과를 기록할 수 있는 실행기에 부여합니다.

```sh
python -m rtm_service serve \
  --db "$rtm_schema_ledger" \
  --checkpoint "$rtm_checkpoint" \
  --token-file "$rtm_forecast_token_file" \
  --schema-manifest "$rtm_schema_manifest" \
  --memory-weights research/models/rtm-persistent-sparse.safetensors \
  --executor-token-file "$rtm_executor_token_file"
```

선언 파일의 `scopes` 목록마다 `name`, `schema`, `points`, `compound`를 지정합니다. `schema`는 읽기 전용으로 등록한 도구의 JSON Schema이고, `points`는 호출자가 승인한 `payload`와 `context`의 목록입니다. `compound`를 켜면 두 수치 비교의 결합 가설을 허용합니다. `/readyz`는 모델의 초기 판독과 저널 준비가 끝났는지, 인증된 `/metrics`는 응답 상태별 수를 반환합니다. 직접 HTTPS를 제공할 때는 `--ssl-certfile`과 `--ssl-keyfile`을 함께 사용합니다. [스키마 계약](schema-discovery.md#openapi-mcp와-서비스) · [Uvicorn 설정](https://www.uvicorn.org/settings/)

```json
{
  "scopes": [{
    "name": "count-preview",
    "schema": {"type": "integer", "minimum": 0},
    "points": [
      {"payload": 1, "context": {"limit": 2}},
      {"payload": 3, "context": {"limit": 2}}
    ],
    "compound": false
  }]
}
```

| 작업 | HTTP 경로 |
| --- | --- |
| 읽기 토큰으로 결과 예측 | `POST /v2/schema-memories/{scope}/forecast` |
| 실행기 토큰으로 다음 계획 받기 | `GET /v2/schema-memories/{scope}/probe` |
| 실행기 토큰으로 필요한 읽기 계측 제안 받기 | `GET /v2/schema-memories/{scope}/instrument-plan` |
| 실행기 토큰으로 증거 추가, 정정, 철회 | `POST /v2/schema-memories/{scope}/events` |

증거 이벤트는 `event_id`, `expected_revision`, `schema_sha256`, `source`, `type`을 공통으로 사용합니다. `observe`에는 승인 목록의 `point` 인덱스와 실제 결과 `rejected`를, `probe`에는 계획의 `plan_sha256`도 함께 보냅니다. `correct`는 이전 이벤트 ID인 `target`과 정정 값을, `retract`는 `target`을 받습니다. 모든 거절 결과는 0 또는 1로 기록합니다. 성공 응답 뒤 동일한 이벤트를 재전송하면 같은 리비전의 접수 결과를 받습니다. 다른 증거가 먼저 기록되면 새 리비전에서 증거를 검토합니다. 저장소 점유에 따른 `503`과 `Retry-After`를 받으면 같은 이벤트 ID로 다시 시도할 수 있습니다. [저널과 검증](../rtm_model/schema_journal.py)

읽기 계측은 스코프에서 선택적으로 허용합니다. 새 값을 실행 증거에 합치려면 발급한 계획을 제출해야 합니다. 도구 자격증명과 실제 실행은 운영자가 승인한 실행기가 관리합니다. [계측 선언과 요청 계약](schema-discovery.md#실행-중-읽기-계측-추가)

## 선택형 대화 경로

스키마 서비스에 `--chat-model`과 `--chat-digest`를 함께 지정하면 같은 호스트의 Ollama를 사용하는 `POST /v2/chat`을 엽니다. `--chat-port`는 기본값 11434인 루프백 포트를 바꿉니다. 운영자가 설치한 모델 이름과 전체 다이제스트를 확인합니다. 컨테이너에서 사용하려면 추론 서버가 RTM 서비스와 루프백을 공유하는 환경을 구성해야 합니다. 기존의 도구 예측은 이 설정과 별도로 동작합니다. [Ollama 대화 API](https://docs.ollama.com/api/chat) · [모델 다이제스트 확인](https://docs.ollama.com/api/tags)

실행기 토큰으로 `POST /v2/chat/warmup`을 호출해 모델을 올리고, 읽기 토큰으로 `GET /v2/chat/ready`에서 준비 상태를 확인합니다. 모델이 아직 준비되지 않았거나 이미 내려갔으면 대화는 503을 반환합니다. `/readyz`는 도구 예측의 준비 상태를 반환합니다. [Ollama 모델 올리기](https://docs.ollama.com/faq#how-can-i-preload-a-model-into-ollama-to-get-faster-response-times)

읽기 토큰으로 아래와 같이 보냅니다. `messages`는 사용자로 시작해 사용자로 끝나는 대화 기록입니다. 메시지는 최대 11개이며 전체 텍스트는 UTF-8 기준 3,000바이트로 제한합니다. 서비스는 대화 기록을 증거 원장에 저장하지 않습니다.

```json
{
  "messages": [{"role": "user", "content": "이 요청에서 도구가 거부할 가능성이 얼마나 되나요?"}],
  "tool_context": {
    "scope": "count-preview",
    "forecast": {"payload": 1, "context": {"limit": 2}, "schema_sha256": "<등록한 스키마 해시>"}
  }
}
```

`tool_context`를 넣으면 해당 예측의 확률을 대화 모델에 전달합니다. 릴리스 클라이언트가 도구 결과를 사용할 때는 응답의 별도 `forecast` 필드에 들어 있는 확률과 리비전을 읽습니다. 예측이 보류되면 답변 생성 전에 해당 상태를 반환합니다. 일반 대화 요청에는 `tool_context`를 생략합니다.

Mac에서 고정 Gemma 모델로 공개 Belebele 문항 96개를 평가했습니다. 영어·스페인어 각 23/24, 일본어 21/24, 한국어 22/24였고 모델을 준비한 뒤 HTTP p95는 5.15초였습니다. 실제 SQLite 예측을 연결한 요청은 네 언어 합계 8/8건에서 수락·거부를 정확히 답했습니다. 대화 모델을 같은 프로세스의 실행 중에 연결 해제해도 도구 예측과 원장은 유지됐습니다. [공개 시험과 장애 격리 결과](../research/results/rtm-autoresearch-256.json)

첫 자유형 사실 정정 시험에서 두 턴을 모두 통과한 대화는 10/12개였습니다. 한국어는 1/3개를 통과해 언어별 기준인 2/3개에 미달했습니다. Gemma 가중치는 운영자가 별도로 설치하며 사용에는 Gemma 이용약관이 적용됩니다. [정정 평가 257](../research/results/rtm-autoresearch-257.json) · [Gemma 이용약관](https://gemma.ai/resources/terms/)

후속 12건에서 사실 보존 지시를 넣어 정답이 9건에서 10건으로 늘었습니다. 한국어는 1/3에 그쳐 제품에는 적용하지 않았습니다. [새 문항 비교 258](../research/results/rtm-autoresearch-258.json)

사용자가 제공한 사실로 안내 문장을 쓰거나 고칠 때는 같은 읽기 토큰으로 `POST /v2/chat/verified-summary`를 호출할 수 있습니다. 요청은 `messages`만 받습니다. 모델이 초안에 명시한 현재값과 폐기값이 실제 사용자 메시지에 있었는지 확인하고, 현재값은 답변에 남고 폐기값은 제거됐을 때 문장을 반환합니다. 이 검사를 통과하지 못하면 `status: "abstained"`와 `content: null`을 반환합니다. 검사 범위는 모델이 선택한 문자열입니다. 사용자의 의도에 맞는 사실을 빠짐없이 골랐는지는 별도의 대화 평가에서 채점합니다. [응답 검증 코드](../rtm_service/verified_summary.py)

사전 등록한 새 확인 대화 12개에서 기본 대화는 9/12개, 새 경로는 12/12개를 두 턴 모두 통과했습니다. 한국어는 0/3에서 3/3으로 개선됐고, 정정 후 이전 값이 남은 답변은 0건이었습니다. 새 경로의 p95는 15.61초였습니다. 기본 대화의 공개 독해 답 16/16개가 기존 결과와 일치했고, 실제 SQLite 예측을 연결한 답 8/8건과 대화 백엔드 장애 격리를 확인했습니다. [새 문항과 회귀 평가 263](../research/results/rtm-autoresearch-263.json)

같은 모델을 사용한 7메시지 정정 시험에서는 일반 답변 15/16건, 검증 답변 13/16건이 통과했습니다. 검증 답변은 일본어 두 건과 한국어 한 건을 보류했습니다. 전달한 검증 답변에서 이전 값, 다른 업무의 값, 미확인 값의 노출은 0건이었지만 전체와 언어별 기준에 미달했습니다. [새 다국어 대화 시험 285](../research/results/rtm-autoresearch-285.json)

로컬 대화와 `policy-version-dispatch/1` 수집을 함께 설정하면 읽기 권한으로 `POST /v2/chat/tool-execution`에 `scope`, `attempt`, `language`, `messages`를 전달할 수 있습니다. 언어는 `en`, `es`, `ja`, `ko`를 지원합니다. 모델은 질문에서 필요한 정보가 실행 여부, 실제 결과, 사전 예측 중 무엇인지 선택합니다. 응답의 상태와 값은 영속 기록에서 읽으며 확인되지 않은 결과나 범위 밖 질문은 보류합니다. 네 언어의 신규 질문 16건에서 상태를 구분했고 실제 모델의 p95는 4.48초였습니다. [실행 상태의 다국어 시험](../research-history/grounded-execution-status-autoresearch.md)

### 현재 도구 정책의 대화형 예측

`tool-execution`은 한 시도의 과거 기록을 설명합니다. 현재 예측을 묻는 경우에는 새 공급자 상태가 필요하다고 응답합니다. 현재 정책 스냅샷을 확인한 실행기는 `bind_policy_version: true`인 스코프에서 `POST /v2/chat/versioned-forecast`에 `scope`, `language`, `messages`와 `snapshot`을 함께 보냅니다. `snapshot`은 조건부 예측과 동일한 `attempt`, `policy_version`, `forecast` 객체입니다. 모델은 질문의 목적을 선택하고, 수치와 상태는 스냅샷을 활성 근거와 대조한 제품 코드가 반환합니다. 스냅샷이 다른 정책 버전을 가리키거나 근거가 불충분하면 확률을 보류합니다.

응답의 `forecast`에는 제출한 시도 ID, 공급자 버전, 근거 리비전과 확률 또는 보류가 담깁니다. 이 시점에는 도구를 실행하지 않았습니다. 실제 실행은 이 예측을 `execute_versioned`에 넘겨 공급자가 실행 트랜잭션에서 정책 버전을 확인하도록 연결합니다. 같은 공급자 상태에서의 예측과 도구에서 확인한 결과를 각각 표시할 수 있습니다. [다국어 정책 스냅샷 검증](../research-history/versioned-forecast-conversation-autoresearch.md)

영어·스페인어·일본어·한국어에서 과거 기록의 질문 24건과 OpenAPI·MCP 정책 스냅샷의 질문 24건을 모두 정확히 처리했습니다. 현재 확률을 물은 질문에 과거 확률이 유출된 건은 0건입니다. 새 버전의 학습 전에는 8건을 보류했고 예측 뒤 정책이 바뀐 두 건은 공급자가 실행 전에 차단했습니다. [제품 HTTP 결과](../research/results/rtm-autoresearch-404.json)

기존 96개 다국어 질문도 모두 정확히 처리했습니다. 범위 밖 요청 24건은 보류했고 원장의 상태·결과·확률을 잘못 전달한 경우는 0건입니다. [이전 평가의 회귀 재현](../research/results/rtm-autoresearch-405.json)

후속 시험에서는 실행 여부와 반환값의 구분을 명시한 지시문을 같은 모델로 비교했습니다. 실제 HTTP 경로에서 기존 확장 질문 64건의 정답이 61건에서 63건으로 늘었고, 독립 질문 32건은 모두 맞혔습니다. 두 평가에서 범위 밖 질문 24건을 모두 보류했고 확인된 원장 상태·결과·예측과 불일치한 사실은 0건이었습니다. 이전 대화의 완료 주장 뒤 사전 확률을 묻는 한국어 질문 한 건에서는 응답 종류를 오분류했습니다. [독립 비교와 제품 검증](../research-history/execution-intent-comparison-autoresearch.md)

사용자가 확정한 값을 기준으로 지시를 수정한 후보는 새 네 언어 사례에서 기존 검증 답변 6/12건을 12/12건으로 개선했습니다. 후보 코드를 직접 실행했을 때도 새 12건과 이전 정정 네 사례는 맞았지만, 새 대화의 p95는 26.17초로 사전 기준 25초를 넘었습니다. 이 릴리스에서는 기존 지시를 사용합니다. [독립 비교 287](../research/results/rtm-autoresearch-287.json) · [제품 후보 재시험 288](../research/results/rtm-autoresearch-288.json)

두 업무의 최신 정보를 한꺼번에 확인하는 시험에서는 기존 지시와 두 후보 모두 0/4건이었습니다. 검증을 통과한 답변이 수정되지 않은 장소와 시간을 빠뜨렸습니다. 한 답변의 여러 업무에 대해 필드가 빠짐없이 포함되는지 확인하는 기능은 추가 검증이 필요합니다. [복수 업무 시험 289](../research/results/rtm-autoresearch-289.json)

업무별 스키마에서 필드를 선택하는 연구 후보는 서로 다른 업무를 묻는 새 다국어 대화에서 반환할 수 있는 답 12/12건을 맞혔습니다. 공통 필드 목록의 비교군은 10/12건이었습니다. 두 방법 모두 스페인어 대화 한 건에서 철회한 날짜를 반환해 미확정 요청 보류 기준을 충족하지 못했습니다. [새 복수 업무 시험 319](../research/results/rtm-autoresearch-319.json)

후속 후보는 필드마다 현재 유효 여부와 그 값을 확인한 사용자 발언을 검사합니다. API 통합 전 시험에서 처음 보는 업무 스키마 네 개를 명시한 네 언어 대화의 답변 가능 사례 12/12건을 맞혔고 미확정 요청 4/4건을 보류했습니다. 기존 값의 노출은 0건이고 p95는 19.14초였습니다. [철회 오류 재현과 수정](../research/results/rtm-autoresearch-323.json) · [신규 업무 스키마 평가](../research/results/rtm-autoresearch-325.json)

### 업무 필드 요약 API

로컬 대화를 구성한 서버에 `--chat-workflow-manifest`를 지정하면 읽기 토큰으로 `POST /v2/chat/workflow-summary`를 호출할 수 있습니다. 업무 계약은 서버 운영자가 등록합니다. 각 필드는 `text`, `date`, `time` 형식 중 하나와 의미 설명을 가집니다. 날짜는 `YYYY-MM-DD`, 시간은 `HH:MM` 형식의 실제 사용자 원문을 확인합니다. 예를 들어 아래 업무 계약을 `workflow.json`에 저장합니다.

```json
{"schema":"rtm/workflow-summary/1","types":{"maintenance":{"return time":{"format":"time","description":"Clock time the repaired item is returned."}}}}
```

요청의 `contract_sha256`에는 원본 파일 SHA-256을 넣습니다. `records`의 ID와 유형은 호출자가 업무 시스템에서 확인해 넣습니다. 첫 사용자 메시지에 모든 기록 ID가 있어야 하며 `language`는 `en`, `es`, `ja`, `ko` 중 하나입니다.

```json
{
  "contract_sha256": "<workflow.json SHA-256>",
  "language": "ko",
  "records": {"FIX-17": "maintenance"},
  "messages": [
    {"role":"user","content":"수리 FIX-17 반환은 14:00입니다."},
    {"role":"assistant","content":"기록했습니다."},
    {"role":"user","content":"FIX-17 반환 시각을 17:20으로 정정합니다."},
    {"role":"assistant","content":"정정을 기록했습니다."},
    {"role":"user","content":"FIX-17의 확정 반환 시각을 알려 주세요."}
  ]
}
```

대화의 마지막 메시지는 요청이므로 인용 출처가 될 수 없습니다. 새 값 확인과 질문을 한 문장으로 받을 경우 그 전에 별도 사용자 발언에 확정 값을 남긴 뒤 호출합니다. 성공 응답에는 `status: "completed"`, `fields`, `contract_sha256`, 로컬 모델 이름과 다이제스트가 들어 있습니다. `fields`는 기록 ID 및 필드 이름 아래 `value`와 1부터 시작하는 사용자 `turn`을 제공합니다. 한 필드라도 확인할 수 없으면 전체 응답은 `status: "abstained"`와 `fields: null`로 반환합니다. 계약 해시가 달라지면 409, 추론 슬롯이 사용 중이거나 로컬 모델이 연결되지 않으면 503이 반환됩니다.

원문 대조는 날짜의 정정, 발언의 주체, 기록 ID와 값 형식을 점검하는 데 사용합니다. 같은 원문 발언에 여러 업무가 있거나 상충 문장이 있는 경우의 의미 판정에는 모델이 관여합니다. 운영자는 업무 시스템의 확정값이 필요한 호출에서 인용과 원본 기록을 대조할 수 있습니다. [업무 필드 API의 구현](../rtm_service/workflow_summary.py)

실제 HTTP의 선별시험은 12/12건 정답, 미확정 보류 4/4건, p95 24.39초였습니다. 그 뒤 새 업무 계약 네 개에 대한 보류 시험은 11/12건 정답, 미확정 보류 4/4건, p95 24.43초였습니다. 한국어의 명시적 정정 취소와 원래 값 복원 사례 한 건은 답을 반환하지 않고 보류했습니다. 두 시험 모두 철회·무관 값 노출은 0건이었고, 추론 서버 중단 중 도구 예측 및 재기동 뒤 원장과 결과 보존을 확인했습니다. [HTTP 선별 329](../research/results/rtm-autoresearch-329.json) · [새 업무 HTTP 시험 335](../research/results/rtm-autoresearch-335.json)

초기 제품 지시는 미확정 복원의 일본어·한국어 대조에서 철회된 값을 반환했습니다. 문구만 바꾼 후보에서는 네 언어 모두 같은 오류가 발생했습니다. 제품에는 한 사용자 발언이 한 업무 기록에 연결되고 명시적인 철회와 승인 대기를 함께 표현할 때, 해당 기록의 철회 발언 이전 값을 인용하지 못하도록 검사하는 경로를 추가했습니다. 이후 발언에서 확정된 값은 새 출처에서 확인합니다. 개정한 HTTP는 확정값 12/12건, 미확정 보류 8/8건, 노출 0건, p95 18.86초로 통과했습니다. 여러 업무가 한 발언에 섞인 경우에는 문장 의미를 모델이 판단합니다. [초기 제품 지시 대조 339](../research/results/rtm-autoresearch-339.json) · [제품 검증 340](../research/results/rtm-autoresearch-340.json)

### 업무에서 조건부 도구 입력으로 연결

같은 업무 계약에 `tool_routes`를 추가하면 실행기 토큰으로 `POST /v2/chat/workflow-argument`를 사용할 수 있습니다. 요청 본문은 업무 필드 요약의 본문과 같으며, 질문에서 대상 기록 ID를 하나 명시합니다. 실행기는 업무 시스템에서 확인한 기록 유형을 보냅니다. 단일 정수 매핑은 등록한 업무 유형의 텍스트 필드 한 개를 정책 버전에 묶인 스코프에 연결합니다. 도구 스코프는 `--versioned-execution-scope`에도 지정합니다.

```json
{
  "schema": "rtm/workflow-summary/1",
  "types": {
    "archive validation": {
      "approval copies": {"format": "text", "description": "Number of approval copies to validate."}
    }
  },
  "tool_routes": {
    "archive validation": {"scope": "archive-preview", "field": "approval copies"}
  }
}
```

응답의 `status`가 `bound`이면 `record`, `scope`, `field`, `schema_sha256`, `argument`와 `contract_sha256`을 받습니다. `argument`의 `value`와 `turn`은 최신 사용자 발언에서 확인한 음이 아닌 정수와 그 출처입니다. 모델은 질문이 등록된 필드에 해당하고 해당 수량이 확인됐는지 판정합니다. 귀속이 모호하거나 관련 없는 질문이면 `status: "abstained"`와 `argument: null`을 반환합니다. 실행기는 확정 초안을 등록된 도구 입력 형식으로 변환한 뒤 공급자의 최신 스냅샷을 읽고 조건부 예측과 호출을 시작합니다. 이 HTTP 응답은 도구 호출 전 초안입니다. [실행 계약](#도구-정책-버전으로-실행을-제한하는-예측)

새 업무 계약 두 개와 OpenAPI·MCP의 Mac HTTP 시험에서 네 언어의 요청 36건을 확인했습니다. 확정 입력 16건은 스코프·수량·출처가 일치했고 실제 도구 결과와 예측을 대조했습니다. 보류 20건은 공급자 호출이 0건이었습니다. [제품 시험 426](../research/results/rtm-autoresearch-426.json)

부호나 소수점, 자릿수 구분자가 붙은 표현에서 정수의 일부를 잘라 초안으로 사용하지 않도록 확인합니다. 혼합 표기 16건을 보류하고 정상 정수 8건을 유지했습니다. 수정 뒤 다국어 HTTP 36건의 응답과 호출 여부도 모두 재현했습니다. [유니코드 경계 429](../research-history/workflow-numeric-boundary-autoresearch.md) · [제품 재검증](../research/results/rtm-autoresearch-426-unicode-replay.json)

중첩된 요청을 받는 공급자에는 `scope`, `schema_sha256`, `payload`, `bindings`로 구성된 매핑을 등록할 수 있습니다. `schema_sha256`에는 해당 스코프의 등록 해시를 넣습니다. 스키마가 바뀌면 새 선언과 템플릿을 검토하고 해시를 갱신해야 서비스가 시작됩니다.

```json
{
  "scope": "archive-preview",
  "schema_sha256": "<registered sha256>",
  "payload": {"review": {"quota": {"value": null}, "lane": {"value": null}}, "mode": "preview"},
  "bindings": {
    "approval copies": {"type": "integer", "path": ["review", "quota", "value"]},
    "transfer lane": {"type": "enum", "path": ["review", "lane", "value"], "values": ["amber", "slate"]}
  }
}
```

각 경로는 서로 다른 `null` 자리표시자를 가리킵니다. 배열 위치는 `"0"`처럼 문자열로 지정합니다. 매핑 하나에 부호 없는 정수 필드 하나와 소문자 토큰 선택 필드 하나를 등록할 수 있습니다. 대상의 최신 명시 사용자 발언에는 등록된 입력값이 모두 있어야 합니다. 전체 초안이 공급자 선언에 적합하고 모델이 용도와 최신 값을 확인하면, `bound` 응답의 `arguments`에 필드별 값과 출처가, `forecast`에 완성된 요청이 들어갑니다. 실행기는 반환된 `scope`와 `forecast`를 조건부 실행에 전달합니다. [스키마 고정 요청 연구](../research-history/schema-pinned-workflow-payload-autoresearch.md)

선택값은 따옴표 또는 공백으로 구분해 입력할 수 있습니다. 한일 문자권 조사가 붙는 표기도 지원합니다. 토큰에 숫자, 보이지 않는 문자, 결합 기호나 연결 기호가 붙으면 전체 입력을 보류합니다. [토큰 경계 검증](../research-history/workflow-payload-enum-boundaries-autoresearch.md)

Mac의 네 언어 시험에서는 중첩 초안 16개를 실제 OpenAPI·MCP에 전달해 예측과 결과를 대조했고, 보류 24건은 공급자 호출을 내지 않았습니다. GB10은 확정 초안 16개를 재생했고, 호출 직전 정책 변경을 두 차례 차단했습니다. 새 정책에서 근거가 없을 때는 예측을 보류했고, 각 공급자에서 세 번씩 개입한 뒤 바뀐 실제 결과를 맞혔습니다. [다국어와 GB10 검증](../research-history/schema-pinned-workflow-payload-autoresearch.md)

후속 평가에서는 지역의 할당량과 요청의 선택값이 함께 도구 결과에 영향을 주도록 했습니다. RTM은 초기 관측의 모순에서 등록된 할당량 계측을 선택했습니다. 실제 개입 15건을 거쳐 네 언어에서 확인한 새 요청 24건의 결과를 맞혔으며, 독립 재확인과 정정으로 24개 예측 확률을 복원했습니다. 같은 근거와 제한된 정책 문법을 사용한 규칙 대조도 24건을 맞혔습니다. [지역 할당량과 선택값 검증](../research-history/workflow-regional-policy-autoresearch.md)

GB10에서는 같은 초안으로 공급자의 제한 대상이 바뀌는 상황을 시험했습니다. 호출 직전 정책 충돌 두 건을 차단했고, 새 정책의 근거를 수집한 뒤 바뀐 결과 20건과 기존 결과 4건을 맞혔습니다. 제품을 강제 종료해도 24개 예측과 원장 리비전을 정확히 복원했습니다. [정책 변경과 원장 감사](../research-history/workflow-regional-policy-autoresearch.md#r437-gb10에서-같은-대화-초안으로-조건-변경과-장애-복구)

GB10에서 같은 초안 16건을 공급자에 재생했습니다. 기존 격자에서 보류한 MCP 경계 네 건은 승인된 입력점에 대한 실제 개입을 수행한 뒤 모두 맞혔습니다. 두 공급자의 정책이 예측 이후 바뀐 경우에는 이전 시도를 차단하고 재학습한 뒤 반전된 결과를 맞혔습니다. [조건부 호출과 새 원인 확인 427](../research/results/rtm-autoresearch-427.json)

업무 입력 경로를 켠 상태에서 공개 다국어 독해 32건의 선택지는 직접 Gemma와 모두 일치했고, 정답은 29건이었습니다. 일반 대화 중 두 공급자의 호출과 원장 변경은 0건이었으며, 대화 백엔드 연결을 시험용으로 끊어도 두 도구의 예측이 유지됐습니다. [공개 다국어 독해와 격리 428](../research/results/rtm-autoresearch-428.json)

세 역할 OpenAPI·MCP 스코프의 실제 실행 근거를 먼저 확보하고 Gemma를 준비한 Mac 시험에서도 같은 공개 독해 32건의 선택이 직접 Gemma와 모두 일치했습니다. 정답은 29건이고 대화 p95는 6.71초였습니다. 일반 대화로 생긴 실행이나 원장 변경은 0건이었고, 대화 중계기가 503을 반환하는 동안에도 두 스코프의 세 역할 예측 24건을 유지했습니다. Gemma를 먼저 준비한 상태에서 계측 계획 요청이 60초 제한을 넘긴 시도는 별도로 기록했습니다. [세 역할과 일반 대화의 격리](../research-history/physical-policy-instance-autoresearch.md#r632-결과)

재현에는 256의 고정 모델과 다이제스트, Qwen 체크포인트, 학습한 기억 가중치를 사용합니다. Belebele 원본의 `data/` 폴더에서 `eng_Latn.jsonl`, `spa_Latn.jsonl`, `jpn_Jpan.jsonl`, `kor_Hang.jsonl`을 받으면 평가기가 해시를 확인합니다. [고정 리비전의 Belebele 데이터](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data) · [고정 모델과 다이제스트](../research/results/rtm-autoresearch-256.json)

```sh
export PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime"
python research/evaluations/rtm_grounded_conversations.py --prepared \
  --dataset "$belebele_directory" --checkpoint "$rtm_checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_conversation_revisions.py \
  --checkpoint "$rtm_checkpoint" --weights research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_verified_summary_holdout.py \
  --dataset "$belebele_directory" --checkpoint "$rtm_checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors
```

## 복구와 운영 기준

SQLite 트랜잭션이 증거와 표시 리비전을 함께 커밋합니다. WAL 결함 수정이 적용된 것으로 확인되는 SQLite에서는 WAL을 사용하며, 다른 버전은 롤백 저널과 전체 동기화 모드를 사용합니다. 기존 선언·승인 입력·모델 가중치의 결합이 바뀌면 같은 저널로 시작할 수 없습니다. 선언 변경은 별도 데이터 경로에서 시험하고, 롤백할 때 기존 선언과 저널을 함께 사용합니다. [SQLite WAL 결함과 수정 버전](https://sqlite.org/wal.html#the_wal_reset_bug)

스키마 서비스는 최초 배치에서 동결 Qwen으로 중립 조건의 이진 판독값 두 개를 계산합니다. 이후에도 체크포인트의 해시를 검증하고 모델을 로드합니다. 내부 캐시의 무결성과 백본·어댑터·판독 코드·실행환경의 서명이 모두 일치하면 그 두 값을 재사용합니다. 증거와 가설 상태는 저널에서 재생하고, 판독 캐시에 문제가 있으면 Qwen 순전파로 다시 계산합니다. [판독 준비 코드](../rtm_model/qwen.py)

```sh
python -m rtm_service backup --db "$rtm_schema_ledger" --output "$rtm_backup"
python -m rtm_service audit-schema \
  --db "$rtm_backup" \
  --checkpoint "$rtm_checkpoint" \
  --schema-manifest "$rtm_schema_manifest" \
  --memory-weights research/models/rtm-persistent-sparse.safetensors
```

복원은 감사에 통과한 백업을 새 SQLite 경로에 열어 수행합니다. 감사는 원시 증거를 처음부터 재생하여 최종 상태와 비교합니다. 이 경로의 읽기·쓰기 토큰은 하나의 조직 신뢰 경계에 속합니다. 독립 고객이나 조직을 개별적으로 격리해야 하는 배포에서는 스코프와 저널을 별도 서비스 인스턴스로 분리합니다.

복구 대상으로 지정한 백업이 필요한 리비전에 도달했는지 확인하려면 `serve`에 `--minimum-scope-revisions "$rtm_minimum_revisions"`를 추가합니다. JSON 파일에는 스키마 매니페스트의 모든 스코프를 한 번씩 기재하고, 신뢰하는 최신 원장에서 확인한 최소 리비전을 값으로 사용합니다. 예를 들어 `{"openapi": 8, "mcp": 7}`은 두 스코프 각각의 하한입니다. 서비스는 기존 원장의 바인딩과 사건 기록을 감사하고 각 하한을 확인한 뒤 HTTP를 시작합니다. 원장을 복원한 서비스에서 새 사건을 기록하면 같은 하한을 사용해 다시 시작할 수 있습니다. 이 파일은 복구하는 백업과 독립적으로 최신 리비전을 확인한 뒤 준비합니다. [이전·손상 백업 차단 결과 306](../research/results/rtm-autoresearch-306.json)

같은 리비전에서 갈라진 백업을 구별하려면 `audit-schema --with-prefixes`에서 내보낸 이력 해시를 신뢰 경로로 전달해 같은 시작 옵션에 사용합니다. GB10에서 두 원장의 리비전과 마지막 사건 해시를 같게 둔 실제 복구 시험을 수행했습니다. 새 기동 검사는 승인 시점 전 이력이 다른 원장을 HTTP 시작 전에 거부하고, 승인 이력을 보존한 정상 후속 원장을 다시 열었습니다. [복구 명령](rtm-service.md#백업과-복구) · [이력 분기 시험 417](../research/results/rtm-autoresearch-417.json)

GB10과 Mac의 Linux ARM64 배포 이미지에서 분기 원장이 기동 전에 차단됐고, 정상 원장의 리비전과 복구 확률이 두 환경에서 일치했습니다. 추가 사건 256개가 있는 GB10 원장에서 이력 검사를 포함한 감사 중앙값은 약 1.75∼1.82초였습니다. [두 장비 재현](../research/results/rtm-autoresearch-417-cross-host.json) · [감사 시간 418](../research/results/rtm-autoresearch-418.json)

## 현재 증거

| 검증 | 결과 |
| --- | --- |
| 실제 공개 CI 시간 예측 | 이전 6건에 신규 11건을 합쳐 **17개 작업과 고유 커밋 12개**로 표본 기준을 통과했습니다. 작업별 MAE는 RTM 33.25초, 직접 계산 33.26초, 최근 평균 88.79초였습니다. 커밋 균등 가중에서도 채택 기준을 통과했습니다. [225](../research/results/rtm-autoresearch-225.json) |
| 후속 공개 CI 보류 구간 | 같은 공개 워크플로의 새 작업 9건과 고유 커밋 5개에서 RTM 38.88초, 직접 계산 38.90초, 최근 평균 84.61초였습니다. 누적 **26개 작업과 고유 커밋 17개**에서 각각 35.20초, 35.21초, 87.35초였습니다. 구간별·커밋 균등 가중 기준을 통과했습니다. [238 결과](../research/results/rtm-autoresearch-238.json) · [수집 기록](../research/results/rtm-autoresearch-238-evidence.json) |
| 별도 후속 공개 CI 구간 | GB10에서 새 작업 42건과 고유 커밋 29개를 재생했습니다. 평균절대오차는 RTM 39.97초, 같은 관계의 직접 계산 39.98초, 최근 기록 평균 98.19초였습니다. 모두 예측했고 작업·커밋 가중 기준을 통과했습니다. 직접 계산 대비 작업 평균 차이는 약 0.01초였습니다. [291 결과](../research/results/rtm-autoresearch-291.json) · [수집 기록](../research/results/rtm-autoresearch-291-evidence.json) |
| 종료 전에 등록한 공개 CI 예측 | 실제 작업이 끝나기 4분 33초 전에 예측 해시를 GitHub에 등록했습니다. 전체 작업은 503초가 걸렸고 RTM 563.993초, 직접 계산 564.023초, 최근 기록 평균 595.500초를 예측했습니다. 별도 전향 절차 검증 한 건입니다. [419 결과](../research/results/rtm-autoresearch-419.json) |
| 추가 공개 CI 구간과 최근 오차 보정 | 고유 커밋 71개의 새 작업 99건에서 평균절대오차는 RTM 36.849초, 직접 계산 36.856초, 기존 최근 기록 평균 103.753초였습니다. 최근 완료 12개 커밋으로 RTM의 예측 오차를 보정한 후보는 39.875초로 채택 기준에 미달했습니다. [후속 공개 재생 420](../research/results/rtm-autoresearch-420.json) · [시점별 보정 421](../research/results/rtm-autoresearch-421.json) |
| 네이티브 서비스의 저장·복구 | 실제 CLI에서 로컬 요청 480건을 처리하며 같은 리비전의 쓰기 경쟁에서 한 건만 승인했습니다. 읽기 p95 8.47ms와 리비전 혼입 0건을 확인했고, 강제 종료·재시작·백업에서 승인된 상태를 복원했습니다. [226](../research/results/rtm-autoresearch-226.json) |
| HTTPS와 잘못된 선언의 롤백 | 테스트 CA를 검증한 TLS 1.3 연결에서 예측과 쓰기를 확인했습니다. 인증 없는 접근과 권한이 다른 쓰기를 거절했고 큰 요청은 413으로 제한했습니다. 호환되지 않는 선언으로 기동을 거부한 뒤 기존 리비전과 확률을 복원했습니다. [228](../research/results/rtm-autoresearch-228.json) |
| Linux ARM64의 부하와 잠금 후 복구 | 매 요청에서 새 연결을 열던 첫 시험은 도중에 연결이 끊겼습니다. 같은 이미지에서 요청률을 정하고 연결을 재사용한 재시험은 65초간 3,506건, p95 8.97ms, p99 15.88ms, 오류와 리비전 혼입 0건이었습니다. 잠금이 해제된 뒤 증거를 한 번만 커밋했고 강제 종료 후 승인된 상태를 85.94초에 복원했습니다. [실패 227](../research/results/rtm-autoresearch-227.json) · [재검증 229](../research/results/rtm-autoresearch-229.json) |
| 재기동 시간 개선 실험 | 호스트에 마운트한 가중치로 5분 부하를 마친 경우, 가중치를 Linux 볼륨에 배치한 경우, 스키마 준비 순전파만 남긴 경우 모두 강제 종료 후 90초 안에 서비스를 복구하지 못했습니다. [230](../research/results/rtm-autoresearch-230.json) · [231](../research/results/rtm-autoresearch-231.json) · [233](../research/results/rtm-autoresearch-233.json) |
| Linux ARM64의 중립 판독 재사용 | 체크포인트의 Linux 볼륨 적재에 50.66초, 최초 서비스 준비에 58.76초가 걸렸습니다. 승인된 증거를 기록하고 강제 종료한 뒤 42.97초 안에 두 범위의 예측과 리비전을 복원했습니다. [235](../research/results/rtm-autoresearch-235.json) |
| 최종 Linux 후보의 5분 부하 | OpenAPI·MCP 시험 도구에 연결된 두 범위에서 요청 16,223건을 처리했습니다. 평균 54.06건/초, p95 13.84ms, p99 18.97ms였으며 오류와 리비전 혼입은 0건이었습니다. 앱 프로세스 RSS는 부하 직전 6.49GiB, 종료 직후 5.52GiB였습니다. 저장소 잠금이 풀린 뒤 증거를 한 번만 커밋했고 강제 종료 뒤 51.29초에 기존 리비전과 예측을 복원했습니다. [236](../research/results/rtm-autoresearch-236.json) |
| 최종 후보의 HTTPS·캐시 손상 | TLS 1.3, 인증서 신뢰, 역할 분리 및 413 응답을 다시 확인했습니다. 호환되지 않는 선언을 되돌리는 데 21.93초가 걸렸습니다. 손상된 내부 판독값을 실제 Qwen으로 다시 계산해 15.18초에 기존 리비전과 예측을 정확히 복원했습니다. [237](../research/results/rtm-autoresearch-237.json) |
| 연결 과부하 뒤 복구 | 네이티브 CLI에서 연결 63개가 열린 상태로 들어온 새 쓰기에 세 번 모두 503을 반환했습니다. 연결을 해제하자 두 범위의 예측과 리비전이 매번 18ms 이내에 돌아왔고 같은 쓰기를 재전송해 한 번만 커밋했습니다. [239](../research/results/rtm-autoresearch-239.json) |
| 읽기 계측으로 초기 관측의 모순 해소 | 네이티브 CLI가 SQLite·OpenAPI 범위 8개에서 관련 계측을 모두 선택해 16번의 실제 개입을 수행했습니다. 미접촉 입력 136건의 Brier는 0.25에서 0.00544로 감소했습니다. 조사한 설정이 확인되지 않으면 보류했고, 정정과 강제 종료 후에 예측을 복원했습니다. [240](../research/results/rtm-autoresearch-240.json) |
| Linux의 계측과 복구 | 순위 재사용 후보는 같은 여덟 범위에서 결과를 재현했습니다. 63.52초에 강제 종료에서 복구했고, 같은 설명 목록의 새 계측 계획을 12.72ms에 발급했습니다. 승인 리비전·예측 및 별도 원장 감사를 확인했습니다. [시간 초과 241](../research/results/rtm-autoresearch-241.json) · [재검증 243](../research/results/rtm-autoresearch-243.json) |
| 병합 버전의 10분 부하 | Linux ARM64에서 요청 32,548건을 처리했습니다. 평균 54.24건/초, p95 7.63ms, p99 11.67ms였으며 오류와 리비전 혼입은 0건이었습니다. SQLite 쓰기 잠금 해제 뒤 증거가 한 번 승인됐고, 강제 종료 뒤 42.40초에 리비전·예측과 재전송 결과를 복원했습니다. 프로세스 RSS는 부하 전 6.38GiB, 부하 후 5.37GiB였습니다. [253](../research/results/rtm-autoresearch-253.json) |

확인된 배포 범위는 승인된 입력과 연결 재사용을 전제로 한 Linux ARM64 단일 노드입니다. 표에 기록한 RSS는 프로세스의 두 시점 측정값입니다. 고객 자료를 사용할 때 적용하는 절차는 [승인된 운영 자료의 수집과 채점](#승인된-운영-자료의-수집과-채점)에 기록했습니다.

시점 전환과 정정이 활성화된 Linux ARM64 서비스로 10분 동안 요청 32,549건을 처리했습니다. p95는 7.77ms, p99는 12.35ms였고 오류와 리비전 혼입이 0건이었습니다. 쓰기 잠금 해제와 강제 종료 뒤 확정 리비전, 읽기 상태, 정정 재전송을 복원했습니다. 이 시험은 시간 조건 기능을 도입한 릴리스 후보에 대해 시행했습니다. [Linux 재시험 270](../research/results/rtm-autoresearch-270.json)

실패 유형의 지속 변화도 추적하는 GB10 Linux ARM64 스코프에서 600초 동안 유형 조회와 이진 예측 32,541건을 처리했습니다. 확정 근거를 72회 정정하고 복원하는 동안 요청 오류와 스코프·리비전 불일치가 0건이었고, p95는 2.30ms, p99는 2.55ms였습니다. 강제 종료 뒤 3.93초에 예측과 원장 재전송을 복원했습니다. [R514 결과와 부하 범위](../research-history/typed-failure-memory-autoresearch.md#r514-실패-유형-전환의-장기-동시-부하와-복구)

현재 리비전을 확인하고 준비된 상태를 재사용하는 조회 경로를 두 장치의 교대 시험에서 검증했습니다. 활성 근거 16,384건인 기준·후보의 GB10 p95는 세 구간에서 각각 79.06∼79.19ms와 2.19∼2.62ms였습니다. 별도 쓰기 프로세스로 정정하는 동안 범위·리비전 불일치는 없었습니다. 변경한 빌드의 600초 재시험은 32,541건, p95 2.27ms, 오류 0건, 재시작 복구 3.71초였습니다. [R515 기준과 R516 교대 시험](../research-history/typed-failure-memory-autoresearch.md#r516-두-빌드에-요청을-교대로-보내는-조회-재시험)

별도 수집을 켠 Linux ARM64 후보는 3분 동안 일반 예측 8,648건을 처리하며 통제 비교 시도 177건과 SQLite 결과 176건을 기록했습니다. 일반 예측 p95 7.61ms, p99 10.63ms였으며 오류와 예상 밖 응답은 0건이었습니다. 일반 예측을 계속 제공하는 동안 수집 원장 잠금을 감지하고 재시도를 한 번 반영했습니다. 강제 종료 후 37.22초에 서비스를 복원했고 수집 파일과 기존 관계 원장이 모두 일치했습니다. [혼합 부하와 복구 278](../research/results/rtm-autoresearch-278.json)

GB10 단일 호스트에서 원장과 자격증명을 별도로 둔 두 서비스에 15분 혼합 부하를 걸었습니다. 일반 예측은 합계 43,044건, p95는 각각 3.12ms, 오류와 응답 불일치는 0건이었습니다. 수집 원장 잠금 뒤 확정 재시도를 확인했고 한 서비스가 강제 종료되는 동안 다른 서비스는 자체 예측을 계속 제공했습니다. 4.75초에 중단된 서비스의 예측과 수집 파일을 정확히 복원했습니다. 각 수집의 180초 구간 다섯 개가 모두 통과했고 교차 자격증명 거부와 두 관계 원장 감사를 확인했습니다. [격리와 복구 283](../research/results/rtm-autoresearch-283.json)

더 최근의 세 역할 Qwen 판독은 GB10 디스크 원장에서 15분간 조회 43,200건과 실제 서명 기록 3,600건을 처리했고, 불일치 없이 14.21초에 예측과 미확정 기록을 복원했습니다. 60초 단위의 최대 예약 응답 p95는 57.48ms, p99는 139.67ms였습니다. 후반 11개 스코프별 구간이 사전 지연 기준에 미달했습니다. Mac의 3분 교차 시험은 여섯 구간 모두 통과했습니다. [세 역할 장기 부하와 원장 복구](../research-history/physical-policy-instance-autoresearch.md#r631-결과)

커밋한 판독 상태와 검증한 출처 해석을 재사용한 빌드는 같은 GB10 15분 부하에서 조회 43,200건과 서명 기록 3,600건을 제시간에 완료했습니다. 불일치는 0건이고, 30개 스코프별 구간이 p95 40ms와 p99 80ms 기준을 모두 통과했습니다. 가장 높은 구간 p95는 33.84ms, p99는 79.08ms였습니다. 강제 종료 뒤 14.05초에 두 스코프의 예측과 미확정 서명 기록을 복원했습니다. Mac의 3분 부하와 다국어 대화·도구 예측의 장애 격리도 다시 통과했습니다. [후속 부하와 대화 회귀](../research-history/physical-policy-instance-autoresearch.md#r633-결과)

같은 빌드의 GB10 독립 재시험은 조회·기록·복구 기준을 충족했지만 지연은 30개 중 28개 구간에서 통과했습니다. 마지막 구간의 OpenAPI p99는 87.93ms, MCP p99는 82.52ms로 기준인 80ms를 넘었습니다. 가장 높은 구간 p95는 34.16ms였으며 강제 종료 후 14.45초에 복구했습니다. 이 부하에서 p99 기준을 반복해서 만족하는지 추가 개선과 검증이 필요합니다. [동일 조건 재시험](../research-history/physical-policy-instance-autoresearch.md#r634-결과)

GB10의 시험 프로세스에 SQLite 3.51.3을 적용해 기존 제품 코드가 `WAL`을 선택하도록 한 대조에서는 30개 구간 전체가 통과했습니다. 가장 높은 구간 p95는 30.84ms, p99는 60.46ms였습니다. 조회 43,200건과 서명 기록 3,600건에 불일치가 없었고 14.13초에 예측과 기록 상태를 복원했습니다. 별도 라이브러리와 동일 NVMe 볼륨을 사용한 기존 세 역할 경로의 15분 결과입니다. [수정 런타임의 지연·복구 비교](../research-history/physical-policy-instance-autoresearch.md#r638-결과)

동일한 도구 버전과 계측 조합에서 요청의 숫자 필드로 결과가 달라지는 시험을 Mac의 두 실제 전송에서 실행했습니다. 각 스코프는 기존 조건에서 24/24건, 새 조건에서 14/16건을 맞혔습니다. 반례가 기록되면 기존 조건의 24건까지 보류했고, 추가로 실행할 검사를 제안하지 못했습니다. 이 결과는 요청 조건별 관계 탐색이 필요한 배포 범위를 보여 줍니다. [요청 조건의 물리 시험](../research-history/physical-policy-instance-autoresearch.md#r635-결과)

후속 전향 평가에서는 적응 검사 후보가 승인 요청의 정수 필드로부터 두 공급자의 새 경계와 양쪽 관계를 실제 실행으로 찾았습니다. 각 공급자에서 서명된 검사 11건과 10건을 선택했고, 검사에 쓰지 않은 요청 89건을 모두 맞혔습니다. [미사용 조건의 전향 확인](../research-history/physical-policy-instance-autoresearch.md#r637-결과)

이를 제품의 리비전 고정 검사와 Qwen 판독에 연결했습니다. 승인된 정수 필드 한 개의 경계를 탐색한 Mac과 GB10의 OpenAPI·MCP에서 장치마다 미사용 활성 요청 90개를 모두 맞혔습니다. 경계를 뒷받침하는 근거를 철회하면 해당 스코프가 보류했고, 같은 승인 조건의 새 실제 실행과 강제 종료 뒤에 예측을 복원했습니다. [제품 조건 발견과 복구](../research-history/physical-policy-instance-autoresearch.md#r639-결과)

실행 문맥에서도 같은 제품 경로가 `facility.queueDepth < 5`와 `worker.bufferUse < 3`을 찾았습니다. 같은 시작 근거와 추가 도구 호출을 받은 고정 순서 대조는 공동 미사용 69건 중 12건을 맞히고 57건을 보류했습니다. 적응 검사는 각 장치에서 69건을 모두 맞혔습니다. 본문이 같아도 문맥을 바꾸면 서명된 영수증의 재사용을 공급자와 원장이 거부했습니다. [실행 문맥 경계와 동일 예산 비교](../research-history/physical-policy-instance-autoresearch.md#r643-결과)

새 스코프의 검사 우선순위를 적용하자 초기 검사 27건과 미사용 예측 69건은 재현됐고, 경계 근거 철회 후 실제 복구 검사는 Mac과 GB10에서 각각 10건에서 5건으로 줄었습니다. 두 스코프의 예측과 감사 상태를 강제 종료에서 복원했습니다. [실제 경계 재확인](../research-history/physical-policy-instance-autoresearch.md#r645-결과)

승인된 요청 본문과 실행 문맥의 비교 두 개가 결과를 바꾸는 경우도 확인했습니다. Mac과 GB10의 OpenAPI·MCP에서 각 장치의 미사용 요청 155건을 모두 맞혔고, 동일 호출 예산의 고정 순서 대조는 7건을 맞히고 148건을 보류했습니다. 두 조건의 독립 근거를 검증한 뒤 Qwen으로 판독했습니다. OpenAPI 근거 철회 중 MCP가 응답을 유지했고 재검사와 재시작으로 두 원장을 복원했습니다. [두 조건의 실제 개입과 복구](../research-history/compound-request-conditions-autoresearch.md#r651-결과)

복합 조건을 켠 GB10의 15분 WAL 부하에서 30개 구간이 모두 통과했습니다. 제시간에 끝난 조회 43,200건과 서명 기록 3,600건에서 불일치는 0건이었습니다. 최대 구간 p95는 38.35ms, p99는 58.62ms였습니다. 강제 종료 뒤 8.79초에 두 스코프를 복원했고 중단된 영수증은 한 번만 기록됐습니다. [복합 조건의 지속 부하](../research-history/compound-request-conditions-autoresearch.md#r652-결과)

조건 탐색을 켠 GB10의 15분 WAL 시험은 30개 구간 모두 통과했습니다. 조회 43,200건과 서명 기록 3,600건의 불일치가 0건이었고 가장 높은 구간 p99는 51.04ms였습니다. OpenAPI 정책 전환 후 새 경계를 확인하며 MCP 조회를 유지했고, 강제 종료에서 12.15초에 복구했습니다. [조건 판독의 지속 부하](../research-history/physical-policy-instance-autoresearch.md#r640-결과)

실행 문맥 탐색과 충돌을 먼저 가르는 복구 순서를 켠 GB10의 15분 WAL 시험에서도 30개 구간이 모두 통과했습니다. 조회 43,200건과 서명 기록 3,600건에 불일치가 없었고 가장 높은 구간 p95는 34.62ms, p99는 53.13ms였습니다. OpenAPI 문맥 경계가 바뀌는 동안 MCP 예측을 104회 유지했습니다. 강제 종료 후 11.18초에 두 스코프의 예측이 돌아왔고, 중단한 영수증은 한 번만 기록됐습니다. [실행 문맥의 부하·정책 전환·복구](../research-history/physical-policy-instance-autoresearch.md#r646-결과)

조건이 다른 두 요청을 네 언어로 물었을 때 16건의 현재 예측이 실행기의 확률 및 정책 버전, 리비전과 모두 일치했습니다. 과거와 종료된 버전에 대한 16건에서는 확률을 보류했습니다. 공개 독해 32문항의 답은 직접 호출한 동일 모델과 모두 일치했고 29문항을 맞혔습니다. 대화 장애 중 실행기의 예측 90건은 유지됐으며 공급자 자동 실행은 0건이었습니다. [다국어 예측과 대화 장애 격리](../research-history/physical-policy-instance-autoresearch.md#r641-결과)

본문과 계측을 고정하고 승인 문맥만 바꾼 후속 검증에서도 네 언어의 현재 예측 16건이 실행기와 모두 일치했습니다. 같은 공개 독해 32건은 직접 응답과 모두 일치했고 29건을 맞혔습니다. 원장 변경과 공급자 실행은 없었습니다. 대화 경로를 끊었을 때 실행기의 예측 137건을 계속 제공했습니다. [실행 문맥별 다국어 응답](../research-history/physical-policy-instance-autoresearch.md#r647-결과)

새 OpenAPI·MCP 파서 구현 네 가지의 보류 실행 512건에서 학습형 Qwen의 Brier는 0.19340, 같은 과거 관측을 사용한 경험 빈도는 0.19367이었습니다. 두 방식 차이의 95% 구간은 0을 포함했고, 이진 프레임에서는 같은 허용 구조의 직접 계산 대비 오차가 허용 한도를 넘었습니다. 학습형은 사전 채택 기준에 미달했습니다. [동일 근거의 새 도구 비교](../research-history/held-parser-memory-autoresearch.md#r648-결과)

다음 새 도구 네 가지의 1,024건에서는 Mac CPU와 GB10 CUDA에서 학습형 관계 판독 Brier 0.19281을 재현했습니다. 같은 구조의 직접 계산 0.19865 및 같은 과거 관측의 경험 빈도 0.19700 대비 전체 개선의 95% 구간 하한은 양수였습니다. 미학습 정책 구조 512건에서 두 대조보다 오차가 높아 운영 채택을 보류했습니다. [전향 비교와 구조별 기준](../research-history/held-parser-memory-autoresearch.md#r655-결과) · [장치별 채점](../research/results/rtm-autoresearch-655-query-memory-retest.json)

기존 서명을 재생한 후속 시험에서 관계 구조 집합을 보존해 갱신한 후보는 두 기록의 미학습 구조에서 직접 대조보다 기대 Brier를 낮췄습니다. 경험 빈도 대비 전체 개선 평균 0.00218은 선별 기준 0.003에 미달했습니다. 이전 도구 결과로 세 판독을 조합한 후보는 각각의 전체 개선 기준을 충족했고, R655의 미학습 구조에서 오차가 늘었습니다. [구조 집합 갱신과 판독 조합](../research-history/held-parser-memory-autoresearch.md#r658-결과)

과거 학습 경험을 총 1,152개 관계 배열로 늘린 후보도 미학습 구조의 선별 기준에 미달했습니다. 평가기의 참조 조건에서 실제 버전 변화 유형을 두 판독에 제공하면 R655 미학습 구조의 학습형 기대 Brier가 경험 빈도보다 0.00991 낮았습니다. 실제 제품 경로에서 해당 변화 유형을 증거로 구분하는 효용은 별도로 검증해야 합니다. [확장된 학습 경험과 진단](../research-history/held-parser-memory-autoresearch.md#r662-결과)

후속 통제 실행에서 Mac과 GB10 각각 2,176건의 서명된 파서 결과를 얻었습니다. 변경 전후의 같은 인스턴스를 대조하자 학습형과 경험 빈도 모두 16/16 스코프에서 구조군과 변화 유형에 사후확률 0.85 이상을 두었고 미학습 스코프도 8/8이었습니다. 두 장치의 서명 기록이 일치했습니다. 보류한 새로운 도구 요청의 예측 우위는 별도의 채택 기준으로 검증합니다. [변경 전후 서명 시험](../research-history/held-parser-memory-autoresearch.md#r664-결과)

새 도구 네 가지의 보류 요청 1,024건에 적용한 결합 관계 기억은 Mac CPU와 GB10 CUDA에서 사전 예측 효용 기준을 통과했습니다. GB10에서 Brier는 0.15400이었으며, 같은 변경 전후 근거를 받은 직접 대조 0.16854와 경험 빈도 0.15867보다 낮았습니다. 미학습 구조에서도 두 대조보다 나았고, 각 장치에서 정정 후 확률과 모델 관계 배열 128건을 복원했습니다. [전향 예측 시험](../research-history/held-parser-memory-autoresearch.md#r665-결과)

제품에는 승인한 스코프의 원장 리비전에서 서명된 전후 증거를 읽는 비교 경로를 연결했습니다. Mac과 GB10에서 새 비교 API가 앞선 연구 판독을 재현했고, 같은 정책의 근거를 교체하거나 강제 종료한 뒤 백업을 복원해도 같은 예측을 반환했습니다. [제품 판독과 복구 결과](../research-history/held-parser-memory-autoresearch.md#r666-제품-판독과-복구-결과)

접두사 재사용을 선택한 GB10의 15분 혼합 부하에서는 일반 예측 43,200건과 Qwen 비교 1,800건을 누락과 불일치 없이 완료했습니다. 스코프별 5분 구간마다 일반 예측의 지연 기준을 통과했습니다. 최대 구간 p95와 p99는 일반 예측 4.61ms와 5.24ms, Qwen 비교 232.66ms와 244.22ms였습니다. 강제 종료 뒤 원본과 백업에서 두 경로의 응답과 두 스코프의 리비전 13을 복원했습니다. [GB10 혼합 부하와 복구](../research-history/held-parser-memory-autoresearch.md#r668-혼합-부하-결과)

GB10 제품 API에 별도로 등록한 OpenAPI·MCP 스코프 16개의 보류 요청 1,024건에서는 학습형 Brier 0.15242, 같은 구조의 직접 계산 0.17037, 같은 기록의 경험 빈도 0.15910이었습니다. 새 네임스페이스 두 개와 파서 네 개에서 모두 두 직접 대조보다 오차가 낮았고, 보류는 0건이었습니다. 변경 전후 실제 서명과 예측 확률을 먼저 봉인하고 나서 보류 결과를 실행했습니다. 승인한 네 프로필을 사용하는 비교 API가 사전 효용 기준을 충족했습니다. [독립 제품 효용 검증](../research-history/held-parser-memory-autoresearch.md#r669-결과)

동일 제품 코드로 GB10 ARM64의 고정 배포 이미지를 만들어 비루트 계정에서 서명 근거와 백업 복구를 확인했습니다. GB10에서는 최초 관측에 없던 두 조건의 조합을 실제 개입으로 확인해 미사용 예측 155건을 재현했습니다. Mac에서는 네 언어 공개 독해 32건의 직접 응답 일치와, 대화 장애 중 도구 예측 137건의 유지를 재현했습니다. 이 결과로 승인 스키마를 운영하는 단일 노드 배포 후보의 공개·통제 검증을 완료했습니다. [배포 이미지와 기존 경로 회귀](../research-history/held-parser-memory-autoresearch.md#r670-배포-이미지와-기존-경로-회귀)

## 재현

[고정 체크포인트와 로컬 전송 시험 의존성](schema-discovery.md#재현)을 준비한 뒤 저장소 루트에서 실행합니다. Linux ARM64 시험은 Docker에서 전용 읽기 전용 모델 볼륨과 별도의 임시 증거 볼륨을 만듭니다.

```sh
docker build --tag rtm:commercial-validation -f deploy/rtm/Dockerfile .
export PYTHONPATH="$PWD:$PWD/tests"
python research/evaluations/rtm_schema_staged_checkpoint.py --durable-cache \
  --image rtm:commercial-validation --checkpoint "$rtm_checkpoint"
python research/evaluations/rtm_schema_container_soak.py --ten-minute --durable-cache --staged --paced --extended \
  --image rtm:commercial-validation --checkpoint "$rtm_checkpoint"
python research/evaluations/rtm_schema_release_tls.py --challenge-calibration \
  --checkpoint "$rtm_checkpoint" --weights research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_schema_overload.py \
  --checkpoint "$rtm_checkpoint" --weights research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_schema_instrument_acquisition.py --require-ranking-reuse \
  --image rtm:commercial-validation --checkpoint "$rtm_checkpoint"
python research/evaluations/rtm_ci_readiness.py --followup \
  --checkpoint "$rtm_checkpoint" --evidence research/results/rtm-autoresearch-238-evidence.json
```

동일한 Linux ARM64 방식으로 비교 수집과 정상 예측이 섞인 운영을 재현할 수 있습니다. `rtm_release_commit`은 빌드한 릴리스의 전체 커밋을 지정합니다.

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" \
  python research/evaluations/rtm_shadow_linux.py --run 278 \
  --image rtm:commercial-validation --checkpoint "$rtm_checkpoint" --release "$rtm_release_commit"
```

## 승인된 운영 자료의 수집과 채점

승인된 현장 자료를 확보한 배포에서 사용할 절차를 보존합니다. 이번 연구의 배포 후보는 문서 첫머리에서 정한 공개·통제 평가로 판정합니다.

### 서비스에서 비교 예측 수집

인증된 영속 스키마 서비스에 `--shadow-config`를 주면 승인 범위의 두 예측과 사후 결과를 별도 SQLite 원장에 보관합니다. 설정의 `database`, `key_file`, `prediction_token_file`, `outcome_token_file`은 설정 파일 기준 경로입니다. `key_file`은 32바이트 가명화 키를 읽습니다. 예측 비교와 실제 결과 제출에는 기존 일반 예측·개입 자격과 서로 다른 토큰을 사용합니다.

설정의 `capture` 객체에는 64자리 16진수 수집 ID인 `capture`, 전체 Git 커밋인 `release_commit`, `source_kind`, 운영에서 고정한 대조군의 `reference_sha256`, 등록된 `scopes`, `timeout_ms`를 둡니다. 승인된 고객 섀도 수집의 출처 값은 `customer-shadow`입니다. 인증된 요청의 예측과 결과는 다음 두 경로로 나눕니다.

| 경로 | 요청 필드 |
| --- | --- |
| `POST /v2/schema-memories/{scope}/shadow-forecast` | `event`는 요청별 64자리 불투명 16진수 ID, `reference_sha256`은 등록된 대조군 해시, `reference_ppm`은 결과 확인 전에 같은 입력으로 산출한 대조 확률의 백만분율 정수, `forecast`는 기존 예측 요청 객체 |
| `POST /v2/schema-memories/{scope}/shadow-outcome` | 같은 `event`, 실제 확인 시각 `outcome_at`, 실제 결과 `outcome` 0 또는 1 |

관측기는 서비스와 동기화된 시계에서 확인 시각을 UTC로 기록합니다. 결과 시각이 확정된 예측보다 늦고 제출을 받은 시각을 넘지 않아야 합니다. 같은 요청을 재전송하면 원장에 있는 응답을 돌려줍니다. 기한까지 완료되지 않은 예약은 오류로 집계합니다. 수집 원장은 원본 입력과 도구 출력 본문을 저장하지 않으며 두 경로로 관계 기억을 학습시키거나 도구를 호출하지 않습니다.

```sh
python -m rtm_service export-shadow --db "$shadow_database" \
  --output "$paired_field_trace" > "$capture_manifest"
```

실행 중인 예약이 정리된 후 새 출력 파일로 내보냅니다. 표본과 결과 수, 출처, 후보·대조군의 버전, 내보낸 자료의 해시는 표준 출력의 메타데이터에 남습니다. [실제 Qwen과 SQLite 수집 시험 273](../research/results/rtm-autoresearch-273.json)

### 학습형과 구조 판독을 함께 수집

학습 가설을 등록한 범위에서 `capture.comparison`을 `hypothesis-vs-structural/1`로 설정하면 동일한 원장 리비전에서 두 판독을 실행합니다. 이 모드의 `shadow-forecast`는 `event`와 `forecast`를 받습니다. `reference_sha256`은 운영자가 승인한 구조 판독 구성의 식별자로 설정에만 넣습니다. 서비스는 두 판독을 원자적으로 확정한 뒤 같은 방식으로 사후 결과를 받습니다. 새 비교 방식에는 별도 캡처 ID와 데이터베이스 파일을 사용합니다.

내보낸 `rtm/paired-field-traces/2`의 머리글에는 `comparison`이 있고, 각 행의 `pair`에는 `revision`, `candidate_status`, `reference_status`가 있습니다. 후보의 `tentative`와 `certified`를 따로 집계합니다. 두 판독 중 보류하거나 오류가 난 쪽의 확률은 `null`이며, 결과를 확인한 사례의 Brier 점수에는 0.5를 적용합니다. 이 비교를 승인하려면 수집 대상 목록 머리글과 신뢰 설정의 `deployment`에 같은 `comparison`을 넣고, `rtm/field-approval/2`로 대상 목록까지 함께 서명합니다. [비교 평가 사전 등록](../research-history/prospective-hypothesis-shadow-autoresearch.md)

`structural-with-hypothesis-on-abstention/1` 비교에서는 구조 판독이 확률을 제공하면 같은 확률을 후보에도 기록하고 `candidate_status`를 `structural`로 표시합니다. 구조 판독이 보류한 경우에만 근거가 있는 학습형 후보를 사용합니다. 이 비교 역시 새 캡처로 등록하고 같은 서명 절차를 거칩니다. [보류 보완 사전 등록](../research-history/structural-hypothesis-fallback-autoresearch.md)

### 도구 정책 버전으로 실행을 제한하는 예측

운영자가 서비스 실행 시 `--versioned-execution-scope <scope>`를 지정하면 실행기 권한으로 해당 범위의 `POST /v2/schema-memories/{scope}/versioned-forecast`를 호출할 수 있습니다. 요청은 64자리 16진수 시도 ID `attempt`, 도구의 불투명한 `policy_version`, 계측값을 포함한 `forecast` 객체로 구성됩니다. 응답은 시도 ID, 도구 정책 버전, RTM 원장 리비전과 판독을 연결합니다.

새 스코프에 `bind_policy_version`을 활성화하면 조건부 실행과 함께 예측에 사용한 근거도 공급자 버전에 묶입니다. 새 정책을 이미 쓰고 있는 도구에는 이전 정책에서 얻은 관계 확률을 전달하지 않습니다. 권한이 있는 실행기가 확인한 정책 버전을 등록하고 실제 도구 결과로 현재 스코프의 관계를 갱신합니다. 기존 스코프에 이 설정을 적용하려면 새로운 스코프 이름으로 등록하거나 새 원장을 생성합니다. [정책 버전과 근거 등록](schema-discovery.md#공급자-정책-버전에-증거-연결)

GB10에서는 기존 경로가 정책 변경을 먼저 적용한 뒤 두 도구에서 총 8건 중 4건을 틀렸습니다. 근거를 버전에 묶은 서비스는 새 버전의 학습이 시작되기 전 24건을 모두 보류했습니다. 세 시점에서 관계를 학습한 뒤 미사용 요청 36건 중 35건을 맞히고 구분할 수 없는 경계 한 건을 보류했습니다. 두 도구의 근거 정정과 복원, 강제 종료 뒤 예측과 원장 재생도 확인했습니다. [최초 오류 재현](../research/results/rtm-autoresearch-398.json) · [제품 검증](../research/results/rtm-autoresearch-400.json)

GB10 ARM64 배포 이미지에서 새 버전 학습과 기존 비교 수집을 모두 재현했습니다. 별도 동시 처리 시험에서는 정책이 바뀌자 진행 중이던 호출 8건이 실행 전에 차단됐고, 각 스코프에서 같은 새 버전을 등록한 동시 요청 두 건 중 하나만 반영됐습니다. 정책이 안정된 다른 도구는 전환 전과 도중에 요청 16건을 모두 맞혔습니다. [배포 이미지 호환성](../research/results/rtm-autoresearch-401.json) · [동시 전환 시험](../research/results/rtm-autoresearch-402.json)

영속 원장의 구조 판독 스코프에도 이 옵션을 적용할 수 있습니다. 학습 가설이 등록된 스코프에서는 구조 판독이 보류할 때 학습형 후보를 확인합니다. 학습형과 구조 판독을 함께 수집하는 섀도 비교에는 이전과 같이 학습 가설 등록이 필요합니다. [구조 판독과 실제 공급자 시험](../research-history/versioned-structural-scopes-autoresearch.md)

Python의 `rtm_service.versioned_execution.execute_versioned`는 운영자가 연결한 세 콜백을 순서대로 호출합니다. `snapshot(query)`는 도구에서 같은 상태의 버전과 계측값을 읽고, `forecast(envelope)`는 위 실행기 경로를 호출합니다. `execute(query, policy_version, attempt)`는 실제 도구가 **실행 트랜잭션에서** 버전 일치 여부를 확인하는 경로를 호출합니다. 정책을 수정할 때마다 다른 버전을 부여하며 예전 설정으로 돌아올 때에도 새 버전을 발급해야 합니다. 성공 확인에는 같은 버전과 시도 ID, 관측 결과가 있어야 합니다. 실행 전 정책 충돌은 `policy_changed`로 반환하며, 응답 유실이나 완료 상태 불일치는 호출 환경에 오류로 전달합니다. 실행 여부가 불명확하다면 도구의 시도 ID 조회나 중복 방지 계약으로 확인합니다.

GB10의 OpenAPI·MCP 통제 시험에서 총 74건의 상태 일치 실행과 12건의 실행 전 충돌을 확인했습니다. 이 경로를 사용할 수 있는 범위는 시스템이 해당 조건을 원자적으로 적용하는 승인 도구입니다. [조건부 실행 절차와 재현](../research-history/version-conditional-tool-execution-autoresearch.md)

정책 버전이 연결된 섀도 자료를 수집할 때는 `capture.comparison`을 `policy-version-fallback/1`로 지정합니다. `shadow-forecast`에 `event`, `policy_version`, `forecast`를 전달하고, 응답의 `decision`을 조건부 실행 래퍼에 넘깁니다. `event`는 도구로 전달할 실행 시도 ID와 같습니다. `shadow-outcome`에는 해당 `event`, UTC 확인 시각인 `outcome_at`, 다음 상태를 기록합니다.

| 실행 상태 | 추가 필드 |
| --- | --- |
| `completed` | 실행을 확인한 도구 `policy_version`과 0 또는 1인 `outcome` |
| `policy_changed` | 실행 전 조건 충돌에서 확인한 새 `policy_version` |
| `unverified` | 실행 여부가 확인되지 않은 보고. 결과 필드는 생략 |

확인된 실행 버전이 예측 버전과 같을 때만 해당 결과를 채점합니다. 충돌·미확인 시도도 전체 등록 목록에 남으며, 미확인은 운영 오류로 집계합니다. 내보내기의 버전 식별자는 시도별 가명 값입니다. 검증기는 두 역할의 서명과 전체 등록 목록을 함께 검사합니다. GB10의 통제 자료 88건에서 같은 버전으로 완료된 74건을 채점하고, 충돌 12건과 미확인 2건을 같은 분모에 보존했습니다. [정책 버전 섀도 기록](../research-history/version-bound-field-evidence-autoresearch.md)

예측과 실제 실행 사이에서 연결이 끊겨도 같은 권한이 재발급되지 않게 하려면 `policy-version-dispatch/1`을 사용합니다. 조건부 도구를 호출하기 전에 실행기 토큰으로 `POST /v2/schema-memories/{scope}/shadow-dispatch`에 `event`와 예측에 포함된 `policy_version`을 제출합니다. HTTP 201과 `granted: true`를 받은 실행기가 그 시도를 실행합니다. 같은 요청으로 `granted: false`를 받거나 응답이 유실되면 공급자의 읽기 전용 시도 조회를 사용합니다. Python의 `recover_versioned`는 조회한 결과에서 시도 ID와 원래 정책 버전을 검증합니다. 이 비교 형식에서는 실행권 발급 이후에 확인된 결과를 받습니다. [권한 발급과 재시작 복구 시험](../research-history/durable-tool-dispatch-autoresearch.md)

구조 판독을 운영자의 독립 비교군과 채점할 때는 `capture.comparison`을 `policy-version-external-reference-dispatch/1`로 설정합니다. 비교기 실행기는 RTM에 전달하는 같은 요청과 공급자 정책 스냅샷으로 확률을 먼저 계산합니다. `shadow-forecast`에 `event`, `forecast`, `policy_version`과 함께 `reference_sha256`, `reference_policy_version`, `reference_ppm`을 보냅니다. 등록한 비교기 해시와 정책 버전이 일치해야 합니다. `reference_ppm`은 0부터 1,000,000까지의 정수이며, 비교기가 보류하면 `null`을 명시합니다. 확정된 시도의 비교 확률을 바꿀 수 없고, RTM이 보류하거나 오류를 반환해도 비교군의 확률이나 보류가 기록에 남습니다. RTM 예측이 오류로 확정된 시도에는 실행권을 발급하지 않습니다. 서명 검증은 승인한 비교기 해시, 수집 파일과 전체 전향 등록 목록을 고정합니다. 비교기 운영자는 선언한 버전과 입력으로 사전 확률을 산출할 책임이 있습니다. [구조형 제품의 독립 비교 시험](../research-history/version-bound-external-reference-autoresearch.md)

GB10에서 독립 비교 예측 168건을 등록했습니다. 두 도구의 같은 버전 결과 156건을 정확히 예측했고, 변경 12건을 실행 전에 차단했습니다. 확률 오차를 보는 Brier는 RTM 0.00537, 사전 관측 빈도 비교군 0.24519였습니다. 35.20초의 통제 시험에서 결과 확인율 92.86%, 오류율 0%였고 사전 등록한 수치 기준 12개를 통과했습니다. 전체 등록과 두 서명 및 강제 종료 뒤 조회 복구를 확인했습니다. 고객 표본은 0건입니다. [동일 버전 비교 결과](../research/results/rtm-autoresearch-396.json)

동일한 비교를 격리된 GB10 ARM64 이미지와 수정 SQLite WAL로 재검증했습니다. 156건의 결과와 12건의 차단, 등록 목록과 서명, 강제 종료 뒤 두 공급자의 읽기 전용 복구를 재현했습니다. 확정 예측의 p95는 6.47ms였습니다. [ARM64 컨테이너 재검증](../research/results/rtm-autoresearch-397.json)

운영 원장에서 `require_execution_receipts`를 사용하는 범위는 `policy-version-external-reference-receipt-dispatch/1`로 새 섀도 수집 파일을 설정합니다. `completed` 보고에는 등록된 공급자가 반환하거나 읽기 전용 조회로 복구한 `receipt`를 포함합니다. 보고와 영수증의 범위, 시도, 정책, 결과가 일치하고 영수증의 `request_sha256`이 예약 당시 요청 본문과 문맥에 대응할 때 결과가 확정됩니다. 공급자 영수증과 원본 요청 해시는 저장하지 않으며, 내보내기에는 실행의 `receipt_verified` 여부를 포함합니다. 서명 검증의 배포 설정과 사전 등록 목록에도 새 비교 형식을 지정합니다. 관측자 토큰은 등록된 공급자의 실행 결과를 전달하는 실행기에 부여합니다. [실행 영수증 실험](../research-history/shadow-execution-receipts-autoresearch.md)

### 동일 리비전에서 학습형 판독 채점

`learned_memory_comparison: true`인 영수증 스코프의 제품 내 판독을 비교하려면 새 수집 원장에 `capture.comparison`을 `policy-version-learned-vs-hypothesis-receipt-dispatch/1`로 설정합니다. 이 모드의 `shadow-forecast` 본문은 `event`, `forecast`, `policy_version`을 받습니다. 서비스가 한 리비전에서 학습형 `probability`와 직접 가설 판독의 `reference_probability`를 함께 저장합니다. `pair.revision`은 두 값이 읽은 증거의 리비전입니다. 두 판독이 보류한 경우에는 해당 확률에 `null`을 반환합니다. `decision`과 도구 실행 설명에는 기존 가설 판독의 상태와 확률을 사용합니다.

기존 실행권 발급, 제공자 정책 확인 및 실행 영수증 제출 절차를 따릅니다. 같은 시도는 재기동 뒤에도 처음 기록한 확률 쌍을 반환합니다. 수집 원장은 승인 스코프와 선언·가중치 바인딩이 바뀌면 재사용을 거부합니다. `export-shadow`로 내보낸 자료는 `rtm_field_readiness.py`에서 같은 리비전의 두 확률로 채점할 수 있습니다. 제품 기능의 정합성은 학습형 판독의 업무 결정 채택과 별도로 판정합니다. [계약 및 제품 시험](../research-history/live-learned-receipt-capture-autoresearch.md)

GB10의 영수증 결합 시험에서 같은 정책·시도의 다른 요청 결과를 OpenAPI와 MCP 모두 거부했습니다. 서비스와 두 공급자 재시작 후 올바른 영수증 12건을 각각 한 번 확정했습니다. 2분 동시 부하에서는 완료 30,875건과 실행 전 정책 충돌 2,039건을 처리했습니다. 불일치는 0건이고 전체 등록 32,930건을 두 서명과 대조했습니다. p95는 26.99ms, p99는 29.49ms였습니다. 이 시험의 원장은 컨테이너 임시 파일시스템에 기록했습니다. [재시작 복구](../research/results/rtm-autoresearch-445.json) · [2분 부하](../research/results/rtm-autoresearch-446.json)

별도 지역 정책 평가에서는 처음 관측에 없던 할당량을 계측하고 15번의 실제 개입을 수행했습니다. 정정 뒤 복원한 미사용 입력 24개의 예측이 모두 맞았고 영수증도 전체 등록과 일치했습니다. 동일 근거로 구성한 규칙 비교군도 24건을 맞혔습니다. Brier는 RTM 0.00548, 규칙 비교군 0으로 사전 효용 개선 목표에 미달했습니다. [동일 근거 평가](../research/results/rtm-autoresearch-448.json)

GB10에서 디스크 볼륨과 수정 SQLite WAL을 사용하는 격리 ARM64 이미지로 영수증 결합 경로를 15분간 시험했습니다. 실제 완료 172,115건, 실행 전 정책 충돌 16,553건에서 불일치는 0건이었습니다. 세 5분 구간이 p95 40ms와 p99 80ms 기준을 각각 통과했습니다. 전체 p95는 34.93ms, p99는 38.29ms였습니다. 양쪽 공급자와 서비스 재시작 뒤 12건의 영수증을 재실행 없이 각각 한 번 등록했고, 전체 등록 188,684건을 두 서명과 대조했습니다. [디스크 부하 집계](../research/results/rtm-autoresearch-447.json) · [실행 환경과 재현](../research-history/shadow-execution-receipts-autoresearch.md#r447-disk-backed-release-result)

수집 파일의 저널 방식은 런타임 SQLite 버전에 따라 선택합니다. WAL 결함이 수정된 버전에선 서비스가 동시 쓰기를 하나의 영속 커밋으로 처리할 수 있습니다. 각 요청은 별도 검증을 거치며, 실행권과 결과의 성공 응답은 커밋 이후에만 반환됩니다. 수정되지 않은 SQLite는 롤백 저널을 사용하며 기존 WAL 수집 파일은 열기를 거부합니다. 낮은 버전으로 이동할 때는 서비스를 정지하고 수정 버전으로 `PRAGMA journal_mode=DELETE` 전환과 수집 검증을 마친 뒤 시작합니다. [저널 선택과 비교 실험](../research-history/patched-wal-shadow-latency-autoresearch.md) · [그룹 커밋과 결과](../research-history/grouped-shadow-commit-autoresearch.md)

GB10의 15분 통제 시험은 버전 조회, 전향 등록, RTM 예측, 실행권, OpenAPI·MCP 실제 동작과 결과 수집을 포함했습니다. 실제 완료 169,632건, 실행 전 정책 충돌 16,724건에서 결과 불일치는 0건이었습니다. 세 5분 구간이 각각 p95 40ms와 p99 80ms 기준을 통과했고, 두 건의 응답 유실은 강제 종료 뒤 공급자 조회로 복구했습니다. 전체 p95는 35.27ms, p99는 38.44ms였으며, 준비·복구 대조를 포함한 186,444건의 전체 등록과 두 서명이 일치했습니다. 이 구성에는 수정 SQLite와 두 도구의 전체 동기화 WAL을 사용했습니다. 승인 고객 표본은 0건입니다. [지속 시험과 재현 절차](../research-history/versioned-execution-sustained-windows-autoresearch.md)

별도로 Mac의 Linux ARM64 배포 이미지에서 실제 Qwen 판독 3,509건을 확인했습니다. 예상 결과와 리비전 불일치는 0건이었고, 강제 종료 뒤 45.70초에 응답과 마지막 리비전을 복구했습니다. [배포 이미지 식별자](../research/results/rtm-autoresearch-384.json) · [실제 Qwen과 복구 결과](../research/results/rtm-autoresearch-386.json)

같은 배포 이미지를 GB10에 옮겨 전체 실행 경로를 각각 120초와 900초 동안 시험했습니다. 900초 동안 실제 완료 167,578건과 정책 충돌로 인한 실행 전 차단 16,777건이 있었고 결과 불일치는 0건이었습니다. 세 5분 구간이 모두 기준을 충족했고 전체 p95는 35.68ms, p99는 39.11ms였습니다. 준비·복구 사례를 포함한 184,443건의 등록과 두 서명을 대조했습니다. 제품 프로세스를 강제 종료한 뒤 두 공급자 결과를 재실행 없이 복구했습니다. 승인 고객 표본은 0건입니다. [GB10 배포 이미지 시험과 재현](../research-history/gb10-guarded-image-autoresearch.md)

### 채점 형식

이진 도구 예측을 실제 고객 범위에서 평가할 때는 사전에 고정한 운영 정책과 가명 처리한 JSONL을 로컬에서 사용합니다. 첫 줄에 `schema: "rtm/paired-field-traces/1"`, `source_kind`, 정식 40자리 `release_commit`을 기록합니다. 출처는 `fixture`, `public-replay`, `customer-shadow`, `customer-production` 중 하나입니다. 이후 한 줄마다 하나의 실제 시도를 기록합니다.

예측과 결과를 별도로 내보내는 운영 환경에서는 `rtm_field_trace_join.py`로 채점 입력을 만듭니다. 두 JSONL 파일의 첫 줄에 같은 `capture`(수집별 64자리 16진수 ID), `source_kind`, `release_commit`을 기록합니다. 예측 파일의 스키마는 `rtm/field-predictions/1`이며 모든 시도의 `scope`, `event`, `prediction_at`, `status`, `elapsed_ms`, `rtm_probability`, `reference_probability`를 기록합니다. 결과 파일의 스키마는 `rtm/field-outcomes/1`이며 확인된 시도의 `scope`, `event`, `outcome_at`, `outcome`을 기록합니다. 한 수집의 두 파일에서 동일한 범위와 시도 식별자를 사용합니다. 한 시도에 대한 두 예측은 실제 결과를 확인하기 전에 기록합니다.

```sh
python research/evaluations/rtm_field_trace_join.py \
  --predictions "$prediction_export" --outcomes "$outcome_export" \
  --pseudonym-key "$local_pseudonym_key" --output "$paired_field_trace"
```

별도로 생성한 32바이트 비밀 키로 해당 수집의 식별자를 가명화합니다. 예측 기록은 결과가 없어도 유지합니다. 기존 출력 파일은 보존합니다. 자료의 수집 ID가 다르거나, 시도가 중복되거나, 결과에 대응하는 예측이 없거나, 예측이 결과 이후에 기록됐으면 입력을 거부합니다. 원본 두 파일과 키, 가명화한 결과는 승인된 현장 환경에 저장합니다. [결합 계약 시험 259](../research/results/rtm-autoresearch-259.json)

| 필드 | 값 |
| --- | --- |
| `event`, `scope` | 각각 64자리 가명 실행 ID와 범위 ID |
| `prediction_at`, `outcome_at` | `Z`로 끝나는 UTC 예측 시각과 실제 확인 시각. 실제 결과 미확인 시 확인 시각은 `null` |
| `status`, `elapsed_ms` | `predicted`, `abstained`, `error` 중 하나와 그 요청에 걸린 밀리초 |
| `rtm_probability`, `reference_probability` | 같은 시점과 정보로 낸 확률. RTM이 보류하거나 오류가 났을 때 RTM 값은 `null` |
| `outcome` | 실제로 확인한 0 또는 1. 아직 확인하지 못한 경우 `null` |

정책에는 최소 사례·범위·관측 기간·범위별 유효 결과 수, 결과 확인율과 예측률, 오류율, p95와 p99 지연, Brier 개선 및 범위별 최대 열화 기준을 둡니다. [정책 필드와 검증 예시](../research/evaluations/rtm_field_readiness_fixture.py)

```sh
python research/evaluations/rtm_field_readiness.py \
  --traces "$approved_trace_file" --policy "$preregistered_field_policy" > "$local_field_report"
```

평가기는 사례별 정보 없이 집계와 입력 해시를 반환합니다. 가명 ID라도 실제 운영 자료와 개별 추적은 승인된 환경에 보관합니다. 고객 출처는 운영자가 확인하며, 지표만으로 출처를 증명할 수 없습니다. 정상 시험 자료가 모든 수치를 통과해도 고객 자료 적격 판정은 내리지 않습니다. [검증 254](../research/results/rtm-autoresearch-254.json)

이 형식으로 현장 자료를 평가할 때는 `paired_utility_gate`를 사전 등록합니다. `minimum_paired_label_rate`는 두 예측과 실제 결과를 모두 확보한 비율의 하한이고, `minimum_paired_labels_per_scope`는 범위마다 필요한 공통 표본의 최소 수입니다. 비율을 전체와 각 범위에서 확인하고, 두 모델이 확률을 제공한 공통 표본에 기존의 Brier 개선과 범위별 열화 기준을 적용합니다.

별도로 전체 등록에서 가능한 결과를 고려한 Brier 개선 범위를 계산합니다. 아직 결과가 없는 행에는 결과값 0과 1을 각각 넣어 두 예측의 손실 차이가 취할 수 있는 최솟값과 최댓값을 구합니다. 예측을 보류한 모델의 운영 점수에는 기존처럼 확률 0.5를 사용합니다. 공급자가 실행 전에 정책 충돌을 확인한 행은 전체 등록과 결과 확인율에 남기고, 비교할 실행 결과가 없으므로 Brier 계산의 분모에서 제외합니다. 보수적 하한에 기존 개선·열화 기준을 적용하고, 시간 구간을 등록한 경우 구간별로도 공통 표본 비율과 하한을 확인합니다. 이 범위는 수집한 자료의 미확인 결과에 대한 경계입니다. [보류·누락 대조와 수치 검증](../research-history/conservative-field-utility-autoresearch.md)

GB10 통제 시험에서 새 정책에 서명하고 전체 168건의 전향 등록을 대조했습니다. 동일 버전의 결과와 두 예측이 있는 156건에서 Brier 개선 하한은 0.23982였습니다. 결과가 없었던 실행 전 정책 충돌 12건은 전체 등록에 남겼습니다. 고객 표본은 0건입니다. [정책과 실제 도구 채점 결과](../research/results/rtm-autoresearch-408.json)

같은 비교를 GB10 ARM64 배포 이미지에서 새로 수집했습니다. 원본에서 결과 네 건을 가린 시험의 개선 하한은 0.21778이었으며, 비교 예측을 40건만 남긴 시험은 공통 표본 기준을 통과하지 못했습니다. [배포 이미지의 기록 손실 모사](../research/results/rtm-autoresearch-409.json)

운영 기간 중 일시적인 열화를 따로 검출하려면 채점 정책에 `window_gate`를 추가합니다. UTC `start`, `window_seconds`, `windows`, `minimum_labels`, `maximum_brier_regression`을 평가 전에 고정합니다. 각 구간은 예측 시각부터 계산합니다. 실제 결과가 뒤늦게 도착해도 해당 예측의 구간에서 채점합니다. 모든 구간에서 최소 유효 결과 수와 지연·오류·보류·결과 확인율 기준을 지키고, 기준선 대비 Brier 열화가 구간별 한도를 넘지 않아야 합니다. 등록 기간 밖에 예측이 포함된 입력은 거부합니다.

통제 자료 144건에서 정상 3개 구간을 통과했습니다. 전체 집계에서는 기준을 통과한 중간 공백, 한 구간의 표본 부족, 국소 지연·오류·예측 열화는 시간 구간 기준으로 각각 걸러냈습니다. [시간 구간 사전 등록](../research-history/field-window-autoresearch.md) · [평가 269](../research/results/rtm-autoresearch-269.json)

### 수집 대상 대조

수집 원장에 기록되기 전에 누락된 시도까지 확인하려면, 승인된 요청을 전달하는 운영 경로에서 예측 호출 전에 대상 목록을 보존합니다. 목록 첫 줄에 `schema` 값 `rtm/field-cohort/1`과 내보내기 메타데이터의 `capture`, `release_commit`, `source_kind`, `reference_sha256`을 기록합니다. 이후 각 줄에 실제 요청과 동일한 `scope`, `event`와 등록 UTC 시각 `eligible_at`을 기록합니다.

```sh
python research/evaluations/rtm_field_cohort.py --cohort "$local_attempt_register" \
  --traces "$paired_field_trace" --capture "$capture_manifest" \
  --pseudonym-key "$local_pseudonym_key" > "$local_cohort_report"
```

결과는 미수집, 미등록 수집, 예측 뒤 등록을 집계합니다. 대조에 실패하면 종료 코드 2와 집계를 반환합니다. 원본 목록과 가명화 키는 승인된 현장에 보관합니다. 목록이 승인된 전체 대상과 일치하는지는 목록을 관리하는 운영자가 확인합니다. 통제 시험에서는 기존 평가 점수가 통과한 표본 누락과 같은 건수의 표본 교체를 모두 탐지했습니다. [분모 대조 277](../research/results/rtm-autoresearch-277.json)

### 고객 환경 배포의 독립 검토

데이터 소유권자와 평가 검토자가 같은 자료와 정책을 검토한 뒤 각자의 서명 영수증을 발행합니다. 기존 보고서를 검토하는 `rtm/field-approval/1` 승인서는 수집 내보내기 메타데이터와 채점 정책 원본의 SHA-256을 `capture_sha256`과 `policy_sha256`에 기록합니다. `approved_at`과 `expires_at`의 UTC 시각을 함께 기록합니다. 각 검토자는 자신의 키로 해당 역할(`data-owner` 또는 `reviewer`)의 영수증을 발행합니다.

```sh
node research/evaluations/issue-field-receipt.mjs "$role" \
  "$capture_manifest" "$field_policy" "$approval" "$reviewer_private_key" > "$role_receipt"
```

확인할 때는 두 영수증을 각각 `data_owner`와 `reviewer` 필드에 넣습니다. 신뢰 설정의 `deployment`에 승인한 `capture`, `release_commit`, `reference_sha256`, `policy_sha256`을 고정하고, 외부에서 배정한 `data_owner_key`와 `reviewer_key`의 공개키 경로를 지정합니다. 서명 키는 서로 달라야 합니다. 검증기는 서명을 검사하고 정확히 같은 입력으로 지표를 재계산합니다. 서명은 검토자가 승인한 입력을 확인하며, 데이터가 실제 고객에게서 왔는지는 해당 권한자가 확인합니다. [승인서 검증 275](../research/results/rtm-autoresearch-275.json) · [Ed25519](https://www.rfc-editor.org/rfc/rfc8032) · [Node.js 검증 API](https://nodejs.org/api/crypto.html#cryptoverifyalgorithm-data-key-signature)

```sh
python research/evaluations/rtm_field_attestation.py --traces "$paired_field_trace" \
  --policy "$field_policy" --capture "$capture_manifest" --approval "$approval" \
  --receipts "$two_role_receipts" --trust "$trusted_deployment"
```

고객 환경 배포를 승인할 때는 고객 운영 자료, `paired_utility_gate`를 포함한 정책, 전체 전향 등록 목록을 함께 묶은 `rtm/field-approval/2`를 사용합니다. 이 절차는 고객 환경에 접근할 수 있을 때 적용합니다. 이번 연구의 완료 기준은 이 문서 첫머리의 공개·통제 시험 범위를 따릅니다. 목록 원본의 SHA-256을 `cohort_sha256`에 기록하고, 각 검토자가 서명을 발행할 때 마지막 인수로 같은 목록을 전달합니다. 검증에는 목록과 해당 수집의 가명화 키를 함께 사용합니다. 기존 승인 형식과 정책도 원래 지표를 재현할 수 있습니다.

```sh
node research/evaluations/issue-field-receipt.mjs "$role" \
  "$capture_manifest" "$field_policy" "$approval" "$reviewer_private_key" "$local_attempt_register" > "$role_receipt"
python research/evaluations/rtm_field_attestation.py --traces "$paired_field_trace" \
  --policy "$field_policy" --capture "$capture_manifest" --approval "$approval" \
  --receipts "$two_role_receipts" --trust "$trusted_deployment" \
  --cohort "$local_attempt_register" --pseudonym-key "$local_pseudonym_key"
```

이 형식의 판정은 비교 파일과 정책의 서명 검증에 전체 요청 목록 대조를 포함합니다. 등록 목록에 미수집, 미등록 수집, 예측 이후 등록이 발견되면 판정을 발행하지 않습니다. 실제 Qwen·SQLite 시험에서는 36건을 일치시켰고, 서명 뒤 바꾼 목록·정책, 빠진 목록, 잘못된 키, 별도로 서명했지만 요청이 누락된 목록을 거부했습니다. 목록과 키는 승인된 환경에서만 취급합니다. [서명과 전체 요청 대조 284](../research/results/rtm-autoresearch-284.json)

통제 환경에서 실제 Qwen과 SQLite로 낸 비교 36건을 독립 요청 목록과 대조한 뒤, 동일한 자료와 정책으로 두 역할의 서명을 검증했습니다. 전달하지 않은 요청 한 건은 수집 대조에서 검출했고 서명 뒤 변경한 정책은 거부했습니다. 승인된 고객 자료는 이 시험에 포함되지 않았습니다. [통합 평가 280](../research/results/rtm-autoresearch-280.json) · [실행 절차](../research-history/field-workflow-autoresearch.md)

NVIDIA GB10 Linux ARM64에서 같은 릴리스를 공식 Dockerfile로 빌드해 혼합 부하를 재검증했습니다. 180초 동안 일반 예측 8,648건, p95 3.33ms, p99 3.71ms, 오류와 예상값 불일치 0건이었습니다. 통제 비교 177건을 함께 기록했고, 잠금 격리와 강제 종료 후 3.49초 복구를 통과했습니다. 제품 컨테이너는 CPU 추론을 사용했고, 별도의 PyTorch CUDA 검사는 동일 장비에서 통과했습니다. [GB10 배포 검증 282](../research/results/rtm-autoresearch-282.json)

측정 범위 안의 새 조합 예측은 운영자가 `bounded_forecast`를 활성화한 스코프에서 제공합니다. GB10의 영속 서비스에서 OpenAPI와 MCP의 새 조합 각각 12건을 정확히 예측했고 가설이 충돌한 20건을 보류했습니다. 강제 재시작 뒤 74개 응답을 재생하고 여섯 원장 리비전을 독립 감사했습니다. 별도 규칙 변경 시험에서는 새 입력 40건 중 36건을 맞혔고 경계 네 건을 보류했습니다. 고객 표본은 0건입니다. [활성화 조건](schema-discovery.md#기존-관측-범위-안의-새-조합-예측) · [제품 재검증 299](../research/results/rtm-autoresearch-299.json)

같은 기능에 12개 동시 읽기 작업자로 120초 동안 고정 예측을 반복했습니다. 133,414건 중 34,132건은 모순이 기록된 상태에서 안전하게 보류했고, 예상 응답이나 리비전과 불일치한 건은 없었습니다. p95는 18.76ms, p99는 31.70ms였습니다. OpenAPI 범위에서 모순 추가·철회를 각각 215번 수행하는 동안 MCP 범위의 응답이 일치했고, 재기동 뒤 24개 응답과 두 원장 리비전도 일치했습니다. [새 조합 혼합 부하 301](../research/results/rtm-autoresearch-301.json)

지원 범위의 별도 사고 복구 시험에서는 GB10 Linux ARM64의 시험 서비스를 강제 종료하고 맥 ARM64에서 백업을 인수했습니다. 맥으로 전송을 마친 뒤 파일 검증, 감사, 로컬 서비스 준비 및 첫 예측에 69.29초가 걸렸습니다. 두 도구의 응답 24건에서 예측 판정과 리비전이 모두 일치했고 확률 차이는 최대 약 0.00000127이었습니다. 이전 리비전의 요청을 거부한 뒤 최신 상태에서 모순 철회와 예측 복원을 확인했습니다. [복구 결과 304](../research/results/rtm-autoresearch-304.json) · [두 장비에서의 재현](../research-history/cross-host-schema-recovery-autoresearch.md)

승인한 단위의 소수 JSON을 비교하는 스코프도 영속·복원 검증을 통과했습니다. GB10에서 실제 OpenAPI와 MCP의 새 입력 24건을 모두 맞혔고, 모순 철회 뒤 복원한 응답과 원장이 일치했습니다. 표기만 다른 같은 숫자의 섀도 재전송은 동일 응답을 반환했습니다. 고객 표본은 0건입니다. [선언 방법](schema-discovery.md#정확한-소수-계측) · [실제 제품 결과](../research/results/rtm-autoresearch-312.json)

같은 소수 스코프에 120초 동안 12개 읽기 작업자로 반복 질의하고 실제 도구 결과 수집을 섞었습니다. 읽기 137,194건의 p95는 18.92ms, p99는 32.55ms였습니다. 모순 추가와 철회를 각각 214번 수행했고 판정·리비전 불일치는 0건이었습니다. 가명 섀도 자료는 실제 MCP에 연결한 60건의 결과를 담았고, 같은 요청의 표기 변형 재전송은 중복 집계하지 않았습니다. [소수 혼합 부하와 복원](../research/results/rtm-autoresearch-314.json)

두 도구가 내부에서 사용하는 소수 한계를 각각 두 번 바꾼 시험에서는 새 시점의 미사용 요청 36건을 정확히 예측했고 불확실한 경계 네 건을 보류했습니다. 전송이 끊긴 경우 기존 계획을 유지했고, 이전 시점 계획은 거절했습니다. 재시작 뒤 마지막 새 입력 20건과 두 원장의 리비전이 일치했습니다. [소수 정책 변화와 재시작](../research/results/rtm-autoresearch-317.json)

요청에 없던 소수 한계를 승인된 읽기 계측으로 가져오는 시험에서 단위 미지정 비교군은 새 입력 여덟 건을 모두 보류했습니다. 단위 지정 스코프는 실제 OpenAPI와 MCP에 각각 한 번 개입해 경계 동작을 구분했고, 각 도구의 새 입력 4/4건을 맞혔습니다. 계측 누락·철회 뒤 보류, 예전 계획 및 선언에 없는 단위의 거부, 백업 복원 뒤 16개 응답과 네 원장 감사를 확인했습니다. [실행 320](../research/results/rtm-autoresearch-320.json)

실제 SQLite의 숨은 한계를 바꾼 세 스코프에서 단위 지정 계측 후 모두 새 시점으로 전환했습니다. 새 입력 24건 중 22건을 맞혔고 2건을 보류했습니다. 단위 미지정 비교군에서는 24건을 모두 보류했습니다. 실제 개입 두 번, 누락되거나 다른 계측값의 거부, 강제 종료 뒤 응답 48건과 여섯 원장 감사를 확인했습니다. [시점별 검증 322](../research/results/rtm-autoresearch-322.json)

GB10 ARM64 배포 이미지에서도 OpenAPI와 MCP의 단위 지정 예측 8/8건, 비교군 보류 8/8건을 재현했습니다. 원래 컨테이너를 강제 종료한 뒤 별도 볼륨에 옮긴 백업으로 시작한 컨테이너는 3.38초에 준비됐습니다. 복원한 응답 16건과 네 원장을 확인했습니다. [배포 이미지 검증 324](../research/results/rtm-autoresearch-324.json)

같은 이미지에서 열 번의 계측 철회와 실제 재획득을 120초간 5,760개 읽기 요청에 섞었습니다. 예상한 결과나 리비전과 다른 요청은 0건이었습니다. 철회 중 OpenAPI 요청은 486건을 보류하고 독립 MCP는 2,880건을 계속 예측했습니다. p95는 3.45ms, p99는 3.71ms였고 강제 종료 뒤 응답과 두 원장이 일치했습니다. [계측 혼합 부하 326](../research/results/rtm-autoresearch-326.json)
