# 관측에 없던 조건과 새 도구 스키마

RTM은 승인된 요청과 실행 전에 읽을 수 있는 수치에서 비교 가설을 생성합니다. 초기 로그에 기록되지 않은 한계값도, 운영자가 읽을 수 있게 한 원시 채널에 있으면 비교에 참여합니다. SQLite 평가에서는 어떤 채널이 한계값인지 제공하지 않았고, 실제 개입으로 원인 후보를 구분했습니다. [개념 기준선 v0.3](concept-freeze-v0.3.md#3-지식과-불확실성의-경계) · [발견 실험 218](../research/results/rtm-autoresearch-218.json)

```mermaid
flowchart LR
  S[OpenAPI 요청 스키마 또는 MCP 도구 선언] --> A[승인된 입력과 사전 계측]
  A --> H[수치 비교와 결합 가설 생성]
  H --> P[가설을 구분하는 허용 개입 선택]
  P --> E[실행 결과와 출처를 원장에 기록]
  E --> H
  H --> C[리비전별 합의 상태]
  C --> Q[기본 예측 또는 보류]
  E --> L[승인된 리비전의 활성 근거]
  A --> L
  L --> M[학습한 가중치로 가설 슬롯 갱신]
  M --> R[Qwen 어댑터의 확률 판독]
  L --> G[원시 승인 요청과 실제 실행 근거 확인]
  R --> G
  G --> O[실행기 전용 확정·잠정·보류]
```

## 가설과 실험 범위

`Discovery`는 같은 환경의 승인된 입력 최대 128개와 모든 입력에서 얻을 수 있는 수치 채널 최대 16개를 받습니다. 현재 수치 표현은 정수, 불리언, 배열 길이, 문자열 길이입니다. 각 채널의 관측값과 채널 쌍에서 `<`, `=`, 두 비교의 부정을 구성합니다. 결합 경로는 동작이 서로 다른 단일 비교를 최대 128개까지 사용하여 두 비교의 AND·OR·XOR를 후보에 더합니다. 예측값이 일치하는 후보는 같은 승인 범위 안에서 하나의 동작으로 셉니다. [구현](../rtm_model/discovery.py) · [결합 실험 222](../research/results/rtm-autoresearch-222.json)

승인된 입력 중에서 이미 관측한 조건 하나를 바꿀 수 있는 개입만 제안합니다. 두 가능한 응답에서 남을 가설 수의 최댓값이 가장 작은 입력을 선택합니다. 도구를 실제로 실행한 후에만 개입 결과를 기록합니다. 현재 세션과 리비전에 묶인 계획이므로 다른 세션의 계획이나 오래된 계획은 거절됩니다. 복수의 가설이 같은 출력을 예상하는 요청은 예측할 수 있고, 합의가 없거나 근거가 서로 모순되면 보류합니다. 데이터가 달라지면 활성 근거로부터 상태 전체를 재계산합니다. 승인된 범위에서 두 설명의 결과가 같으면, 그 실험만으로 두 설명의 원인을 구분할 수 없습니다.

`SchemaRTM`은 승인된 각 측정 조합의 합의를 모델 내부 텐서에 기록합니다. 구조 후보 생성과 합의 쓰기는 결정론적이며, 결과 판독은 기존에 학습된 Qwen 어댑터를 재사용합니다. 스냅샷에는 관측·개입 증거와 원래 스키마, 승인 입력, 모형 가중치의 해시를 보존합니다. 실행 권한, 어떤 계측을 허용할지, 실제 실행 결과의 진위는 호출자가 관리합니다. [모델 경로](../rtm_model/schema_memory.py) · [Qwen 연동 220](../research/results/rtm-autoresearch-220.json)

## OpenAPI, MCP와 서비스

OpenAPI 3.1의 `application/json` 요청 본문이나 MCP 도구의 `inputSchema`에서 입력 스키마를 가져옵니다. 새 명세의 중첩 객체, 배열과 문서 내부 참조를 실제 loopback HTTP와 MCP stdio에서 검증했습니다. 외부 참조는 네트워크로 가져오지 않습니다. 예측기는 기본 설정에서 승인 목록에 없는 측정 조합을 보류합니다. HTTP나 MCP 연결 실패, 스키마 오류, 실제 도구의 업무상 거절은 따로 처리합니다. [OpenAPI 3.1.2](https://spec.openapis.org/oas/v3.1.2.html#request-body-object) · [MCP Tools 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [프로토콜 검증 219](../research/results/rtm-autoresearch-219.json)

`schema_app`에 도구 스키마와 활성 `SchemaRTM`을 등록하면 인증된 `POST /v2/schema-memories/{scope}/forecast`로 실행 전 예측을 받습니다. 서비스는 지정한 도구 스키마에 맞는 JSON 입력만 평가합니다. 외부 효과가 있는 실제 호출과 증거 수정은 등록된 실행기의 책임입니다. 이 경로는 Python ASGI 앱으로 사용하며 기존 1.0 CLI의 서비스 경로는 기존 운영 문서를 따릅니다. [HTTP 구현](../rtm_model/schema_http.py) · [서비스 1.0](rtm-service.md)

스키마 서비스는 테스트 실행기에만 쓰기 권한을 주고 영속 원장을 사용하는 CLI 구성으로도 실행할 수 있습니다. [배포와 복구](commercial-readiness.md)

```python
from rtm_model.qwen import PersistentRTM
from rtm_model.schema_http import schema_app
from rtm_model.schema_memory import SchemaRTM
from rtm_model.tool_schema import ToolSchema

reader = PersistentRTM.load(checkpoint, weights, scope="read-only-preview")
schema = ToolSchema.from_openapi(open_api_document, "/estimate-bundle", "post")
points = [schema.measure(payload, context=context) for payload, context in approved_calls]
memory = SchemaRTM(reader, schema.digest, points)

# Feed earlier actual outcomes, then execute and record any approved plan.
memory.observe("execution-1", first_point_index, actual_rejected)
application = schema_app({"preview": (schema, memory)}, bearer_token_bytes)
```

예측 요청의 JSON 필드는 `payload`, `context`, `schema_sha256`입니다. 반환값은 리비전과 거절 확률 또는 보류입니다. 다른 스키마 해시, 잘못된 입력, 인증 누락을 거부합니다. `snapshot()` 반환값은 호출자가 디스크에 저장하며 동일한 모델과 승인 범위에서 `restore()`할 수 있습니다. [인증·부하·복원 221](../research/results/rtm-autoresearch-221.json)

### 실행 중 읽기 계측 추가

선언의 스코프에 선택 항목 `instrumentation`을 두면 운영자가 허용한 읽기 도구 2–8개의 이름과 설명을 등록할 수 있습니다. `purpose`는 어떤 업무 결과를 설명할지 지정합니다. 초기 요청·실행 결과가 기존 가설과 모순되면 Qwen에 후보 설명만 제공해 계측을 하나 골라냅니다. [제품 경로 검증 240](../research/results/rtm-autoresearch-240.json)

```json
{
  "purpose": "업로드가 현재 프로필의 제한을 넘는지 확인",
  "channels": {
    "quota": "현재 프로필에 허용된 최대 항목 수 조회",
    "theme": "완료 화면의 표시 테마 조회"
  }
}
```

실행기는 실행 권한 토큰으로 `GET /v2/schema-memories/{scope}/instrument-plan`을 호출합니다. 계획에는 계측 이름, 승인된 점의 수, 스키마 해시와 `plan_sha256`이 포함됩니다. 실행기는 같은 승인 입력 순서에 해당하는 정수 배열을 실제 읽기 도구에서 확보해 `type: "measure"`, `instrument`, `values`, `plan_sha256`을 공통 증거 필드와 함께 `/events`에 보냅니다. 이 시점에 쓰는 값은 실험 환경의 설정을 읽은 결과입니다. 업무 도구의 성공·거절은 `observe`와 `probe`로 기록합니다. 기존 근거가 설명되면 다시 실제 개입 계획을 받을 수 있습니다.

승인된 계측이 기록된 뒤 예측 요청의 `measurements` 객체에 그 시점의 읽기 값을 제공합니다. 값이 빠지거나 기록된 조건과 달라지면 보류합니다. 실행기는 신뢰할 수 없게 된 값을 `type: "unmeasure"`와 계측 이름으로 철회할 수 있습니다. 운영 중 설정 변화로 과거 실행의 조건을 재현하기 어렵다면 새 범위에서 근거를 수집합니다. 미사용 계획은 발급 프로세스와 리비전에 묶이며, 기록이 완료된 이벤트의 동일한 재전송은 재기동 뒤에도 같은 리비전을 반환합니다.

계측 순위는 목적, 후보 설명과 Qwen의 모델 서명이 일치할 때 재사용합니다. 실행 계획과 측정 결과는 증거 경로에서 따로 관리합니다. 재기동 후 첫 계측 계획이 45초를 넘던 Linux 시험에서 이 변경을 적용한 뒤, 서비스가 63.52초에 준비되고 같은 계측 목록의 새 계획을 12.72ms에 발급했습니다. 여덟 범위의 미접촉 결과와 원장 감사를 다시 확인했습니다. [실패 241](../research/results/rtm-autoresearch-241.json) · [채택 243](../research/results/rtm-autoresearch-243.json)

### 스키마의 문자열 열거값

스코프 선언에서 `categorical: true`를 지정하면 선언에 포함된 2–32개 문자열 열거값에 대해 동등 비교 가설을 추가합니다. 문서 내부 참조와 중첩 객체에 선언된 열거값을 읽습니다. 같은 입력 필드의 문자열 값과 길이가 동시에 바뀌면 그 필드 하나를 바꾼 개입으로 계산합니다. 기존 스코프에 값을 추가해 측정 그리드가 달라지는 경우 새 범위에서 검증합니다.

실제 SQLite 도구의 요청 유형 12개에서 초기 관측으로 구분할 수 없던 조건을 개입으로 확인했습니다. 보류 216건 중 163건에서 확률을 반환했고, 보류를 0.5로 채점한 Brier는 길이 전용 대조 0.25에서 0.06576으로 줄었습니다. [범주형 조건 평가 245](../research/results/rtm-autoresearch-245.json)

### 유니코드 문자열 길이

스코프에 `"text_length_paths": [["submission", "text"]]`를 지정하면 해당 입력을 코드 포인트 수, 원문 UTF-8 바이트 수, UTF-16 코드 유닛 수, NFC 정규화 뒤 UTF-8 바이트 수로 측정합니다. 배열 안을 가리킬 때는 문자열로 된 0부터 시작하는 인덱스를 사용합니다. RTM은 이 측정값을 경쟁 가설에 사용합니다. 같은 경로의 문자열을 바꾸는 개입은 여러 길이가 동시에 달라져도 한 입력을 바꾼 것으로 계산합니다. [유니코드 인코딩 단위](https://unicode.org/faq/utf_bom.html) · [NFC 정규화](https://www.unicode.org/reports/tr15/)

필드를 생략하거나 `null`을 명시하면 해당 길이는 수치 비교에 참여하지 않습니다. 값이 있다면 인코딩할 수 있는 문자열이어야 하며 빈 문자열의 길이는 0입니다. NFC는 계측에 사용합니다. 실행기는 원문을 공급자 도구에 전달합니다. 스키마 해시는 선택한 경로와 런타임의 유니코드 데이터 버전을 포함하므로 같은 범위를 재현하는 노드는 동일한 데이터 버전을 사용합니다. [실제 도구 검증](../research-history/unicode-text-limit-autoresearch.md)

GB10에서 네 길이 중 하나만 다른 원문 쌍 32개로 실제 제약을 검증했습니다. 별도 시험에서는 한도와 스키마를 유지한 채 OpenAPI와 MCP의 길이 단위를 변경했습니다. 버전이 바뀐 동안 이전 판단에 근거한 실행 두 건을 공급자 시험 어댑터가 막았으며, 새 근거로 학습한 예측은 강제 종료 뒤 동일하게 복원됐습니다. [분리 비교 412](../research/results/rtm-autoresearch-412.json) · [정책 전환 413](../research/results/rtm-autoresearch-413.json)

같은 입력 격자에서 계측과 개입을 각자 수행한 시험에서는 경계 허용을 가정한 직접 비교가 개입 한 번을 절약했습니다. 숨은 경계 규칙을 허용과 거절 양쪽으로 시험하자 이 대조는 거절 범위에서 42건을 틀렸습니다. RTM과 양쪽 경계를 열거한 직접 비교는 416건을 모두 맞혔으며 같은 개입을 선택했습니다. [동일 호출 예산 415](../research/results/rtm-autoresearch-415.json) · [경계 조건 416](../research/results/rtm-autoresearch-416.json)

GB10에서 OpenAPI·SQLite와 MCP·JSON Schema의 네 제약을 검증했습니다. RTM은 처음 관측에 없던 한계를 읽고 실제 개입으로 길이 가설을 좁혔습니다. 도구마다 미사용 요청 24건씩 총 96건을 맞혔으며, 강제 재기동 뒤 192개 예측을 재현했습니다. [GB10 조건 발견과 복원](../research/results/rtm-autoresearch-411.json)

### 선택 필드의 생략과 null

스코프 선언에 `"presence_paths": [["ticket", "review"], ["items", "0", "override"]]`를 지정하면 각 경로의 생략, 명시적 `null`, 값 있음 상태를 범주로 측정합니다. 입력 JSON을 검증한 뒤 상태를 읽으며, JSON 속성 이름과 0부터 시작하는 배열 인덱스 문자열을 사용합니다. 중간 경로에 값이 없거나 객체·배열을 더 따라갈 수 없으면 그 아래 필드는 생략 상태로 처리합니다. [JSON Schema의 null 정의](https://json-schema.org/understanding-json-schema/reference/null)

이 측정은 필드의 기존 숫자나 문자열 계측에 상태를 추가합니다. 개입에서는 한 필드의 값과 상태가 바뀌어도 한 좌표의 변화로 봅니다. 범위 내 새 조합 예측은 승인 격자에서 보았던 상태에서만 동작합니다. 경로 목록과 JSON 스키마는 함께 해시에 결합되므로 경로를 추가하거나 변경할 때는 새 스코프로 평가합니다.

선택 인자의 정수값도 가설에 쓰려면 `"optional_integer_paths": [["ticket", "limit"]]`를 선언합니다. 해당 경로의 필드 상태를 함께 기록하며 실제 정수가 있을 때만 그 값이 비교에 참여합니다. `0`도 값이 있는 정수입니다. 생략·`null` 상태와 값이 있는 상태의 순서는 가설로 사용하지 않습니다. 새 요청의 범위는 실제 정수가 관측된 승인점에서 계산합니다. 같은 경로를 십진 계측과 함께 선언하면 설정을 거부합니다. [두 도구의 선택 정수 실험](../research-history/optional-integer-policy-autoresearch.md)

### 정확한 소수 계측

같은 물리 단위로 비교할 요청 필드를 스코프의 `decimal_measurements`에 표시합니다. 예를 들어 `[{"unit":"meter","places":2,"paths":[["amount"],["limit"]]}]`는 두 JSON 숫자 필드를 센티미터 단위의 정수 계측으로 변환합니다. 경로는 요청 본문에 상대적이며 중첩 객체와 배열 인덱스를 쓸 수 있습니다. 본문 전체가 숫자이면 경로에 빈 배열을 씁니다. 모든 승인 입력에서 선언한 경로의 측정값을 확보해야 합니다. 같은 단위와 자릿수를 가진 숫자 채널끼리 관계의 후보가 됩니다.

서비스는 선언과 요청의 JSON 숫자를 십진 표현 그대로 읽습니다. 지원 자릿수는 0~18이고 변환값의 절댓값 한도는 `2^53 - 1`입니다. 예를 들어 두 자리로 선언한 경우 `1e-2`와 `0.0100`은 같은 값이며, `0.010000000000000000001`은 측정 오류로 거부됩니다. Draft 2020-12의 수치 제약을 내부 참조를 따라 검증합니다. 선언한 단위·자릿수·경로는 스키마 해시와 원장 바인딩에 포함됩니다. OpenAPI나 MCP 명세에서 예측 요청의 `schema_sha256`을 직접 계산할 때는 소수 그룹 선언과 원본 숫자 표현을 함께 전달합니다. [전송과 제품 검증](../research-history/decimal-tool-measurements-autoresearch.md)

요청에 없는 소수 한계를 읽는 계측은 `instrumentation.decimal_channels`에 등록할 수 있습니다. 예를 들어 `{"quota":{"unit":"meter","places":2}}`는 `channels.quota`의 단위와 자릿수를 지정합니다. 같은 `unit`과 `places`를 쓰는 요청 그룹이 스코프에 있어야 합니다. 해당 계측 계획은 `decimal` 객체에 두 값을 반환합니다. 실행기는 `0.52`미터를 `52`로 바꿔 `measure.values`, `forecast.measurements`, `temporal_result.measurements`에 정수로 보냅니다. 읽기 전용 값은 개입에서 바꾸는 입력에 포함되지 않습니다. 계측 선언은 원장에 결합되므로 기존 범위에 선언을 더할 때는 새 스코프를 사용합니다. [실행 320](../research/results/rtm-autoresearch-320.json)

### 기존 관측 범위 안의 새 조합 예측

스코프를 처음 만들 때 매니페스트에 `"bounded_forecast": true`를 지정하면 기존 승인 목록의 측정값을 조합하거나 그 사이의 새 수치값을 포함한 요청에서도 읽기 전용 예측을 받을 수 있습니다. 요청에는 승인 격자와 동일한 측정 채널과 활성 계측 항목이 필요합니다. 수치값은 채널마다 기존 최솟값과 최댓값 사이여야 하며 문자열 열거값은 승인 격자에 실제로 등장한 값이어야 합니다. 예측은 두 종류의 실제 결과와 한 번 이상의 개입이 기록되고, 관측을 설명하는 가설이 새 요청에서 합의할 때만 반환됩니다. 승인점 사이의 관측되지 않은 정수 임계값이 합의를 바꾸는 경우도 보류합니다.

개입 계획과 증거 쓰기는 기존 승인 점에서만 수행합니다. 설정은 원장 초기 스냅샷에 결합됩니다. 다른 정책으로 다시 시작하려면 새 스코프와 원장을 구성하세요. 기존 범위 안에서 새로 생긴 업무 규칙은 현재 관측으로 식별 가능한 경우에만 감지할 수 있으므로, 도구 설정이 바뀐 경우 운영 조건의 변화 절차를 적용합니다. [제품 경로 검증 297](../research/results/rtm-autoresearch-297.json)

승인 카탈로그가 성긴 스코프에는 `"allow_probe_paths": true`를 설정할 수 있습니다. 바로 가설을 나눌 수 있는 개입을 우선합니다. 그런 개입이 없으면 승인 입력에서 한 조작 좌표씩 바꿔 가설이 갈리는 지점까지 도달하는 최단 경로의 첫 실행을 제안합니다. 중간 실행의 티켓에는 `discriminating: false`가 표시됩니다. 결과는 관측으로 남고, 격자 밖 예측에 필요한 가설 분리 개입을 충족하지 않습니다. 실험 경로의 승인 범위와 계획 설정은 원장에 결합됩니다. [OpenAPI·MCP 대조](../research-history/approved-probe-paths-autoresearch.md)

### 운영 조건이 바뀌는 경우

과거 상태와 충돌하는 출력을 실제로 재확인하고, 서로 다른 두 입력에서 그 충돌이 재현되며 최신 관측이 기존 가설 문법으로 설명될 때 새 상태를 제안하는 실행기를 시험했습니다. 이전 시점의 원장은 유지합니다. 한 번 발생하고 재현되지 않은 이상은 기존 관계를 유지했고, 한 입력에만 지속된 예외에서는 보류했습니다. 첫 불일치를 바로 채택한 대조는 일회성 이상과 단일 입력 예외 12개 모두에서 새 시점을 잘못 제안했습니다. [통제 실험 261](../research/results/rtm-autoresearch-261.json)

인증된 Qwen 서비스에서는 검증된 새 근거를 승인된 후속 스코프에 기록했습니다. 별도로 고른 실제 SQLite 요청 60개를 채점했습니다. 정책이 바뀐 네 환경의 40개 요청에서 Brier는 고정 과거 스코프의 0.13340에서 0.00543으로 낮아졌습니다. 같은 도구를 사용한 나머지 두 환경은 각각 기존 스코프 유지와 보류를 확인했습니다. 후속 스코프의 관측을 정정하고 되돌렸으며 서비스 재기동 뒤 두 시점의 예측·리비전·원장을 정확히 복원했습니다. 반복 확인과 범위 선택은 시험 실행기에서 수행했습니다. [Qwen 서비스 재현 262](../research/results/rtm-autoresearch-262.json)

#### 같은 스코프에서의 시점 전환

새 영속 스코프의 매니페스트에 `temporal_probe_points`로 재탐색을 허용할 점 번호를 등록합니다. 시점 전환 스코프는 측정 조합이 서로 다른 승인 입력을 사용합니다. 실행기는 평소와 같이 승인 입력의 실제 결과를 `observe`로 기록합니다. 두 개의 다른 입력에서 기존 관계에 어긋난 결과를 재확인하면 서비스가 조사 상태를 유지합니다. 두 입력과 다른 승인 활동 다섯 개가 기록된 뒤 같은 두 입력을 다시 확인합니다. 기존 결과로 돌아오면 같은 시점을 유지하고, 변화가 지속되면 허가된 입력을 최대 네 번 골라 새 관계를 좁힙니다. 활동 다섯 개는 실행 순서의 기준입니다. 적정한 운영 대기 시간이나 독립 관측을 보증하지는 않습니다.

실행기 토큰으로 `GET /v2/schema-memories/{scope}/temporal-plan`을 읽고, 제시된 점을 실제 도구에 실행한 결과를 현재 리비전과 `plan_sha256`을 담은 `temporal_result`로 기록합니다. 서비스는 조사 중과 지연 재확인 결과가 갈리는 경우 예측을 보류합니다. 시점이 전환되면 같은 스코프에서 새 관계를 읽으며 이전 근거는 사건 원장에 남습니다. 채택한 재확인 근거를 정정하면 출력을 보류하고, 올바른 값을 복원하면 이전 확률이 다시 계산됩니다. 현재 상태의 재설정이 필요한 경우 실행기는 `temporal_reset`으로 빈 시점을 시작할 수 있습니다. 이미 등록한 스코프의 승인 설정은 초기 매니페스트에 고정됩니다.

#### 공급자 정책 버전에 증거 연결

공급자가 의미가 달라지는 정책 변경마다 새 버전을 발행한다면, 새 스코프에 `bind_policy_version: true`를 선언하고 서비스에 `--versioned-execution-scope <scope>`를 지정할 수 있습니다. 실행기가 확인한 새 공급자 버전을 `type: "policy_epoch"`, `policy_version` 및 공통 증거 필드로 `/events`에 등록합니다. 같은 정책 버전으로 확인한 관측·개입 및 계측을 기록하고 이 버전의 근거를 정정·철회할 때도 `policy_version`을 제출합니다. 실행기는 `execute_versioned`의 공급자 확인 결과에서 버전을 읽어 `observe`와 `probe`에 사용합니다. 정책 버전은 자격증명이 없는 불투명 식별자입니다.

과거 버전의 근거는 사건 원장에 보존합니다. 새 버전을 등록하면 빈 관계 상태에서 학습을 시작합니다. `probe`와 `instrument-plan`의 `policy_version`은 활동할 수 있는 버전이며, 첫 버전 등록 전에는 `null`입니다. 확인한 정책이 현재 활성 버전과 다르거나 학습 근거가 부족하면 `/versioned-forecast`가 보류합니다. 일반 예측과 대화의 무버전 도구 예측도 보류합니다. 이 스코프의 비교 수집은 정책 버전을 묶는 섀도 형식에서 사용할 수 있습니다. 서버는 현재 버전과 다른 새 증거, 이미 사용한 버전으로의 전환, 다른 리비전의 개입 계획을 거부합니다. 예전 설정을 복원하는 공급자는 새 버전을 발행합니다. [구현 검증과 재현](../research-history/policy-bound-learning-autoresearch.md)

읽기 계측을 여러 요청으로 수집하는 새 스코프에는 `require_versioned_measurements: true`를 함께 선언할 수 있습니다. 선언에는 등록 계측과 `bind_policy_version: true`가 필요합니다. 계획의 `sample_format`은 `versioned`가 되며, `measure` 이벤트는 `values` 대신 순서대로 배열한 `readings`를 받습니다. 각 읽기는 `point`, 공급자가 해당 값을 읽을 때 확인한 `policy_version`, 정수 `value`를 포함합니다. 모든 읽기가 승인 순서와 활성 버전을 충족할 때만 계측을 원장에 반영합니다. 기존 원장에 새 설정을 적용할 때는 새 스코프에서 근거를 수집합니다.

실행기는 `collect_versioned_measurement(ticket, read=provider_read)`로 각 지점의 값을 모을 수 있습니다. `provider_read(instrument, point)`는 해당 지점과 버전 및 값을 원자적으로 읽어 반환합니다. 다른 버전을 만났을 때 수집기는 `policy_changed`와 새 버전을 반환하고 부분 수집을 폐기합니다. 실행기는 새 버전을 알린 뒤 새 증거와 계획으로 계측합니다. 수집기는 실행기가 신뢰하는 공급자의 응답을 검증합니다. [계측 중 정책 변경 검증](../research-history/versioned-instrument-samples-autoresearch.md)

공급자가 정상 미리보기의 완료 영수증과 실제 실행한 단계 목록을 함께 보관하는 경우, 실행기는 `recover_executed_stage(attempt, policy_version, point, instrument, lookup=…, query=…, evidence_scope=…)`로 버전형 읽기를 만들 수 있습니다. `query`는 해당 계측 지점에서 실행기로 승인한 진단 요청입니다. 함수는 신뢰할 수 있는 공급자의 완료 영수증이 그 요청·범위·시도·버전과 일치하고 실행 결과가 성공일 때만 단계의 유무를 반환합니다. 공급자가 버전 전환을 감지해 실행 전에 중단하면 수집 콜백은 `point`, `policy_version`, `status: "policy_changed"`를 반환할 수 있습니다. 수집기는 새 버전으로 다시 계획해야 함을 반환하고 부분 계측을 폐기합니다. [실행 단계의 제품 경로 검증](../research-history/partial-source-transfer-autoresearch.md#r496-실행-단계의-확인변환을-공용-실행기로-편입)

직전·직후 상태를 쓰는 스코프는 `instrumentation.stage_diagnostics`에 운영자가 승인한 진단 `points`와 `channels`를 추가합니다. `points`는 기존 계측 지점과 같은 순서로 각 지점의 고유 `payload`·`context`를 지정합니다. `channels`는 기존 계측 이름을 공급자의 `stage` ID와 `projection`에 연결합니다. `before`, `after`, `changed`를 각각 시작 값, 종료 값, 두 값이 다른지 여부로 투영합니다. 이 선언에는 `require_versioned_measurements: true`가 필요합니다.

이 채널의 계획은 `sample_format: "executed-stage"`를 반환합니다. 실행기는 정상 진단의 저장된 영수증을 `recover_stage_transitions`로 조회해 `collect_versioned_measurement`에 넘깁니다. `measure`에는 수집기가 만든 `stage_readings`를 보냅니다. 각 항목에는 지점, 완료 영수증, 순서대로 나열한 `executed_steps`, 그리고 최대 여덟 개의 `[stage, before, after]` 기록을 담은 `executed_transitions`가 포함됩니다. 원장은 활성 버전·스코프·승인 요청·단계 목록과 상태 연속성을 확인한 뒤 원본 기록을 남기고 이진 값을 계산합니다. 등록한 단계가 빠지거나 숫자만 제출하면 요청을 거부합니다. 같은 읽기 전용 진단 영수증은 동일 버전의 같은 지점에서 다른 등록 채널을 읽을 때 재사용할 수 있습니다. 공급자와 실행기는 기존 실행 영수증과 같은 신뢰 경계에 있습니다. [제품 경로 시험](../research-history/partial-source-transfer-autoresearch.md#r500-단계-직전직후-상태를-제품-원장에-연결)

둘 이상의 단계 채널을 같은 진단에서 읽어야 할 때는 새 스코프의 `stage_diagnostics`에 `"atomic": true`를 지정합니다. 계획의 `stage_group`에는 그 진단에서 확인해야 하는 채널과 판독 단계가 포함됩니다. 실행기는 승인된 지점마다 한 영수증을 가져와 기존 형식으로 `measure` 한 건을 제출합니다. 원장은 각 영수증에서 묶음의 모든 채널을 계산해 한 리비전에 반영합니다. 한 단계라도 빠지면 제출 전체를 거절합니다. `unmeasure`에서 묶음의 어느 채널을 지정하든 같은 리비전에서 전체 묶음을 철회합니다. [동시 조회·철회·복구 시험](../research-history/sequential-intervention-autoresearch.md#r519-같은-진단-영수증의-단계-근거를-한-리비전으로-반영)

공급자가 진단 단계에 서명할 수 있으면 새 스코프의 `stage_diagnostics`에 32바이트 Ed25519 공개키를 소문자 16진수 `signing_public_key`로 등록합니다. 서명은 실행 단계 채널 한 개를 독립 등록할 때에도 사용할 수 있습니다. 예를 들어 `channels`에 `{"route":{"stage":"dispatch","projection":"after"}}`를 두면 다른 계측과 독립적으로 실제 경로를 기록하고 철회할 수 있습니다. 여러 실행 단계 채널에 서명하거나 적응형 분기를 선언할 때는 `"atomic": true`를 지정합니다. [단일 경로 계측 검증](../research-history/effective-route-memory-autoresearch.md#r603-단일-실행-경로-계측을-제품-원장에-등록)

계획에 `stage_signature_required: true`가 나오면 실행기는 계획의 `plan_sha256`을 공급자의 읽기 전용 진단에 전달합니다. 공급자는 실제 실행 뒤 `stage_signature_payload(packet, plan_sha256)`가 반환한 바이트에 서명하고, 64바이트 서명을 소문자 16진수 `signature`에 넣어 완료 영수증과 함께 보관합니다. 실행기는 저장된 영수증을 조회해 서명까지 그대로 제출합니다. 원장은 각 서명으로 완료 영수증의 범위·요청·시도·버전, 실행 단계와 상태값, 승인 계획을 대조합니다. 철회한 뒤에는 새 계획의 실제 실행 영수증이 필요합니다. 독립 감사에도 같은 매니페스트 공개키를 사용합니다. 키를 교체하려면 새 스코프를 등록합니다. [서명 형식](../rtm_service/versioned_execution.py) · [제품 평가 기준](../research-history/diagnostic-route-revalidation-autoresearch.md#r531-제품-원장에서-실행-표식과-승인-계획의-결합)

서명형 원자적 진단에서 `adaptive_route`를 선언하면 지점마다 첫 진단으로 두 번째 검사를 고릅니다. `route_bits`에는 상위·하위 순서의 단계 투영 두 개를, `current`와 `witness`에는 진단이 현재인지와 보고한 경로의 실행 표식이 있는지 읽는 투영을 지정합니다. 두 값이 모두 1이면 해당 경로를 검사합니다. `challenge_points`는 지점마다 공용 검사와 0–3번 경로 검사의 요청을 그 순서대로 둡니다. 기존 `points`가 첫 진단 요청이고, 등록한 `channels`의 값은 두 번째 검사에서 읽습니다.

계획의 `sample_format`은 `adaptive-executed-stage`입니다. 실행기는 `collect_adaptive_measurement(ticket, scope=…, read=…)`를 호출합니다. `read(action, point, signature_binding)`에 첫 요청은 `witness`, 두 번째는 `common` 또는 `lane-0`부터 `lane-3`까지로 전달됩니다. 실행기는 요청마다 별도 시도를 등록하고 계획의 공급자 정책 버전으로 읽기 전용 진단을 합니다. 공급자는 지정된 식별자에 서명한 단계 영수증을 반환합니다. 실행기는 첫 영수증의 서명을 확인한 뒤 두 번째 요청에 첫 증거를 묶은 식별자를 사용합니다. 공급자가 정책 전환을 감지하면 모인 읽기를 폐기합니다. 완료 시 `measure`에 `adaptive_readings`를 제출하면 원장은 두 서명과 분기를 재검증해 계측 묶음을 한 리비전에 반영합니다. 프로세스가 교체되거나 리비전이 바뀌면 새 계획을 발급받습니다. [수집 함수](../rtm_service/adaptive_measurement.py) · [제품 평가 기준](../research-history/diagnostic-route-revalidation-autoresearch.md#r533-서명된-두-호출의-조건부-계측)

같은 정책 버전 안에서 공급자가 검증 인스턴스를 여러 개 운용하면 `adaptive_route.require_same_policy_instance`를 `true`로 설정할 수 있습니다. 공급자는 두 읽기 객체에 실제 실행 상태를 식별하는 `policy_instance_sha256`을 소문자 16진수 64자로 넣고 `stage_signature_payload`로 그 값까지 서명합니다. 실행기는 첫 읽기의 인스턴스를 확인한 뒤 후속 검사를 실행합니다. 둘째 읽기의 인스턴스가 다르거나 누락되면 실행기와 원장이 그 쌍을 거부합니다. 한 쌍 안의 두 읽기가 같은 실행 상태를 가리켜야 하며 각 승인 지점은 별도의 인스턴스를 사용할 수 있습니다. [제품 근거 검증 R609](../research-history/active-approval-structure-autoresearch.md#r609-제품-원장에서-같은-정책-인스턴스의-검사-쌍-확인)

두 읽기 묶음이 포함된 `measure` 요청에도 서비스의 HTTP 본문 한도 512KiB가 적용됩니다.

공급자가 이전 진단을 알리는 동시에 현재 정책의 공용 계측을 첫 호출에서 실제 실행할 수 있으면 `adaptive_route.stale_fallback`을 선언할 수 있습니다. `common`은 첫 영수증의 현재 계측에 해당하는 단계 투영이고, `channel`은 그 값으로 채울 등록 채널명입니다. `lane`은 두 번째 호출에 사용할 승인된 0–3번 경로입니다. 첫 영수증이 이전 진단을 표시하면, 수집기는 현재 계측의 서명과 단계 값을 검증한 뒤 지정한 경로로 진행합니다. 원장은 `channel`만 첫 영수증으로 채우고 다른 채널은 두 번째 영수증에서 읽습니다. 현재 진단을 받으면 기존 분기와 두 번째 영수증의 투영 규칙을 적용합니다. [검증 계획](../research-history/diagnostic-route-revalidation-autoresearch.md#r538-이전-진단-표시에서-현재-계측을-두-번-사용하는-방식)

공급자가 현재 표식을 읽은 뒤 같은 첫 호출에서 추가 검사를 고를 수 있으면 `adaptive_route.selective`를 사용할 수 있습니다. 이 형식은 `route_bits`, `witness`, `challenge_points`, `selective`를 선언합니다. 첫 영수증에는 경로 비트 두 개, 이전 시기 결과 두 개, 최근 시기 결과 두 개, 현재 표식, 실제 추가 검사값을 이 순서로 서명합니다. `selective.history`에는 앞선 네 결과의 투영을 선언합니다. 각 시기에는 승인 공급자가 독립 검사로 확보한 결과를 전달합니다. 모든 역할은 서로 다른 단계의 `after`를 읽습니다.

표식이 0이면 `selective.repeat`, 1이면 `selective.control`을 실행하고 서명합니다. `control`은 현재 경로의 신뢰도를 확인하는 독립 양성 대조입니다. `selective.route_when`의 각 행은 `[이전 성공 수, 최근 성공 수, 표식, 추가 검사값]`이며, 일치하면 첫 두 비트가 가리키는 경로를 검사하고 나머지 경우에는 공용 검사를 실행합니다. `selective.channel`은 첫 영수증에서 읽는 등록 채널입니다. 두 번째 영수증으로 나머지 채널을 채웁니다. 공급자가 현재 표식과 다른 추가 검사를 했거나 단계 순서를 바꾸면 수집기와 원장이 각각 거부합니다. 대조의 품질과 분기 표는 승인 공급자와 정책에 맞게 검증합니다. [통제 성능 시험](../research-history/diagnostic-route-revalidation-autoresearch.md#r543-결과) · [제품 검증](../research-history/diagnostic-route-revalidation-autoresearch.md#r544-제품-원장에-연결한-서명형-선별-진단)

같은 단계 영수증을 사용한 후속 연구에서 도구가 실행한 정규화의 두 출력을 읽어 가능한 입력 대응을 여덟 개에서 두 개로 좁혔습니다. 한 번의 추가 호출을 조건에 따라 정규화 진단에 쓰는 방법의 예측 개선은 사전 채택 기준에 미달했습니다. [같은 호출 수로 비교한 R512](../research-history/typed-failure-memory-autoresearch.md#r512-실제-변환을-확인하는-읽기-개입)

새 정책 스코프에서 공급자 완료 결과를 증거에 함께 보관하려면 `require_execution_receipts: true`를 선언합니다. 각 승인 지점의 원본 `payload`와 `context` 조합이 서로 달라야 합니다. 공급자는 완료한 요청에서 계산한 `request_identity(payload, context)`를 `request_sha256`으로, 승인된 서비스 스코프를 `scope`로 영수증에 반환합니다. 실행기는 `execute_versioned(..., evidence_scope=scope)` 또는 같은 원본 요청과 스코프를 넘긴 `recover_versioned`로 응답을 확인합니다.

`observe`, `probe`, `temporal_result`에는 공급자가 반환한 완료 영수증을 `receipt`에 담고 그 `attempt`를 이벤트 ID로 제출합니다. 영수증에는 `attempt`, `policy_version`, `status`, `outcome`, `scope`, `request_sha256`가 들어갑니다. 원장은 요청, 스코프, 현재 정책과 결과가 일치할 때 기록합니다. 이 계약은 운영자가 등록한 공급자와 실행기를 신뢰합니다. [실행 증거 연결 검증](../research-history/execution-evidence-binding-autoresearch.md)

이진 결과의 정정에도 공급자 영수증을 요구하려면 새 스코프에 `require_execution_receipts: true`와 `require_correction_receipts: true`를 함께 선언합니다. 실행기는 `correct`의 `target`과 동일한 승인 요청을 현재 정책으로 다시 실행합니다. 완료 영수증을 `receipt`에 넣고, `attempt`를 정정 이벤트 ID로, `outcome`을 `rejected`로 제출합니다. 서비스는 스코프·정책·원본 요청·시도·결과가 일치할 때만 기록합니다. `retract`로는 아직 확인할 수 없는 근거를 철회할 수 있습니다. 설정은 최초 원장 스냅샷에 저장되므로 적용하려면 새 스코프를 구성합니다. [실제 영수증 정정과 재시작 시험](../research-history/durable-learned-comparison-autoresearch.md#r526-이진-결과를-새-실행-영수증으로-정정)

#### 실행 결과의 실패 유형

실행 영수증을 요구하는 스코프에 `"failure_codes": ["syntax", "limit"]`처럼 실패 코드를 1–32개 등록할 수 있습니다. 각 코드는 소문자로 시작하고 소문자, 숫자, 밑줄, 하이픈을 최대 48자까지 쓸 수 있습니다. 이 스코프에서는 업무상 거절을 뜻하는 `outcome: 1`의 완료 영수증에 등록된 `failure_code`가 필요합니다. 성공 영수증은 코드를 생략합니다. 원장을 만들 때 목록이 고정되며, 다른 목록을 쓰려면 새 스코프를 만듭니다.

이 스코프의 `correct`는 원래 증거의 `target`과 동일한 승인 요청을 현재 정책으로 다시 실행한 `receipt`를 받습니다. 재실행 영수증의 `attempt`를 정정 이벤트 ID로 쓰고 영수증의 `outcome`을 `rejected`에 전달합니다. 원장은 원래 이벤트와 정정 이벤트를 모두 보존합니다. 실패 코드만 정정해도 활성 관측은 갱신됩니다. `retract`는 근거를 현재 상태에서 철회합니다.

실행기 토큰으로 `POST /v2/schema-memories/{scope}/execution-outcome`에 `point`와 `policy_version`을 보냅니다. 활성 관측이 일치하면 `status: "observed"`와 `revision`, `outcome`, 해당하는 `failure_code`가 반환됩니다. 실행 기록이 없는 지점, 상충하는 유형, 다른 정책 버전 및 시점 조사 중에는 리비전과 `status: "abstained"`가 반환됩니다. 이 조회는 승인 지점에서 축적한 실행 근거를 읽습니다. 새 지점의 실패 유형을 예측하는 학습형 판독은 별도로 평가합니다. [실제 도구와 복원 검증](../research-history/typed-failure-memory-autoresearch.md#r510-공급자-실패-유형의-제품-원장과-정정)

새 스코프가 실행 영수증, 실패 코드 목록, 시간 재탐색 지점을 모두 등록했다면 `"track_failure_transitions": true`를 지정할 수 있습니다. 성공·거절 여부가 같아도 이미 확인한 실패 유형이 달라지면 조사합니다. 유형이 아직 확인되지 않은 지점에서는 이진 예측을 기준으로 삼습니다. 별도 승인 활동을 사이에 둔 두 지점의 재실행이 같은 변화를 확인하고 현재 시점의 이진 근거를 설명할 수 있을 때 새 시점을 채택합니다. 새 시점에서 다시 확인하지 않은 실패 유형은 조회를 보류합니다. 확정 근거의 유형만 정정해도 그 근거에 의존한 예측을 보류하고, 독립적인 실행으로 원래 값을 복구하면 판독을 재개합니다. 이 설정은 스코프를 생성할 때 원장에 결합됩니다. [실제 문서 변경과 복구 검증](../research-history/typed-failure-memory-autoresearch.md#r513-실패-여부가-같은-시점-전환과-독립-재확인)

실제 Qwen에서 지속 변화가 있는 네 환경의 미사용 요청 31개를 채점했습니다. 범위 평균 Brier는 계속 과거 시점을 사용하는 0.17105에서 0.03714로 낮아졌고, 추가 개입은 총 12건이었습니다. 단기 장애와 안정 범위 8개는 같은 시점을 유지했고, 지연 재확인 결과가 갈린 범위는 보류했습니다. 조사 중 강제 종료, 확정 근거의 정정과 복원, 전체 사건 재생을 확인했습니다. [같은 스코프에서의 검증 266](../research/results/rtm-autoresearch-266.json)

새 OpenAPI HTTP 도구와 MCP stdio 도구에서 서로 다른 한계의 변경을 두 번씩 적용했습니다. 네 변경 구간이 같은 스코프에서 각각의 새 시점으로 전환됐고 미사용 요청 28개의 범위 평균 Brier는 0.32577에서 0.04107로 줄었습니다. 도구 전송이 끊긴 두 경우는 계획을 유지했고, 전송이 다시 연결된 뒤에만 근거를 추가했습니다. [실제 도구 연동 268](../research/results/rtm-autoresearch-268.json)

지속된 변화가 기존 입력만으로 설명되지 않으면 서비스가 새 시점의 후보에 한해 등록된 읽기 도구를 고릅니다. 실행기는 `instrument-plan`에 따라 실제 값을 읽고 `measure`로 반환합니다. 계측을 사용한 후속 개입에는 그 입력에서 실제로 읽은 `measurements`를 함께 보냅니다. 이전 시점의 값은 새 후보에 승계되지 않습니다. SQLite의 숨은 한계가 바뀐 네 범위에서 현재 입력만으로는 모두 예측을 보류했습니다. Qwen이 실제 한계를 읽는 도구를 네 번 모두 먼저 골랐고, 현재 계측을 반영한 예측은 미사용 요청 34개에서 범위 평균 Brier 0.02978이었습니다. [시점별 숨은 변수의 제품 검증 271](../research/results/rtm-autoresearch-271.json)

### 실행기용 가설 판독

승인된 실험 스코프에 관계 계측 경로와 학습한 가설 계열의 가중치를 함께 등록하면 실행기 토큰으로 POST /v2/schema-memories/{scope}/hypothesis-forecast를 읽을 수 있습니다. 요청의 JSON 형식은 forecast와 같습니다. 하나의 스코프는 한 기능을 다룹니다. 아래 선언 예시는 요청의 두 이진 값과 읽기 계측 채널 하나를 사용합니다. capability와 bad는 정수로 등록하고, override와 policy는 0 또는 1을 반환해야 합니다. hypothesis_prior에는 운영자가 측정 범위에 맞게 승인한 세 계열의 양수 가중치를 넣으며 합은 1이어야 합니다.

    "relation_projection": {
      "capability": ["value", "request", "kind"],
      "input": ["value", "request", "bad"],
      "contexts": [["instrument", "policy"], ["value", "request", "override"]]
    },
    "hypothesis_prior": {
      "one-context": 0.1642387523747172,
      "conjunction": 0.6664069701177641,
      "exclusive": 0.16935427750751877
    }

이 스코프에서 같은 가설 예측 API로 관계 배열 전체를 읽으려면 `"joint_hypothesis_readout": true`를 추가합니다. 서비스는 현재 원장의 승인 관측과 실제 개입에 맞는 가설을 16개 결과 조합으로 표현해 동결 Qwen의 내부 판독기에 전달합니다. 값은 질의 조건에 맞춰 재배열하고, 같은 배열과 보정 문맥의 조합에서만 판독 결과를 재사용합니다. 이 설정을 초기 선언에 포함한 원장을 생성합니다. 기존 선언의 기본값은 스칼라 확률 판독입니다. [제품 연결과 복구 시험](../research-history/physical-policy-instance-autoresearch.md#r621-저널이-복원한-가설-배열을-제품-qwen으로-전달)

응답은 원장 리비전과 함께 상태를 반환합니다. certified는 동일 승인점에 실제로 기록한 결과를 판독에서도 확인했다는 뜻입니다. 승인점은 원시 요청, 문맥, 계측값을 함께 확인하며 같은 길이의 다른 문자열도 서로 다른 요청으로 처리합니다. tentative는 개입과 계측에 맞는 가설의 가중치를 반영한 잠정 확률입니다. 그 확률에서 인과관계를 확정할 수 없습니다. 계측이 누락되거나 현재 기록이 서로 충돌하면 abstained를 반환합니다. 스코프에 이 기능을 승인하지 않은 경우에는 404를 반환합니다. 승인한 매니페스트와 초기 가중치에 결합된 원장을 사용하고 가중치가 바뀐 경우 새 스코프에서 승인 후 재평가합니다. [정책 분포 변화와 보호 규칙의 통제 시험](../research-history/schema-learned-projection-autoresearch.md)

관계 문맥에 `["instrument", "*"]`를 한 번 지정하면 다른 문맥은 요청 또는 실행 전 문맥의 고정 이진 경로를 사용합니다. 두 문맥에 각각 지정하면 계측 역할 두 개를 찾습니다. 승인된 계측의 실제 결과 중 다른 측정 조건이 같고 출처가 다른 쌍을 대조하며, 쌍마다 한쪽에 실제 개입 영수증이 필요합니다. 정확히 선언한 수의 서로 다른 역할이 지지될 때 응답의 `instrument` 또는 `instruments`에 채널을 표시합니다. 함께 움직여 구별할 수 없는 채널이나 철회된 근거는 역할을 채우지 못합니다. [단일 역할과 공변 대조](../research-history/guarded-instrument-role-autoresearch.md) · [두 역할과 실제 전송](../research-history/dual-instrument-release-autoresearch.md)

두 역할을 승인하면 실행 전 이진 입력 조건에 따라 작동하는 두 계측의 결과표도 개입 계획에서 비교합니다. 두 계측의 이름이 서로 바뀌어도 증거가 지지하는 역할과 조회 조건이 같으면 같은 확률을 읽습니다. 미실행 지점의 결과는 잠정값으로 유지합니다.

두 자동 역할을 쓰는 스코프에서 `confirm_instrument_roles`를 `true`로 설정하면, 구조 가설이 승인 격자에서 같은 결과를 예상한 뒤에도 남은 역할의 확인을 제안할 수 있습니다. 결과가 달랐던 관측 쌍의 다른 측정값은 같고, 해당 읽기 채널 하나만 달라야 합니다. 서비스는 미확인 채널을 가장 많이 검증할 수 있는 승인 요청을 먼저 골라 `/probe`의 계획에 `confirm_instruments`를 넣습니다. 실행기는 같은 계측 벡터와 승인점의 입력 상태를 사용해 실제 도구를 실행하고 기존 `probe` 이벤트로 결과를 보냅니다. 예측에 반영하려면 현재 리비전의 계획과 같은 요청이어야 하며, 실제 결과로 독립 출처 조건을 충족해야 합니다. 이 설정을 적용할 때에는 승인된 선언과 일치하는 새 원장을 사용합니다. [확인 개입과 동일 근거 비교](../research-history/paired-novel-schema-relations-autoresearch.md)

두 자동 역할에 대해 이진 계측 후보를 두 개 또는 세 개 등록하고, 공동 가설 배열 판독과 정책 버전에 결합된 계측·실행 영수증을 사용하면 `"adaptive_joint_probes": true`를 지정할 수 있습니다. 같은 원시 측정값의 승인 요청 묶음에 가능한 네 조합 또는 여덟 조합이 모두 있으면 서비스는 현재 증거로 남은 검사의 기대 횟수를 계산합니다. 후보 세 개에서는 가능한 역할 쌍을 실제 결과와 대조하며, 단일 역할과 상수 결과표도 가설에 포함합니다. 기존 관측과 같은 승인점도 독립 실행으로 다시 확인할 수 있습니다. `/probe` 응답의 `joint_hypothesis_probe`가 `true`인 계획은 현재 리비전의 `plan_sha256`과 실제 실행 영수증을 기존 `probe` 이벤트로 제출합니다. 예측에는 출처가 서로 다른 관측과 개입이 필요합니다. [두 후보와 개입 횟수 비교](../research-history/physical-policy-instance-autoresearch.md#r626-제품-계획에서의-두-역할-적응-검사) · [세 후보와 역할 전환](../research-history/physical-policy-instance-autoresearch.md#r628-세-후보에서-두-원인-계측을-찾는-적응-검사)

결과표 확인이 끝났어도 서로 다른 출처의 대비가 빠졌으면 `/probe`가 남은 `confirm_instruments`를 담은 재확인 계획을 발급합니다. `independent_of_sources`가 있으면 실행기는 열거된 출처 그룹과 독립적으로 얻은 결과를 제출해야 합니다. 같은 출처의 영수증을 제출하면 `409 probe_source_conflict`를 반환합니다. 출처 그룹은 신뢰된 실행기의 `source` 기록에서 읽으며, 공급자 영수증은 해당 정책에서 어느 요청을 실행했는지 결합합니다. [공유 출처 대조와 재시작 시험](../research-history/physical-policy-instance-autoresearch.md#r627-출처가-겹친-두-계측의-확인-개입)

세 후보를 등록한 새 적응 스코프에는 `"require_complete_joint_grid": true`를 지정할 수 있습니다. 현재 정책에서 같은 원시 측정값을 가진 승인 요청의 여덟 활성 조합을 실제 결과로 채웁니다. 여덟 조합에서 정확히 두 계측만 결과를 바꾸고 두 역할의 독립 근거가 확인되면 학습형·구조 예측을 제공합니다. 기본 판독은 세 계측이 모두 결과를 바꾸거나 확인한 조합의 근거를 철회하면 예측을 보류합니다. 이 조건은 초기 스코프 선언과 원장에 결합됩니다. [세 역할 정책의 오답 재현과 복구](../research-history/physical-policy-instance-autoresearch.md#r629-세-역할-정책을-두-역할로-잘못-읽는지-확인)

전체 조합 확인을 사용하는 새 스코프에 `"three_role_joint_readout": true`도 지정하면 성공적으로 확인한 세 역할을 학습형 예측 경로에서 읽을 수 있습니다. 같은 원시 측정값의 요청 묶음에서 여덟 실제 결과와 세 계측의 독립 대비가 필요합니다. 세 번째 계측값을 고정한 네 결과의 배열을 기존 동결 Qwen 브리지로 전달합니다. 응답의 `instruments`에 세 역할을 기록합니다. 일반 구조 예측은 세 역할 정책에서 보류합니다. [세 역할 판독·정책 전환·복구 시험](../research-history/physical-policy-instance-autoresearch.md#r630-세-역할의-전체-관계와-조건부-qwen-판독)

세 역할 판독을 쓰는 새 스코프에 `"discover_request_condition": true`를 지정하면, 같은 도구 정책 안에서 요청 조건에 따라 계측의 결과표가 달라지는지 검사할 수 있습니다. 승인된 `payload` 또는 `context`의 정수 필드에서 경계 후보를 만들고 `/probe`가 현재 리비전에서 후보를 구분하는 요청을 제안합니다. 양쪽의 결과표를 식별하고 경계 및 각 활성 계측의 효과를 독립 출처로 확인해야 합니다. 경계를 확인하는 두 실제 실행에서는 대상 값 하나를 달리하고, 나머지 요청 본문과 실행 문맥을 일치시킵니다. 공급자 영수증은 두 입력 모두에 결합됩니다.

확인 뒤 실행기용 `hypothesis-forecast`는 요청이 속한 조건의 배열을 Qwen으로 읽습니다. 경계를 발견한 응답에는 `request_condition`의 `path`, `operator`, `threshold`가 포함됩니다. `location`이 `context`이면 실행 문맥 안의 경로이고, 기본 경로는 요청 본문 기준입니다. 조회한 요청은 등록한 활성 승인점이어야 합니다. 근거가 부족하면 보류하며, 기본 구조 판독도 이 설정에서는 보류합니다. 같은 정책에 속한 서명된 도구 결과를 정정하거나 철회하면 현재 리비전에서 관계를 다시 확인합니다. 기존 선언에서 이 설정은 꺼져 있습니다. [제품 계획과 복구 시험](../research-history/physical-policy-instance-autoresearch.md#r639-제품-원장에서-새-요청-조건을-검사하고-qwen으로-판독)

새 스코프에 `"prioritize_condition_contrasts": true`를 함께 지정하면, 이미 확인한 결과에서 경쟁 후보의 판정이 갈리는 승인점을 먼저 검사합니다. 후보의 판정이 같거나 아직 결과를 모르면 전체 후보 수를 구분하는 기존 점수를 사용합니다. 독립 출처 확인을 마치면 조건부 예측을 제공합니다. 원장에는 생성 시 선택한 계획 순서가 결합되며 감사도 같은 순서를 사용합니다. [실행 문맥의 검증과 복구 비교](../research-history/physical-policy-instance-autoresearch.md#r645-제품-원장에서-이미-확인된-결과가-충돌하는-요청을-먼저-검사)

`"compound_request_conditions": true`를 추가하면, 정수 필드 두 개의 관계를 단일 조건과 함께 검사합니다. 두 필드는 `payload`나 `context`의 승인된 경로에서 가져옵니다. 네 비교 결과 조합이 승인 격자에 있어야 두 조건 후보에 포함됩니다. 각 조건의 효과는 나머지 원시 요청과 계측 조합이 같은 독립 실행에서 따로 확인합니다. 복합 `request_condition`은 `operator`에 `and` 또는 `xor`를 쓰고, `terms`에 두 경로·비교·경계값을 담습니다. 결합 항별 비교는 `<`이나 `>=`입니다. 원장 스냅숏은 이 설정과 결합됩니다. 설정을 켠 선언의 탐색 한도는 단일 경계 64개와 결합 후보 512개입니다. [복합 조건의 근거와 실험](../research-history/compound-request-conditions-autoresearch.md)

정책 버전에 결합된 스코프의 학습형 판독에는 활성 `policy_version`을 예측 요청에 추가합니다. 서비스는 실제 원장 사건의 출처를 묶음으로 확인한 뒤 같은 승인점·결과·실행 유형별로 서로 다른 출처를 두 개까지 판독에 반영합니다. 반복 실행의 원본 사건과 정정 이력은 원장에 보관합니다. [누적 근거와 재시작 검증](../research-history/long-lived-hypothesis-evidence-autoresearch.md)

계측 구성이 같은 승인 격자의 가설과 개입 인접 관계를 스코프에서 재사용합니다. 근거와 계획 유효성은 현재 리비전에서 다시 계산합니다. 모델 변환은 같은 기술자와 사후 확률에 한해 스코프별로 재사용합니다. GB10의 디스크 시험에서 스코프당 실제 기록 640건에 이른 뒤, 기록 직후 첫 조회 p95는 OpenAPI 5.44ms와 MCP 6.28ms였습니다. 정정·강제 종료 후 미실행 승인점 74개의 예측과 두 원장의 리비전 668이 통제 대조와 일치했습니다. [리비전 직후 조회](../research/results/rtm-autoresearch-460.json)

별도 3분 동시 부하에서 활성 정책에 결합한 학습형 조회 8,640건과 실제 영수증 기록 720건을 처리했습니다. 모든 구간의 학습형 조회 p99는 17.55ms 이하였고 결과·리비전 불일치는 0건이었습니다. OpenAPI 정정 중에도 MCP 응답을 유지했고, 재확인과 강제 종료 뒤 두 스코프의 원장을 감사했습니다. [동시 조회와 증거 기록](../research/results/rtm-autoresearch-461.json)

#### 실행기용 학습형 관계 기억 비교

실행 영수증, 정책 버전, 관계 투영과 가설 사전을 사용하도록 선언한 스코프에 `"learned_memory_comparison": true`를 지정합니다. 실행기 토큰으로 `POST /v2/schema-memories/{scope}/learned-memory-comparison`을 호출합니다. 요청은 `versioned-forecast`와 같은 `attempt`, `policy_version`, `forecast`를 받습니다.

응답의 `learned`와 `reference`는 같은 원장 리비전에서 나옵니다. `reference`는 등록된 가설 판독입니다. `learned`는 그 판독에 사용한 승인 관측으로 경험 상태와 관계 슬롯을 쓰고 동결 Qwen을 거쳐 읽은 확률입니다. 활성 증거가 갱신되면 새 리비전의 상태를 원장 기록에서 다시 씁니다. 가설 판독이 보류하거나 정책 버전이나 입력 원문·계측이 현재 승인 내용과 일치하지 않으면 두 판독이 보류됩니다. 투영한 활성 기록이 256건보다 많으면 학습형 판독을 보류합니다. 이 경로는 실행기의 동일 근거 비교와 채택 평가에 사용합니다. [경로 비교와 복구 검증](../research-history/durable-learned-comparison-autoresearch.md)

축 평균 관계 기억을 평가할 스코프에는 `learned_memory_comparison`과 함께 `learned_axis_memory_sha256`에 전용 가중치 파일의 SHA-256을 지정합니다. `serve`와 `audit-schema`에 `--axis-memory-weights`로 그 파일을 제공합니다. 예를 들어 R546의 `research/models/r546/equivariant.safetensors`는 `e0822457fa364ce206ef935044bb685a4a61031ce551083a0df980c21fcc9d53`입니다. 축 평균을 구성하지 않은 스코프에는 기존 `--memory-weights`를 적용합니다. 축 평균 설정과 가중치 해시는 스코프 원장의 초기 선언에 고정됩니다. 사용 중인 원장에 새 가중치를 평가할 때 별도 승인 스코프를 생성합니다. [제품 검증 계획](../research-history/durable-learned-comparison-autoresearch.md#r552-승인된-원장에서-읽는-축-평균-관계-기억)

이 판독기는 같은 영수증을 두 결과 극성과 여덟 조건 표현에서 읽습니다. 관계 상태의 쓰기는 관측 쌍 수에 따라 묶음을 제한하고, 완성한 상태는 해당 리비전의 조회에서 재사용합니다. 표현별 확률을 평균한 뒤 동결 Qwen으로 읽습니다. 활성화 범위는 실행기의 학습형 비교 경로입니다. [내부 상태의 판독 비용과 복원](../research-history/durable-learned-comparison-autoresearch.md#r550-결과)

## 운영 검증 범위

인증된 로컬 HTTP 요청 320건에 네 읽기 작업자와 정정을 섞었습니다. 리비전 혼입은 0건, 캐시가 찬 요청의 p95는 4.52ms였고 디스크에서 복원한 응답은 같았습니다. 다른 실험에서 준비 중 Qwen 순전파를 한 번 실행해 두 범위에서 계산을 공유했습니다. 서버 준비에 약 4.12초가 걸렸으며, 준비 직후 범위별 첫 응답은 5.52ms와 1.36ms였습니다. [HTTP 운영 모형 221](../research/results/rtm-autoresearch-221.json) · [초기 계산 공유 224](../research/results/rtm-autoresearch-224.json)

1.0 시간 예측 경로의 첫 공개 CI 재생은 작업 6건으로 최소 12건 기준에 미달했습니다. 이후 독립 구간을 추가해 고유 커밋 17개의 작업 26건을 채점했습니다. 누적 MAE는 RTM 35.20초, 동일 관계의 직접 계산 35.21초, 최근 기록 평균 87.35초였고 구간별·커밋 균등 가중 기준도 통과했습니다. [초기 CI 재생 223](../research/results/rtm-autoresearch-223.json) · [후속 CI 재생 238](../research/results/rtm-autoresearch-238.json)

이 구조는 원시 계측 자체를 얻을 수 없는 생산 환경의 숨은 변수, 승인된 문법으로 표현할 수 없는 실제 원인, 효과가 있는 임의 도구 호출의 자동 탐색을 검증하지 않았습니다. 외부 고객 트래픽에서 서비스 안정성·처리량·지연은 실측 자료가 필요합니다.

격자 밖 읽기 전용 요청의 별도 연구에서는 승인 입력에서 같던 식을 새 입력에서 다시 비교했습니다. SQLite 환경에서 합의된 새 요청 280건은 모두 맞혔고, 두 채널이 충돌한 96건은 모두 보류했습니다. 승인 입력에서 같은 동작 중 첫 식만 고른 대조군은 28건을 잘못 예측했습니다. [연구 294](../research/results/rtm-autoresearch-294.json)

별도 OpenAPI HTTP·MCP stdio 시험에서 승인 데이터의 채널 범위 안에 있는 새 조합 24건을 모두 맞혔고, 가설이 충돌한 20건은 모두 보류했습니다. 승인 범위를 벗어날 때 실제 SQLite 규칙을 바꾼 경우에는 가설이 합의해도 다섯 건을 틀렸습니다. 범위 밖 보류는 이 제어의 오분류를 막았습니다. [전송과 분포 변화 296](../research/results/rtm-autoresearch-296.json)

GB10의 영속 Qwen 서비스에서 두 전송의 새 조합 24건을 맞혔고, 가설이 충돌한 20건과 기본 스코프에 보낸 새 조합 24건을 모두 보류했습니다. 수정 커밋에서 따뜻한 새 조합 예측 p95는 1.13ms였습니다. 모순을 추가할 때 예측을 보류했고 철회 후 같은 확률로 복원했습니다. 강제 종료 뒤 74개 응답을 동일하게 재생하고 여섯 스코프의 원장을 감사했습니다. 별도 시험에서는 네 차례의 규칙 변경 후 새 입력 40건 중 36건을 맞혔고 불확실한 수치 경계 네 건을 모두 보류했습니다. [영속 제품 검증](../research/results/rtm-autoresearch-297.json) · [규칙 변경과 수정 커밋](../research/results/rtm-autoresearch-299.json)

같은 단위의 두 자리 소수를 처리하는 영속 서비스는 실제 OpenAPI·MCP에서 두 번씩 개입해 새 조합 24건을 맞혔습니다. 모순이 생기면 보류했고 철회 뒤 예측을 복원했습니다. 백업 복원 뒤 답변과 원장 리비전이 일치했습니다. 섀도 수집에서는 같은 숫자의 표기만 바꾼 재전송에 기존 응답을 반환하고 값이 다른 같은 이벤트 ID를 거부했습니다. [소수 제품 재검증 312](../research/results/rtm-autoresearch-312.json)

## 재현

Python은 [고정 체크포인트와 CPU 런타임](rtm-service.md#모델과-시작)을 사용합니다. 스키마와 실제 전송 시험에는 `jsonschema==4.26.0`, `mcp==2.3.0`, `flask==3.1.3`이 추가로 필요합니다. 아래 명령은 로컬 도구 실행과 GitHub에 보존한 공개 CI 메타데이터의 재생에 사용합니다.

```sh
export PYTHONPATH="$PWD:$PWD/tests"
weights=research/models/rtm-persistent-sparse.safetensors
python research/evaluations/rtm_unlogged_conditions.py
python research/evaluations/rtm_composed_discovery.py
python research/evaluations/rtm_schema_transports.py
python research/evaluations/rtm_schema_model_load.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_schema_http_load.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_schema_http_warmup.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_temporal_confirmation.py
python research/evaluations/rtm_temporal_product.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_temporal_service_activation.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_temporal_tool_transports.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_temporal_hidden_variable.py --checkpoint "$rtm_checkpoint" --weights "$weights"
PYTHONPATH="$PYTHONPATH:$PWD/research/runtime" \
  python research/evaluations/rtm_bounded_forecast_product.py --checkpoint "$rtm_checkpoint" --weights "$weights"
python research/evaluations/rtm_operations_fresh_replay.py --checkpoint "$rtm_checkpoint" --evidence research/results/rtm-autoresearch-223-evidence.json
```
